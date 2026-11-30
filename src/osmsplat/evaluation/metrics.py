from functools import cache

import torch
from einops import reduce
from jaxtyping import Float
from lpips import LPIPS
from skimage.metrics import structural_similarity
from torch import Tensor


@torch.no_grad()
def compute_psnr(
    ground_truth: Float[Tensor, "batch channel height width"],
    predicted: Float[Tensor, "batch channel height width"],
    mask: Float[Tensor, "batch height width"] = None,
) -> Float[Tensor, " batch"]:
    ground_truth = ground_truth.clip(min=0, max=1)
    predicted = predicted.clip(min=0, max=1)

    if mask is not None:
        mask = mask.unsqueeze(1)
        ground_truth = ground_truth * mask
        predicted = predicted * mask

    mse = reduce((ground_truth - predicted) ** 2, "b c h w -> b", "mean")
    return -10 * mse.log10()


@cache
def get_lpips(device: torch.device) -> LPIPS:
    return LPIPS(net="vgg").to(device)


@torch.no_grad()
def compute_lpips(
    ground_truth: Float[Tensor, "batch channel height width"],
    predicted: Float[Tensor, "batch channel height width"],
    mask: Float[Tensor, "batch height width"] = None,
) -> Float[Tensor, " batch"]:
    if mask is not None:
        mask = mask.unsqueeze(1)
        ground_truth = ground_truth * mask
        predicted = predicted * mask

    value = get_lpips(predicted.device).forward(ground_truth, predicted, normalize=True)
    return value[:, 0, 0, 0]


@torch.no_grad()
def compute_ssim(
    ground_truth: Float[Tensor, "batch channel height width"],
    predicted: Float[Tensor, "batch channel height width"],
    mask: Float[Tensor, "batch height width"] = None,
) -> Float[Tensor, " batch"]:
    if mask is not None:
        mask = mask.unsqueeze(1)
        ground_truth = ground_truth * mask
        predicted = predicted * mask

    ssim = [
        structural_similarity(
            gt.detach().cpu().numpy(),
            hat.detach().cpu().numpy(),
            win_size=11,
            gaussian_weights=True,
            channel_axis=0,
            data_range=1.0,
        )
        for gt, hat in zip(ground_truth, predicted)
    ]
    return torch.tensor(ssim, dtype=predicted.dtype, device=predicted.device)


def _gaussian_window(window_size: int, sigma: float, device, dtype):
    """Create a 2D separable Gaussian window tensor.

    Args:
        window_size (int): Kernel/window size (odd recommended).
        sigma (float): Standard deviation of the Gaussian.
        device: PyTorch device for the returned tensor.
        dtype: PyTorch dtype for the returned tensor.

    Returns:
        torch.Tensor: A tensor of shape (1, 1, window_size, window_size) representing
            a normalized 2D Gaussian kernel suitable for grouped conv2d.
    """
    coords = torch.arange(window_size, device=device, dtype=dtype) - (window_size - 1) / 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = (g / g.sum()).unsqueeze(0)  # (1, W)
    window = (g.t() @ g).unsqueeze(0).unsqueeze(0)  # (1,1,W,W) 2D separable
    return window


def _ssim_map(
    img1,
    img2,
    window,
    data_range: float,
    padding: int,
    groups: int,
    luminance_weight: float = 1.0,
    contrast_weight: float = 1.0,
    structure_weight: float = 1.0,
):
    """Compute SSIM map components and combined SSIM per-pixel.

    Args:
        img1 (torch.Tensor): Input image tensor (N, C, H, W) in [0, data_range].
        img2 (torch.Tensor): Second image tensor (N, C, H, W) in [0, data_range].
        window (torch.Tensor): Gaussian window kernel from ``_gaussian_window``.
        data_range (float): Dynamic range of the input images.
        padding (int): Padding to use in conv2d for local statistics.
        groups (int): Number of channel groups (usually equals C).
        luminance_weight (float): Exponent for luminance component.
        contrast_weight (float): Exponent for contrast component.
        structure_weight (float): Exponent for structure component.

    Returns:
        torch.Tensor: SSIM map with shape (N, C, H, W).

    Raises:
        AssertionError: If any of the weights exceed 1.0.
    """
    assert (
        luminance_weight <= 1.0 and contrast_weight <= 1.0 and structure_weight <= 1.0
    ), "Weights must be <= 1.0"

    # means
    mu1 = torch.nn.functional.conv2d(img1, window, padding=padding, groups=groups)
    mu2 = torch.nn.functional.conv2d(img2, window, padding=padding, groups=groups)

    mu1_sq, mu2_sq, mu1_mu2 = mu1.pow(2), mu2.pow(2), mu1 * mu2

    # variances & covariance
    sigma1_sq = (
        torch.nn.functional.conv2d(img1 * img1, window, padding=padding, groups=groups) - mu1_sq
    )
    sigma2_sq = (
        torch.nn.functional.conv2d(img2 * img2, window, padding=padding, groups=groups) - mu2_sq
    )
    sigma12 = (
        torch.nn.functional.conv2d(img1 * img2, window, padding=padding, groups=groups) - mu1_mu2
    )

    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2

    C3 = C2 / 2

    luminance = (2 * mu1_mu2 + C1) / (mu1_sq + mu2_sq + C1)
    contrast = (2 * sigma12 + C2) / (sigma1_sq + sigma2_sq + C2)
    structure = (sigma1_sq + sigma2_sq + C3) / (sigma1_sq + sigma2_sq + C3)

    ssim = (
        torch.pow(luminance, luminance_weight)
        * torch.pow(contrast, contrast_weight)
        * torch.pow(structure, structure_weight)
    )
    # ssim = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    return ssim  # (N, C, H, W)


def masked_ssim(
    img1_nchw: torch.Tensor,
    img2_nchw: torch.Tensor,
    valid_mask_n1hw: torch.Tensor,
    data_range: float = 1.0,
    window_size: int = 11,
    sigma: float = 1.5,
    reduction: str = "none",  # "none" -> per-image, "mean" -> batch mean
    padding_mode: str = "reflect",
    luminance_weight: float = 1.0,
    contrast_weight: float = 1.0,
    structure_weight: float = 1.0,
):
    """Compute SSIM over valid pixels only and optionally reduce.

    Args:
        img1_nchw (torch.Tensor): First image of shape (N, C, H, W) in [0, data_range].
        img2_nchw (torch.Tensor): Second image of shape (N, C, H, W) in [0, data_range].
        valid_mask_n1hw (torch.Tensor): Validity mask of shape (N, 1, H, W) or
            (N, 1, 1, 1) with values in {0, 1} or [0, 1].
        data_range (float): Dynamic range of the input images.
        window_size (int): Gaussian window size.
        sigma (float): Gaussian sigma.
        reduction (str): "none" returns per-image mean SSIM; "mean" returns a scalar mean.
        padding_mode (str): Padding mode for convolution-based statistics.
        luminance_weight (float): Exponent for luminance component.
        contrast_weight (float): Exponent for contrast component.
        structure_weight (float): Exponent for structure component.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]:
            - mean_ssim (torch.Tensor): If ``reduction=='none'``, shape (N,), else scalar.
            - ssim_map_n1hw (torch.Tensor): Per-pixel SSIM map after channel-averaging (N, 1, H, W),
              with invalid locations set to -1.
    """
    assert (
        img1_nchw.shape == img2_nchw.shape and img1_nchw.dim() == 4
    ), "img1/img2 must be NCHW and same shape"
    N, C, H, W = img1_nchw.shape
    assert valid_mask_n1hw.shape == (N, 1, H, W), "valid_mask_n1hw must be N,1,H,W"

    # Build Gaussian window (grouped conv over channels)
    device, dtype = img1_nchw.device, img1_nchw.dtype
    window = _gaussian_window(window_size, sigma, device, dtype)
    window = window.expand(C, 1, window_size, window_size).contiguous()

    # Use padding by switching to conv2d with padding and set padding_mode via F.pad
    pad = window_size // 2
    if pad > 0 and padding_mode != "zeros":

        def padit(x):
            return torch.nn.functional.pad(x, (pad, pad, pad, pad), mode=padding_mode)

        img1p, img2p = padit(img1_nchw), padit(img2_nchw)
        ssim_map = _ssim_map(
            img1p,
            img2p,
            window,
            data_range,
            padding=0,
            groups=C,
            luminance_weight=luminance_weight,
            contrast_weight=contrast_weight,
            structure_weight=structure_weight,
        )
        # ssim_map now has same H,W as original due to manual pad

        kernel_size = 2 * pad + 1
        inv_mask = 1.0 - valid_mask_n1hw.float()
        inv_dilated = torch.nn.functional.max_pool2d(
            inv_mask, kernel_size=kernel_size, stride=1, padding=pad
        )
        valid_mask_eroded_n1hw = 1.0 - inv_dilated
    else:
        ssim_map = _ssim_map(img1_nchw, img2_nchw, window, data_range, padding=pad, groups=C)
        valid_mask_eroded_n1hw = valid_mask_n1hw.float()

    # Average across channels → (N,1,H,W)
    ssim_map_n1hw = ssim_map.mean(dim=1, keepdim=True)

    # Sum over spatial dims
    valid_mask_eroded_n1hw = valid_mask_eroded_n1hw > 1e-8
    mean_ssim = (
        ssim_map_n1hw[valid_mask_eroded_n1hw].sum()
        / valid_mask_eroded_n1hw[valid_mask_eroded_n1hw].sum()
    )

    ssim_map_n1hw[~valid_mask_eroded_n1hw] = -1

    return mean_ssim, ssim_map_n1hw


def angle_error_mat(R1, R2):
    cos = (torch.trace(torch.mm(R1.T, R2)) - 1) / 2
    cos = torch.clamp(cos, -1.0, 1.0)  # numerical errors can make it out of bounds
    return torch.rad2deg(torch.abs(torch.acos(cos)))


def angle_error_vec(v1, v2):
    n = torch.norm(v1) * torch.norm(v2)
    cos_theta = torch.dot(v1, v2) / n
    cos_theta = torch.clamp(cos_theta, -1.0, 1.0)  # numerical errors can make it out of bounds
    return torch.rad2deg(torch.acos(cos_theta))


def compute_translation_error(t1, t2):
    return torch.norm(t1 - t2)


@torch.no_grad()
def compute_uv_error(uv_gt, uv_pred):
    return torch.norm(uv_gt - uv_pred, dim=1)


def compute_r_error(r_gt, r_pred):
    import math

    err = torch.abs(r_gt - r_pred)
    err = err % (2 * math.pi)
    return err
