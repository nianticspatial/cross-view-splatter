import pytest
import torch


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU")
def test_gaussian_renderer():
    from osmsplat.gaussian_splatting import GaussianCfg
    from osmsplat.gaussian_splatting.gaussian_adapter import GaussianAdapter
    from osmsplat.gaussian_splatting.gaussian_render import (
        GaussianRenderer,
        GaussianRenderOutput,
    )

    device = "cuda"

    b = 1
    v = 2
    im_size = 518
    num_surfaces = 3

    cfg = GaussianCfg(num_surfaces=num_surfaces)
    adapter = GaussianAdapter(cfg).to(device)
    gs_output_dim = adapter.d_in
    sh_degree = adapter.d_sh

    # points in global 3d coordinates
    means = torch.rand(b, v, im_size * im_size, 3, device=device)

    # raw_gaussian outputs from gs_head
    raw_gaussians = torch.rand(b, v, im_size * im_size, gs_output_dim, device=device)

    # formatted Gaussian objects
    gaussians = adapter.forward(
        means=means,
        raw_gaussians=raw_gaussians,
    )
    gaussians = gaussians.to(means.device)

    assert gaussians.means.shape == (b, v * im_size * im_size * num_surfaces, 3)
    assert gaussians.covariances.shape == (b, v * im_size * im_size * num_surfaces, 3, 3)

    assert gaussians.harmonics.shape == (
        b,
        v * im_size * im_size * num_surfaces,
        3,
        sh_degree,
    )  # TODO: check for different sh_degrees
    assert gaussians.opacities.shape == (b, v * im_size * im_size * num_surfaces, 1)
    assert gaussians.scales.shape == (b, v * im_size * im_size * num_surfaces, 3)
    assert gaussians.rotations.shape == (b, v * im_size * im_size * num_surfaces, 4)

    # dummy extrinsics and intrinsics
    extrinsics = torch.eye(4, device=means.device).unsqueeze(0).unsqueeze(0).repeat(b, v, 1, 1)
    intrinsics = torch.eye(3, device=means.device).unsqueeze(0).unsqueeze(0).repeat(b, v, 1, 1)

    renderer = GaussianRenderer()

    gaussian_render_output: GaussianRenderOutput = renderer(
        gaussians=gaussians,
        extrinsics=extrinsics,
        intrinsics=intrinsics,
        image_shape=(im_size, im_size),
    )

    assert gaussian_render_output.color is not None
    assert gaussian_render_output.depth is not None
    assert gaussian_render_output.alpha is not None

    assert gaussian_render_output.color.shape == (b, v, 3, im_size, im_size)
    assert gaussian_render_output.depth.shape == (b, v, im_size, im_size)
    assert gaussian_render_output.alpha.shape == (b, v, im_size, im_size)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU")
def test_render_3dgs_gsplat():
    from osmsplat.gaussian_splatting.gsplat_3dgs import render_3dgs_gsplat

    b = 1
    extrinsics = torch.eye(4, device="cuda").unsqueeze(0).repeat(b, 1, 1)
    intrinsics = torch.eye(3, device="cuda").unsqueeze(0).repeat(b, 1, 1)
    im_size = 518

    means = torch.rand(b, im_size * im_size, 3, device="cuda")
    covariances = torch.eye(3, device="cuda").unsqueeze(0).repeat(b, im_size * im_size, 1, 1)
    harmonics = torch.rand(b, im_size * im_size, 3, 25, device="cuda")  # SH coefficients
    opacities = torch.rand(b, im_size * im_size, 1, device="cuda")
    rotations = torch.zeros(b, im_size * im_size, 4, device="cuda")
    rotations[:, :, 0] = 1.0  # Set the first component of the quaternion to 1

    near = 0.001
    far = 100.0
    colors, depths, alphas, _ = render_3dgs_gsplat(
        extrinsics=extrinsics,
        intrinsics=intrinsics,
        image_shape=(im_size, im_size),
        gaussian_means=means,
        gaussian_covariances=covariances,
        gaussian_sh_coefficients=harmonics,
        gaussian_opacities=opacities,
        scale_invariant=True,
        use_sh=True,
        near=near,
        far=far,
    )

    assert colors.shape == (b, 3, im_size, im_size)
    assert depths.shape == (b, im_size, im_size)
    assert alphas.shape == (b, im_size, im_size)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU")
def test_ortho():
    from osmsplat.gaussian_splatting.gsplat_3dgs import render_3dgs_gsplat

    b = 1
    extrinsics = torch.eye(4, device="cuda").unsqueeze(0).repeat(b, 1, 1)
    intrinsics = torch.eye(3, device="cuda").unsqueeze(0).repeat(b, 1, 1)
    im_size = 518

    means = torch.rand(b, im_size * im_size, 3, device="cuda")
    covariances = (
        torch.eye(3, device="cuda", requires_grad=True)
        .unsqueeze(0)
        .repeat(b, im_size * im_size, 1, 1)
    )
    harmonics = torch.rand(
        b, im_size * im_size, 3, 25, device="cuda", requires_grad=True
    )  # SH coefficients
    opacities = torch.rand(b, im_size * im_size, 1, device="cuda", requires_grad=True)
    rotations = torch.zeros(b, im_size * im_size, 4, device="cuda", requires_grad=False)
    rotations[:, :, 0] = 1.0  # Set the first component of the quaternion to 1

    near = 0.001
    far = 100.0

    optimizer = torch.optim.Adam([opacities], lr=1e-3)

    gt = torch.ones((b, 3, im_size, im_size), device="cuda") * 0.5

    gt_depth = torch.ones((b, im_size, im_size), device="cuda") * 0.5

    for i in range(1000):
        colors, depths, alphas, feats = render_3dgs_gsplat(
            extrinsics=extrinsics,
            intrinsics=intrinsics,
            image_shape=(im_size, im_size),
            gaussian_means=means,
            gaussian_covariances=covariances,
            gaussian_sh_coefficients=harmonics,
            gaussian_opacities=opacities,
            scale_invariant=True,
            use_sh=True,
            near=near,
            far=far,
            camera_model="ortho",
        )
        loss = ((depths - gt_depth) ** 2).mean()
        if i % 10 == 0:
            print("iter ", i)
            print("loss: ", ((colors - gt) ** 2).mean().item())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
