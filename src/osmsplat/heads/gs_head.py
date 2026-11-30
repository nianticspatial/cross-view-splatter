from typing import List, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from osmsplat.gaussian_splatting.utils import rgb_to_sh
from osmsplat.heads.dpt_head import DPTHead, custom_interpolate
from osmsplat.heads.head_act import activate_head


class GSHead(nn.Module):
    def __init__(
        self,
        dim_in: int,
        patch_size: int = 14,
        output_dim: int = 83,
        W: int = 518,
        H: int = 518,
        gs_head_type: str = "3dgs_dpt",
        **kwargs,
    ):
        super().__init__()

        if gs_head_type == "3dgs_token":
            self._head = GSTokenHead(
                dim_in=dim_in, patch_size=patch_size, output_dim=output_dim, W=W, H=H, **kwargs
            )
        elif gs_head_type.startswith("3dgs_dpt"):
            self._head = GSDPTHead(
                dim_in=dim_in,
                patch_size=patch_size,
                output_dim=output_dim,
                anysplat_arch=gs_head_type.endswith("_anysplat"),
                **kwargs,
            )
        else:
            raise ValueError(f"Unknown gs_head_type: {gs_head_type}")

    def forward(self, tokens, images, patch_start_idx):
        raw_gaussians = self._head(tokens, images, patch_start_idx)
        return raw_gaussians


class GSDPTHead(DPTHead):
    """
    DPT head for predicting per-pixel Gaussian parameters from various layers of decoder tokens.
    """

    def __init__(
        self,
        dim_in: int,
        patch_size: int = 14,
        output_dim: int = 4,
        activation: str = "linear",
        conf_activation: str = "expp1",
        features: int = 256,
        out_channels: List[int] = [256, 512, 1024, 1024],
        intermediate_layer_idx: List[int] = [4, 11, 17, 23],
        pos_embed: bool = True,
        feature_only: bool = False,
        down_ratio: int = 1,
        direct_sh0_inject: bool = True,
        use_rgb_inject: bool = True,
        anysplat_arch: bool = False,
    ):
        if anysplat_arch:
            assert dim_in == 2048
            activation = "linear"
            conf_activation = "expp1"
            features = 256

        super().__init__(
            dim_in=dim_in,
            patch_size=patch_size,
            output_dim=output_dim + 1,
            activation=activation,
            conf_activation=conf_activation,
            features=features,
            out_channels=out_channels,
            intermediate_layer_idx=intermediate_layer_idx,
            pos_embed=pos_embed,
            feature_only=feature_only,
            down_ratio=down_ratio,
        )
        self.anysplat_arch = anysplat_arch
        self.direct_sh0_inject = direct_sh0_inject

        self.use_rgb_inject = use_rgb_inject

        if self.anysplat_arch:
            head_features_1 = 128
            # head_features_2 = ( 128 if output_dim > 50 else 32 )  # sh=0, head_features_2 = 32; sh=4, head_features_2 = 128
            head_features_2 = 128

            if self.use_rgb_inject:
                self.rgb_inject = nn.Sequential(
                    nn.Conv2d(3, head_features_2, 7, 1, 3),
                    nn.ReLU(),
                )

            self.scratch.output_conv2 = nn.Sequential(
                nn.Conv2d(head_features_1, head_features_2, kernel_size=3, stride=1, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(head_features_2, output_dim + 1, kernel_size=1, stride=1, padding=0),
            )

        else:
            if self.use_rgb_inject:
                self.rgb_inject = nn.Sequential(
                    nn.Conv2d(3, output_dim + 1, 7, 1, 3),
                    nn.ReLU(),
                )

    def _forward_impl(
        self,
        aggregated_tokens_list: List[torch.Tensor],
        images: torch.Tensor,
        patch_start_idx: int,
        frames_start_idx: int = None,
        frames_end_idx: int = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """ """
        if frames_start_idx is not None and frames_end_idx is not None:
            images = images[:, frames_start_idx:frames_end_idx].contiguous()

        B, S, _, H, W = images.shape

        patch_h, patch_w = H // self.patch_size, W // self.patch_size

        out = []
        dpt_idx = 0

        for layer_idx in self.intermediate_layer_idx:
            x = aggregated_tokens_list[layer_idx][:, :, patch_start_idx:].contiguous()

            # Select frames if processing a chunk
            if frames_start_idx is not None and frames_end_idx is not None:
                x = x[:, frames_start_idx:frames_end_idx].contiguous()

            x = x.view(B * S, -1, x.shape[-1])

            x = self.norm(x)

            x = x.permute(0, 2, 1).reshape((x.shape[0], x.shape[-1], patch_h, patch_w))

            x = self.projects[dpt_idx](x)
            if self.pos_embed:
                x = self._apply_pos_embed(x, W, H)
            x = self.resize_layers[dpt_idx](x)

            out.append(x)
            dpt_idx += 1

        # Fuse features from multiple layers.
        out = self.scratch_forward(out)

        if self.anysplat_arch:
            # Interpolate fused output to match target image resolution.
            out = F.interpolate(out, size=(H, W), mode="bilinear", align_corners=True)
            if self.use_rgb_inject:
                out = out + self.rgb_inject(rearrange(images, "b v c h w -> (b v) c h w", b=B, v=S))

            if self.pos_embed:
                out = self._apply_pos_embed(out, W, H)

            out = self.scratch.output_conv2(out)
        else:
            # Interpolate fused output to match target image resolution.
            out = custom_interpolate(
                out,
                (
                    int(patch_h * self.patch_size / self.down_ratio),
                    int(patch_w * self.patch_size / self.down_ratio),
                ),
                mode="bilinear",
                align_corners=True,
            )
            if self.pos_embed:
                out = self._apply_pos_embed(out, W, H)
            if self.feature_only:
                return out.view(B, S, *out.shape[1:])
            out = self.scratch.output_conv2(out)
            # Inject RGB into the output
            if self.use_rgb_inject:
                out += self.rgb_inject(
                    rearrange(rgb_to_sh(images), "b v c h w -> (b v) c h w", b=B, v=S)
                )
        preds, conf = activate_head(
            out, activation=self.activation, conf_activation=self.conf_activation
        )
        preds = preds.view(B, S, *preds.shape[1:])
        conf = conf.view(B, S, *conf.shape[1:])
        return preds, conf

    def forward(self, tokens, images, patch_start_idx, frames_chunk_size=8):
        raw_gaussians, confidence = super().forward(tokens, images, patch_start_idx)

        if (not self.anysplat_arch) and self.direct_sh0_inject:
            # Directly inject RGB into the zeroth-order SH coefficient
            # Alternative is to inject using a small CNN layer before output activation
            images = rgb_to_sh(images)
            rgb = rearrange(images, "b v c h w -> b v h w c")
            sh_0_idx = 1 + 3 + 4  # opacities + scales + rotations
            d_sh = (raw_gaussians.shape[-1] - sh_0_idx) // 3
            raw_gaussians[..., sh_0_idx + 0] += rgb[..., 0]  # R_sh0
            raw_gaussians[..., sh_0_idx + d_sh] += rgb[..., 1]  # G_sh0
            raw_gaussians[..., sh_0_idx + 2 * d_sh] += rgb[..., 2]  # B_sh0

        raw_gaussians = rearrange(
            raw_gaussians,
            "b v h w o -> b v (h w) o",
        )
        return raw_gaussians


class GSTokenHead(nn.Module):
    """
    Head for predicting Gaussian parameters from decoder tokens. Each token is decoded into patch_size * patch_size Gaussians.
    Note, does not work very well.
    """

    def __init__(
        self,
        dim_in: int,
        patch_size: int = 14,
        output_dim: int = 83,
        H: int = 518,
        W: int = 518,
    ):
        super().__init__()
        self.H, self.W = H, W
        self.patch_size = patch_size
        self.output_dim = output_dim

        # 2 layer MLP
        self.mlp = nn.Sequential(
            nn.ReLU(),
            nn.Linear(
                dim_in,
                1
                * patch_size**2
                * output_dim,  # output_dim * patch_size**2 to each pixel in the patch
            ),
        )
        self.rgb_inject = nn.Sequential(
            nn.Conv2d(3, output_dim, 7, 1, 3),
            nn.Sigmoid(),
        )

    def forward(self, tokens, images, patch_start_idx):
        assert isinstance(tokens, list), "tokens should be a list of tensors"

        b, v, c, h, w = images.shape
        token = tokens[-1]

        # Apply MLP to the tokens excluding register tokens
        x = self.mlp(token[:, :, patch_start_idx:, :])
        # Reshape for per-pixel output [b, v, h*w, output_dim]
        x = rearrange(
            x,
            "b v (h w) (p2 o) -> b v (h w p2) o",
            h=self.H // self.patch_size,
            w=self.W // self.patch_size,
            p2=self.patch_size**2,
            o=self.output_dim,
        )
        rgb_inject = self.rgb_inject(
            rearrange(rgb_to_sh(images), "b v c h w -> (b v) c h w", b=b, v=v)
        )
        rgb_inject = rearrange(rgb_inject, "(b v) o h w -> b v (h w) o", b=b, v=v)
        raw_gaussians = x + rgb_inject
        return raw_gaussians
