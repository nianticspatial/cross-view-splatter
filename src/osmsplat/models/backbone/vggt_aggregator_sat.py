import logging
from dataclasses import dataclass
from typing import List, Literal, Optional, Tuple

import torch
import torch.nn as nn

from osmsplat.layers.attention import CrossAttention
from osmsplat.layers.block import AlternativeBlock, AlternativeBlockV2, Block
from osmsplat.models.backbone.vggt_aggregator import (
    Aggregator,
    AggregatorConfig,
    slice_expand_and_flatten,
)

logger = logging.getLogger(__name__)


@dataclass
class AggregatorSatConfig(AggregatorConfig):
    """
    Inherits from AggregatorConfig and adds specific parameters for metadata images.
    """

    name: str = "aggregator_sat"
    metadata_attention: Literal[
        "cross_attention", "alternate_attention", "alternate_attention_v2"
    ] = "alternate_attention"
    sat_patch_embed: Literal[
        "dinov2_vits14_reg",
        "dinov2_vitb14_reg",
        "dinov2_vitl14_reg",
    ] = "dinov2_vits14_reg"
    meta_block_depth: int = 24  # TODO: maybe remove this flag
    aa_order: tuple[str] = ("frame", "meta", "global")
    use_sat_camera_token: bool = True
    sat_camera_token_in: Literal["img", "sat"] = "sat"
    cross_attention_query: Literal["sat", "img"] = "sat"
    meta_self_attention_acts_on: Literal["query", "kv"] = "query"
    predict_scale: bool = False


class AggregatorSat(Aggregator):
    """
    Aggregator for satellite images using a Vision Transformer (ViT) backbone.
    """

    def __init__(
        self,
        cfg: AggregatorSatConfig = AggregatorSatConfig(),
        img_size=518,
        patch_size=14,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4.0,
        num_register_tokens=4,
        block_fn=Block,
        qkv_bias=True,
        proj_bias=True,
        ffn_bias=True,
        patch_embed="dinov2_vitl14_reg",
        aa_order=["frame", "meta", "global"],
        aa_block_size=1,
        qk_norm=True,
        rope_freq=100,
        init_values=0.01,
    ):
        super().__init__(
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            num_register_tokens=num_register_tokens,
            block_fn=block_fn,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            ffn_bias=ffn_bias,
            patch_embed=patch_embed,
            aa_order=aa_order,
            aa_block_size=aa_block_size,
            qk_norm=qk_norm,
            rope_freq=rope_freq,
            init_values=init_values,
        )

        self.cfg = cfg
        self.aa_order = self.cfg.aa_order

        # base ViT: dinov2_vitb14_reg: need to project 768 -> 1024
        self.sat_patch_embed = self.__build_patch_embed__(
            patch_embed=self.cfg.sat_patch_embed,
            img_size=img_size,
            patch_size=patch_size,
            num_register_tokens=num_register_tokens,
        )

        # Projector from satellite patch embed dim to aggregator embed dim
        self.sat_projector = nn.Sequential(
            nn.Linear(self.sat_patch_embed.embed_dim, embed_dim), nn.GELU()
        )

        if self.cfg.metadata_attention == "alternate_attention":
            self.meta_blocks = nn.ModuleList(
                [
                    AlternativeBlock(
                        dim=embed_dim,
                        num_heads=num_heads,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias,
                        proj_bias=proj_bias,
                        ffn_bias=ffn_bias,
                        init_values=init_values,
                        qk_norm=qk_norm,
                        rope=self.rope,
                    )
                    for _ in range(self.cfg.meta_block_depth)
                ]
            )
        elif self.cfg.metadata_attention == "cross_attention":
            self.meta_blocks = nn.ModuleList(
                [
                    Block(
                        dim=embed_dim,
                        num_heads=num_heads,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias,
                        proj_bias=proj_bias,
                        ffn_bias=ffn_bias,
                        init_values=init_values,
                        qk_norm=qk_norm,
                        rope=self.rope,
                        attn_class=CrossAttention,  # Use CrossAttention for meta blocks
                    )
                    for _ in range(self.cfg.meta_block_depth)
                ]
            )
        elif self.cfg.metadata_attention == "alternate_attention_v2":
            self.meta_blocks = nn.ModuleList(
                [
                    AlternativeBlockV2(
                        dim=embed_dim,
                        num_heads=num_heads,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias,
                        proj_bias=proj_bias,
                        ffn_bias=ffn_bias,
                        init_values=init_values,
                        qk_norm=qk_norm,
                        rope=self.rope,
                    )
                    for _ in range(self.cfg.meta_block_depth)
                ]
            )

        # Satellite camera token, used for cross attention with satellite patch tokens
        if self.cfg.use_sat_camera_token:
            self.sat_camera_token = nn.Parameter(torch.randn(1, 2, 1, embed_dim))

        if self.cfg.predict_scale:
            self.scale_token = nn.Parameter(torch.randn(embed_dim))  # (C)

        assert (
            depth % self.cfg.meta_block_depth == 0
        ), f"Depth {depth} must be divisible by meta_block_depth {self.cfg.meta_block_depth}"
        self.meta_ratio = depth // self.cfg.meta_block_depth

        # start index logic
        self.sat_patch_start_idx = 0
        if self.cfg.sat_camera_token_in == "img":
            self.patch_start_idx += 1
        elif self.cfg.sat_camera_token_in == "sat":
            self.sat_patch_start_idx += 1

        if self.cfg.predict_scale:
            self.patch_start_idx += 1  # scale token added

    def _process_meta_attention(
        self,
        query_tokens,
        kv_tokens,
        B,
        S,
        P,
        C,
        meta_idx,
        qpos=None,
        kpos=None,
        visualization_dump=None,
        meta_self_attention_acts_on="query",
    ):
        """
        Process meta data attention blocks. We keep tokens in shape (B*S, P, C).
        """
        # If needed, reshape tokens or positions:
        if query_tokens.shape[0] != B * S:
            query_tokens = query_tokens.view(B, S, -1, C).view(B * S, -1, C)

        if qpos is not None and qpos.shape[0] != B * S:
            qpos = qpos.view(B, S, -1, 2).view(B * S, -1, 2)
        if kpos is not None and kpos.shape != (B * S, P - self.patch_start_idx, 2):
            kpos = kpos.view(B, S, -1, 2).view(B * S, -1, 2)

        intermediates = []
        # by default, self.aa_block_size=1, which processes one block at a time
        for _ in range(self.aa_block_size):
            query_tokens = self.meta_blocks[meta_idx](
                query=query_tokens,
                key=kv_tokens,
                value=kv_tokens,
                qpos=qpos,
                kpos=kpos,
                visualization_dump=visualization_dump,
                meta_self_attention_acts_on=meta_self_attention_acts_on,
            )
            meta_idx += 1
            intermediates.append(query_tokens.view(B, S, -1, C))

        return query_tokens, meta_idx, intermediates

    def forward(
        self,
        images: torch.Tensor,
        meta: dict = None,
        visualization_dump: Optional[dict] = None,
    ) -> Tuple[List[torch.Tensor], int]:
        """
        Args:
            images (torch.Tensor): Input images with shape [B, S, 3, H, W], in range [0, 1].
                B: batch size, S: sequence length, 3: RGB channels, H: height, W: width

        Returns:
            (list[torch.Tensor], int):
                The list of outputs from the attention blocks,
                and the patch_start_idx indicating where patch tokens begin.
        """
        B, S, C_in, H, W = images.shape

        if C_in != 3:
            raise ValueError(f"Expected 3 input channels, got {C_in}")

        device = images.device

        # Normalize images and reshape for patch embed
        images = (images - self._resnet_mean) / self._resnet_std

        # Reshape to [B*S, C, H, W] for patch embedding
        images = images.view(B * S, C_in, H, W)
        patch_tokens = self.patch_embed(images)
        del images

        if isinstance(patch_tokens, dict):
            patch_tokens = patch_tokens["x_norm_patchtokens"]

        # if visualization_dump is not None:
        #    visualization_dump["patch_tokens"] = patch_tokens.detach()

        _, P, C = patch_tokens.shape

        if meta is not None and meta.get("sat") is not None:
            sat = meta["sat"]
            B_sat, S_sat, C_sat, H_sat, W_sat = sat.shape

            if S_sat != 1:
                assert (
                    S_sat == S
                ), f"Expected number of views in sat {S_sat} to match image views {S}"

            sat = (sat - self._resnet_mean) / self._resnet_std
            sat = sat.view(B * S_sat, 3, H_sat, W_sat)

            sat_patch_tokens = self.sat_patch_embed(sat)["x_norm_patchtokens"]

            sat_patch_tokens = self.sat_projector(sat_patch_tokens)  # [B*V, num_tokens, embed_dim]

            if visualization_dump is not None:
                visualization_dump["sat_patch_tokens"] = sat_patch_tokens.detach()

            # sat_patch_tokens are shape (B, 1369, C)
            # Use torch.expand to share gradients across views S
            if S_sat == 1:
                sat_patch_tokens = sat_patch_tokens.view(B, 1, -1, C)
                sat_patch_tokens = sat_patch_tokens.expand(B, S, -1, -1)
            sat_patch_tokens = sat_patch_tokens.contiguous().view(B * S, -1, C)
            del sat

        # Expand camera and register tokens to match batch size and sequence length
        # torch.Size([1, 2, 1, 1024]) torch.Size([1, 2, 4, 1024])
        camera_token = slice_expand_and_flatten(
            self.camera_token, B, S
        )  # torch.Size([b*v, 1, 1024])
        register_token = slice_expand_and_flatten(
            self.register_token, B, S
        )  # torch.Size([b*v, 4, 1024])

        if self.cfg.predict_scale:
            # (C) -> (1,1,C) (B*V, 1, C)
            scale_token = (
                self.scale_token.unsqueeze(0).unsqueeze(0).repeat(B * S, 1, 1)
            )  # (B*S, 1, C)

        # Concatenate special tokens with sat patch tokens
        if self.cfg.use_sat_camera_token and meta is not None:
            sat_camera_token = slice_expand_and_flatten(self.sat_camera_token, B, S)
            if self.cfg.sat_camera_token_in == "img":
                if self.cfg.predict_scale:
                    tokens = torch.cat(
                        [camera_token, sat_camera_token, scale_token, register_token, patch_tokens],
                        dim=1,
                    )
                else:
                    tokens = torch.cat(
                        [camera_token, sat_camera_token, register_token, patch_tokens], dim=1
                    )
            else:
                sat_patch_tokens = torch.cat([sat_camera_token, sat_patch_tokens], dim=1)
                if self.cfg.predict_scale:
                    tokens = torch.cat(
                        [camera_token, scale_token, register_token, patch_tokens], dim=1
                    )
                else:
                    tokens = torch.cat([camera_token, register_token, patch_tokens], dim=1)
        else:
            if self.cfg.predict_scale:
                tokens = torch.cat([camera_token, scale_token, register_token, patch_tokens], dim=1)
            else:
                tokens = torch.cat([camera_token, register_token, patch_tokens], dim=1)

        del camera_token
        del register_token
        del patch_tokens

        pos = None
        sat_pos = None
        if self.rope is not None:
            pos = self.position_getter(
                B * S, H // self.patch_size, W // self.patch_size, device=device
            )
            if meta is not None:
                sat_pos = self.position_getter(
                    B * S,
                    H_sat // self.sat_patch_embed.patch_size,
                    W_sat // self.sat_patch_embed.patch_size,
                    device=device,
                )

        if self.patch_start_idx > 0:
            # do not use position embedding for special tokens (camera and register tokens)
            # so set pos to 0 for the special tokens
            pos = pos + 1
            pos_special = torch.zeros(B * S, self.patch_start_idx, 2).to(device).to(pos.dtype)
            pos = torch.cat([pos_special, pos], dim=1)

        if self.sat_patch_start_idx > 0 and meta is not None:
            # do not use position embedding for sat_camera_token
            sat_pos = sat_pos + 1
            pos_sat_special = (
                torch.zeros(B * S, self.sat_patch_start_idx, 2).to(device).to(pos.dtype)
            )
            sat_pos = torch.cat([pos_sat_special, sat_pos], dim=1)

        # update P because we added special tokens
        _, P, C = tokens.shape

        frame_idx = 0
        global_idx = 0
        meta_idx = 0
        output_list = []
        meta_output_list = []

        for _ in range(self.aa_block_num):
            for attn_type in self.aa_order:
                if attn_type == "frame":
                    tokens, frame_idx, frame_intermediates = self._process_frame_attention(
                        tokens,
                        B,
                        S,
                        P,
                        C,
                        frame_idx,
                        pos=pos,
                        visualization_dump=None,
                    )
                elif attn_type == "global":
                    tokens, global_idx, global_intermediates = self._process_global_attention(
                        tokens,
                        B,
                        S,
                        P,
                        C,
                        global_idx,
                        pos=pos,
                        visualization_dump=None,
                    )
                elif attn_type == "meta" and meta is not None:
                    if frame_idx % self.meta_ratio == 0:
                        # Process meta-cross attention
                        if self.cfg.cross_attention_query == "sat":
                            sat_patch_tokens, meta_idx, meta_intermediates = (
                                self._process_meta_attention(
                                    sat_patch_tokens,
                                    tokens,
                                    B,
                                    S,
                                    P,
                                    C,
                                    meta_idx,
                                    qpos=sat_pos,
                                    kpos=pos,
                                    visualization_dump=visualization_dump,
                                )
                            )
                        elif self.cfg.cross_attention_query == "img":
                            tokens, meta_idx, meta_intermediates = self._process_meta_attention(
                                tokens,
                                sat_patch_tokens,
                                B,
                                S,
                                P,
                                C,
                                meta_idx,
                                qpos=pos,  # query position
                                kpos=sat_pos,  # kv position
                                visualization_dump=visualization_dump,
                                meta_self_attention_acts_on=self.cfg.meta_self_attention_acts_on,
                            )
                elif attn_type == "meta" and meta is None:
                    continue
                else:
                    raise ValueError(f"Unknown attention type: {attn_type}")

                torch.cuda.empty_cache()

            # only these layers are used in output heads
            used_intermediate_layer_idx = [4, 11, 17, 23]
            if _ not in used_intermediate_layer_idx:
                output_list.append(torch.empty(0))
                if meta is not None:
                    meta_output_list.append(torch.empty(0))
            else:
                for i in range(len(frame_intermediates)):
                    # concat frame and global intermediates, [B x S x P x 2C]
                    concat_inter = torch.cat(
                        [frame_intermediates[i], global_intermediates[i]],
                        dim=-1,
                    )
                    output_list.append(concat_inter)
                    if meta is not None:
                        meta_intermediates[i] = meta_intermediates[i].contiguous()
                        meta_output_list.append(meta_intermediates[i])

        del concat_inter
        del frame_intermediates
        del global_intermediates

        out_dict = {
            "output_list": output_list,
            "patch_start_idx": self.patch_start_idx,
            "meta_output_list": meta_output_list,
            "sat_patch_start_idx": self.sat_patch_start_idx,
        }
        if self.cfg.use_sat_camera_token and meta is not None:
            if self.cfg.sat_camera_token_in == "img":
                if tokens.shape[:2] != (B, S):
                    tokens = tokens.view(B, S, -1, C)
                out_sat_camera_token = tokens[:, :, 1, :]
            if self.cfg.sat_camera_token_in == "sat":
                if sat_patch_tokens.shape[:2] != (B, S):
                    sat_patch_tokens = sat_patch_tokens.view(B, S, -1, C)
                out_sat_camera_token = sat_patch_tokens[:, :, 0, :]
            out_dict["sat_camera_token"] = out_sat_camera_token

            if self.cfg.cross_attention_query == "img":
                out_dict["num_special_tokens_q"] = self.patch_start_idx
                out_dict["num_special_tokens_k"] = self.sat_patch_start_idx
            elif self.cfg.cross_attention_query == "sat":
                out_dict["num_special_tokens_q"] = self.sat_patch_start_idx
                out_dict["num_special_tokens_k"] = self.patch_start_idx

        if self.cfg.predict_scale:
            if self.cfg.use_sat_camera_token and self.cfg.sat_camera_token_in == "img":
                if tokens.shape[:2] != (B, S):
                    tokens = tokens.view(B, S, -1, C)
                out_scale_token = tokens[:, :, 2, :]  # after camera token
            elif self.cfg.use_sat_camera_token and self.cfg.sat_camera_token_in == "sat":
                if tokens.shape[:2] != (B, S):
                    tokens = tokens.view(B, S, -1, C)
                out_scale_token = tokens[:, :, 1, :]  # after camera token
            elif not self.cfg.use_sat_camera_token:
                if tokens.shape[:2] != (B, S):
                    tokens = tokens.view(B, S, -1, C)
                out_scale_token = tokens[:, :, 1, :]  # after camera token
            out_dict["scale_token"] = out_scale_token
        return out_dict
