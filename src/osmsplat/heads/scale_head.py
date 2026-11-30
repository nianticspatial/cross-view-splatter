import torch
import torch.nn as nn

from osmsplat.layers import Mlp


class ScaleHead(nn.Module):
    """
    ScaleHead predicts scale parameters.
    """

    def __init__(
        self,
        dim_in: int = 1024,
    ):
        super().__init__()
        self.token_norm = nn.LayerNorm(dim_in)
        self.scale_branch = Mlp(
            in_features=dim_in,
            hidden_features=dim_in,
            out_features=1,
            drop=0,
        )

    def forward(self, scale_token: torch.Tensor) -> list:
        """
        Forward pass to scene scale.
        """
        assert scale_token.dim() == 3, "scale_token should have shape (B, S, C)"
        B, S, C = scale_token.shape

        # scale tokens are repeated for each ground view, extract only one per batch
        scale_token = scale_token[:, 0, :]
        scale_token = self.token_norm(scale_token)
        scale = self.scale_branch(scale_token)
        scale = torch.exp(scale)  # activate to be positive
        return scale
