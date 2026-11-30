import cv2
import numpy as np
from torch import Tensor


def reshape_tokens_to_image(
    attention_map_2d: Tensor,
    h: int,
    w: int,
    patch_size: int = 14,
    num_special_tokens_q: int = 5,
    num_special_tokens_k: int = 0,
    normalize: bool = True,
) -> Tensor:
    """
    Reshape a 2D attention map into an image grid for visualization. Assumes that attention map is of shape [query_tokens, key_tokens].
    This method averages the attention weights across all query tokens for each key token, resulting in a 2D grid of key activations.
    Args:
        attention_map_2d (Tensor): 2D tensor of shape [query_tokens, key_tokens] representing attention weights.
        h (int): Height of the original image.
        w (int): Width of the original image.
        patch_size (int): Size of the patches to reshape the attention map.
        num_special_tokens (int): Number of special tokens to ignore in the attention map.
    Returns:
        Tensor: A 2D tensor of shape [h, w] representing the (normalized) key attention weights reshaped to the original image dimensions.
    """
    H_img, W_img = h, w
    H_patches = int(H_img // patch_size)
    W_patches = int(W_img // patch_size)

    attention_map_2d = attention_map_2d[num_special_tokens_q:, num_special_tokens_k:]

    # [query_tokens, key_tokens] -> [mean_key_token_activation] -> [H_patches, W_patches]
    attention_weights = attention_map_2d.mean(dim=0)  # average over query tokens / rows
    attention_weights_np = attention_weights.detach().cpu().float().numpy()

    attention_grid = attention_weights_np.reshape(H_patches, W_patches)

    upsampled_attention = cv2.resize(attention_grid, (W_img, H_img), interpolation=cv2.INTER_LINEAR)

    if not normalize:
        return upsampled_attention

    min_val_attn = upsampled_attention.min()
    max_val_attn = upsampled_attention.max()

    if max_val_attn == min_val_attn:
        normalized_attn = np.full_like(upsampled_attention, 0.5, dtype=np.float32)
    else:
        normalized_attn = (upsampled_attention - min_val_attn) / (
            max_val_attn - min_val_attn + 1e-9
        )
    return normalized_attn
