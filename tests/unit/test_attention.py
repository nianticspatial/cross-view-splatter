import torch

from osmsplat.layers.attention import Attention, CrossAttention


def test_attention_forward():
    """Test vanilla attention."""

    batch_size = 2
    num_tokens = 100
    dim = 1024
    num_heads = 8

    x = torch.randn(batch_size, num_tokens, dim)
    pos = torch.randn(batch_size, num_tokens, dim)

    attention_layer = Attention(dim=dim, num_heads=num_heads)
    output, attn = attention_layer(x, pos, return_attention=True)

    assert output.shape == (batch_size, num_tokens, dim), "Output shape mismatch"
    assert not torch.isnan(output).any(), "Output contains NaN values"


def test_cross_attention_forward():
    """Test cross attention."""

    batch_size = 2
    num_query_tokens = 50
    num_key_value_tokens = 100
    dim = 1024
    num_heads = 8

    query = torch.randn(batch_size, num_query_tokens, dim)
    key = torch.randn(batch_size, num_key_value_tokens, dim)
    value = torch.randn(batch_size, num_key_value_tokens, dim)
    qpos = torch.randn(batch_size, num_query_tokens, dim)
    kpos = torch.randn(batch_size, num_key_value_tokens, dim)

    cross_attention_layer = CrossAttention(dim=dim, num_heads=num_heads)
    output, attn = cross_attention_layer(query, key, value, qpos, kpos, return_attention=True)

    assert attn.shape == (
        batch_size,
        num_heads,
        num_query_tokens,
        num_key_value_tokens,
    ), "Attention shape mismatch"
    assert output.shape == (batch_size, num_query_tokens, dim), "Output shape mismatch"
    assert not torch.isnan(output).any(), "Output contains NaN values"


def test_cross_attention_block_forward():
    """Now test cross-attention within transformer block."""
    from osmsplat.layers.block import Block

    batch_size = 2
    num_tokens = 100
    dim = 1024
    num_heads = 8

    query = torch.randn(batch_size, num_tokens, dim)
    key = torch.randn(batch_size, num_tokens, dim)
    value = torch.randn(batch_size, num_tokens, dim)
    qpos = torch.randn(batch_size, num_tokens, dim)
    kpos = torch.randn(batch_size, num_tokens, dim)

    block_layer = Block(
        dim=dim, num_heads=num_heads, attn_class=CrossAttention
    )  # default attn_class is Attention

    visualization_dump = {}
    output = block_layer(
        query=query,
        key=key,
        value=value,
        qpos=qpos,
        kpos=kpos,
        visualization_dump=visualization_dump,
    )
    assert output.shape == (batch_size, num_tokens, dim), "Output shape mismatch"
    assert not torch.isnan(output).any(), "Output contains NaN values"


if __name__ == "__main__":
    test_cross_attention_block_forward()
    test_attention_forward()
    test_cross_attention_forward()
