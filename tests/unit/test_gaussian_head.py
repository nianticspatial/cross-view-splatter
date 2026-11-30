import torch

from osmsplat.heads.gs_head import GSHead


def test_token_gaussian_head():
    dim_in = 2048
    patch_size = 14
    output_dim = 83
    gs_head_type = "3dgs_token"

    head = GSHead(
        dim_in=dim_in,
        patch_size=patch_size,
        output_dim=output_dim,
        gs_head_type=gs_head_type,
    )
    assert head is not None

    b = 4
    v = 2
    im_size = 518
    camera_tokens = 1
    register_tokens = 4

    rnd_token = torch.rand(
        b, v, (im_size // patch_size) ** 2 + register_tokens + camera_tokens, dim_in
    )
    rnd_tokens_list = [rnd_token for _ in range(24)]

    images = torch.rand(b, v, 3, im_size, im_size)
    patch_start_idx = camera_tokens + register_tokens

    raw_gaussians = head(rnd_tokens_list, images, patch_start_idx)
    assert raw_gaussians.shape == (b, v, im_size * im_size, output_dim)


def test_dpt_gaussian_head():
    from osmsplat.gaussian_splatting import GaussianCfg
    from osmsplat.gaussian_splatting.gaussian_adapter import GaussianAdapter
    from osmsplat.heads.gs_head import GSHead

    cfg = GaussianCfg(num_surfaces=2)
    adapter = GaussianAdapter(cfg)

    dim_in = 2048
    patch_size = 14
    output_dim = adapter.d_in
    gs_head_type = "3dgs_dpt"

    head = GSHead(
        dim_in=dim_in,
        patch_size=patch_size,
        output_dim=output_dim,
        gs_head_type=gs_head_type,
    )
    assert head is not None

    b = 4
    v = 2
    im_size = 518
    camera_tokens = 1
    register_tokens = 4

    rnd_token = torch.rand(
        b, v, (im_size // patch_size) ** 2 + register_tokens + camera_tokens, dim_in
    )
    rnd_tokens_list = [rnd_token for _ in range(24)]

    images = torch.rand(b, v, 3, im_size, im_size)
    patch_start_idx = camera_tokens + register_tokens

    raw_gaussians = head(rnd_tokens_list, images, patch_start_idx)
    assert raw_gaussians.shape == (b, v, im_size * im_size, output_dim)


if __name__ == "__main__":
    test_token_gaussian_head()
    test_dpt_gaussian_head()
