import pytest

from osmsplat.models import resolve_weights_path


def test_local_paths_pass_through():
    assert resolve_weights_path(None) is None
    assert resolve_weights_path("pretrained_weights/x.ckpt") == "pretrained_weights/x.ckpt"


def test_hf_uri_is_downloaded(monkeypatch, tmp_path):
    calls = {}

    def fake_download(repo_id, filename, local_dir):
        calls.update(repo_id=repo_id, filename=filename, local_dir=local_dir)
        return str(tmp_path / filename)

    monkeypatch.setenv("OSMSPLAT_WEIGHTS_ROOT", str(tmp_path))
    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    path = resolve_weights_path(
        "hf://NianticSpatial/cross-view-splatter/cross_view_splatter_cvpr26.ckpt"
    )
    assert calls == {
        "repo_id": "NianticSpatial/cross-view-splatter",
        "filename": "cross_view_splatter_cvpr26.ckpt",
        "local_dir": str(tmp_path),
    }
    assert path.endswith("cross_view_splatter_cvpr26.ckpt")


def test_malformed_hf_uri():
    with pytest.raises(ValueError):
        resolve_weights_path("hf://only-one-part")
