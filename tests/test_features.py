import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import extract_features as ef


def _make_images(folder: Path, n: int):
    folder.mkdir()
    rng = np.random.default_rng(0)
    for k in range(n):
        arr = rng.integers(0, 255, (120 + 10 * k, 160, 3), dtype=np.uint8)
        Image.fromarray(arr).save(folder / f"img_{k:03d}.jpg")
    (folder / "img_bad.jpg").write_bytes(b"not an image")
    (folder / "notes.txt").write_text("bỏ qua", encoding="utf-8")


def test_resnet_shape_ids_failed_and_resume(tmp_path):
    img = tmp_path / "img"
    _make_images(img, 5)
    # pretrained=False: không tải trọng số, chỉ kiểm tra shape và luồng ghi file
    npy = ef.extract("resnet50", "toy", img, tmp_path / "feat", batch_size=4, num_workers=0, pretrained=False, device="cpu")
    feats = np.load(npy, mmap_mode="r")
    assert feats.shape == (6, 49, 2048) and feats.dtype == np.float16
    ids = json.loads((npy.parent / "toy.ids.json").read_text())
    assert ids == ["img_000", "img_001", "img_002", "img_003", "img_004", "img_bad"]
    assert not np.isnan(feats).any()
    assert not feats[ids.index("img_bad")].any()
    assert feats[0].any()
    assert "img_bad" in (npy.parent / "toy.failed.txt").read_text()

    before = np.array(feats)
    del feats
    ef.extract("resnet50", "toy", img, tmp_path / "feat", batch_size=4, num_workers=0, pretrained=False, device="cpu")
    assert np.array_equal(np.load(npy), before)


def test_clip_hook_matches_pooled():
    pytest.importorskip("open_clip")
    transform, fn = ef.build_encoder("clip_b32", torch.device("cpu"), pretrained=True)
    x = torch.stack([transform(Image.new("RGB", (300, 200), c)) for c in [(255, 0, 0), (0, 128, 255)]])
    with torch.no_grad():
        tokens, pooled = fn(x)
    assert tokens.shape == (2, 50, 768) and pooled.shape == (2, 512)
    assert torch.allclose(tokens[:, 0] @ fn.model.visual.proj, pooled, atol=1e-3)
