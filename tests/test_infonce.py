"""Kiểm thử bắt buộc cho InfoNCE và phần toán của tìm ảnh (HUONG_DAN_C mục 5)."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.eval.retrieval_metrics import retrieval_metrics
from src.models.retrieval import (
    info_nce,
    l2_normalize,
    load_image_embeddings,
    load_split,
    similarity,
)

SCALE = torch.tensor(math.log(1 / 0.07))


def _pair(n=8, d=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, d, generator=g), torch.randn(n, d, generator=g)


def test_loss_is_symmetric_in_roles():
    """Đổi vai ảnh và câu không làm đổi loss."""
    t, i = _pair()
    assert torch.allclose(info_nce(t, i, SCALE), info_nce(i, t, SCALE), atol=1e-6)


def test_matched_embeddings_beat_random():
    """Embedding khớp hoàn toàn phải cho loss nhỏ hơn embedding ngẫu nhiên."""
    t, i = _pair()
    assert info_nce(t, t.clone(), SCALE) < info_nce(t, i, SCALE)


def test_perfect_match_approaches_zero():
    t, _ = _pair(n=4, d=32)
    assert info_nce(t, t.clone(), SCALE).item() < 0.05


def test_loss_needs_matching_shapes():
    t, _ = _pair(n=8)
    with pytest.raises(ValueError):
        info_nce(t, torch.randn(5, 16), SCALE)


def test_temperature_sharpens_loss():
    """logit_scale lớn hơn -> phân phối nhọn hơn -> loss của cặp khớp nhỏ hơn."""
    t, _ = _pair()
    low = info_nce(t, t.clone(), torch.tensor(math.log(1 / 0.5)))
    high = info_nce(t, t.clone(), torch.tensor(math.log(1 / 0.01)))
    assert high < low


def test_l2_normalize_unit_norm():
    x = torch.randn(5, 16) * 10
    assert torch.allclose(l2_normalize(x).norm(dim=-1), torch.ones(5), atol=1e-6)


def test_similarity_shape_and_perfect_retrieval():
    """sim phải là [số câu, số ảnh] (G8) và cho R@1 = 100 khi câu trùng ảnh."""
    img = torch.randn(5, 16)
    sim = similarity(img.clone(), img)
    assert sim.shape == (5, 5)
    scores = retrieval_metrics(sim.numpy(), np.arange(5))
    assert scores["t2i_r1"] == 100.0 and scores["i2t_r1"] == 100.0


def test_load_split_maps_captions_to_images(tmp_path):
    ann = {
        "images": [{"id": "a", "file_name": "a.jpg"}, {"id": "b", "file_name": "b.jpg"}],
        "annotations": [
            {"id": 0, "image_id": "a", "caption": "con mèo"},
            {"id": 1, "image_id": "b", "caption": "con chó"},
            {"id": 2, "image_id": "a", "caption": "mèo nằm ngủ"},
        ],
    }
    path = tmp_path / "toy_test.json"
    path.write_text(json.dumps(ann, ensure_ascii=False), encoding="utf-8")
    image_ids, captions, txt2img = load_split(path)
    assert image_ids == ["a", "b"]
    assert captions == ["con mèo", "con chó", "mèo nằm ngủ"]
    assert txt2img == [0, 1, 0]


def test_load_image_embeddings_follows_requested_order(tmp_path):
    root = tmp_path / "clip_b32"
    root.mkdir()
    emb = np.arange(3 * 4, dtype=np.float32).reshape(3, 4)
    np.save(root / "toy.pooled.npy", emb)
    (root / "toy.ids.json").write_text(json.dumps(["x", "y", "z"]), encoding="utf-8")

    got, ids = load_image_embeddings([str(tmp_path)], "toy", ["z", "x"])
    assert ids == ["z", "x"]
    assert torch.allclose(got, torch.tensor(emb[[2, 0]]))

    with pytest.raises(KeyError):
        load_image_embeddings([str(tmp_path)], "toy", ["khong-ton-tai"])
