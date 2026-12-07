"""Smoke test cho backend demo: hai tab phải chạy thật với checkpoint và đặc trưng giả.

Encoder ảnh và CLIP văn bản được thay bằng hàm giả để test không phải tải trọng số.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.demo import DemoBackend
from src.models import build_model
from src.tokenizers.syllable import SyllableTokenizer

ENCODER, T, D = "resnet50", 49, 2048
MODEL_CFG = {"type": "lstm", "d_model": 16, "emb": 16, "hidden": 16, "attn": 16,
             "dropout": 0.0, "lambda_attn": 1.0}


@pytest.fixture
def fake_encoder(monkeypatch):
    """Thay build_encoder để khỏi tải trọng số ResNet-50 ImageNet."""
    import scripts.extract_features as ef

    monkeypatch.setattr(ef, "build_encoder",
                        lambda name, device, pretrained=True: (
                            lambda im: torch.zeros(3, 224, 224),
                            lambda x: (torch.randn(x.size(0), T, D), None),
                        ))


def _make_checkpoint(tmp_path: Path) -> Path:
    vocab = dict(SyllableTokenizer().vocab)
    for w in ["một", "người", "đàn", "ông", "đang", "đi"]:
        vocab.setdefault(w, len(vocab))
    tok = SyllableTokenizer(vocab=vocab)
    tok_path = tmp_path / "tok.json"
    tok.save(tok_path)

    cfg = {"name": "TOY", "data": {"encoder": ENCODER}, "tokenizer": str(tok_path),
           "model": MODEL_CFG, "decode": {"max_len": 10}}
    torch.manual_seed(0)
    model = build_model(MODEL_CFG, feat_dim=D, vocab_size=len(tok))
    ckpt = tmp_path / "best.pt"
    torch.save({"model": model.state_dict(), "config": cfg}, ckpt)
    return ckpt


def _make_features(tmp_path: Path, n=5):
    feat_dir = tmp_path / "clip_b32"
    feat_dir.mkdir()
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    ids = [f"img{i}" for i in range(n)]
    np.save(feat_dir / "toy.pooled.npy", np.random.default_rng(0).standard_normal((n, 512)).astype("float32"))
    (feat_dir / "toy.ids.json").write_text(json.dumps(ids), encoding="utf-8")
    for i in ids[:-1]:  # cố ý thiếu file ảnh cuối, dùng cả đuôi hoa .JPG như OpenViIC
        ext = ".JPG" if i == ids[0] else ".jpg"
        Image.new("RGB", (32, 32), "red").save(img_dir / f"{i}{ext}")
    return feat_dir / "toy.pooled.npy", img_dir, ids


def test_caption_tab_produces_text(tmp_path, fake_encoder):
    backend = DemoBackend(checkpoint_path=str(_make_checkpoint(tmp_path)))
    assert backend.model is not None and backend.encoder_name == ENCODER
    for decode in ("greedy", "beam3", "beam5"):
        caption, meta = backend.generate_caption(Image.new("RGB", (64, 64)), decode)
        assert isinstance(caption, str) and caption
        assert decode in meta and ENCODER in meta


def test_caption_tab_without_checkpoint_explains(tmp_path):
    caption, meta = DemoBackend().generate_caption(Image.new("RGB", (8, 8)), "beam3")
    assert "--checkpoint" in caption and "chờ checkpoint" in meta


def test_caption_tab_without_image():
    caption, _ = DemoBackend().generate_caption(None, "greedy")
    assert "tải lên" in caption.lower()


def test_search_tab_returns_ranked_images(tmp_path, monkeypatch):
    feats, img_dir, ids = _make_features(tmp_path)
    backend = DemoBackend(features_path=str(feats), image_dir=str(img_dir))
    assert backend.image_ids == ids

    monkeypatch.setattr(backend, "_get_clip", lambda: (None, None))
    monkeypatch.setattr("src.models.retrieval.encode_texts",
                        lambda m, t, texts, dev, bs=256: torch.ones(1, 512) / np.sqrt(512))

    results = backend.search_images("một con mèo", top_k=4)
    assert 0 < len(results) <= 4
    for image, label in results:
        assert isinstance(image, Image.Image)
        assert "cosine" in label


def test_search_tab_needs_features():
    assert DemoBackend().search_images("xin chào", 4) == []


def test_search_tab_ignores_blank_query(tmp_path):
    feats, img_dir, _ = _make_features(tmp_path)
    backend = DemoBackend(features_path=str(feats), image_dir=str(img_dir))
    assert backend.search_images("   ", 4) == []


def test_checkpoint_without_config_is_rejected(tmp_path):
    bad = tmp_path / "bad.pt"
    torch.save({"model": {}}, bad)
    with pytest.raises(ValueError, match="config"):
        DemoBackend(checkpoint_path=str(bad))
