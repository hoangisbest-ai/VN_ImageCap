import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from plot_attention import attention_grid, display_transform, upsample
from src.models import build_model
from src.train import greedy_fallback

CFG = {"type": "lstm", "d_model": 32, "emb": 16, "hidden": 24, "attn": 20, "dropout": 0.5, "lambda_attn": 1.0}


@pytest.mark.parametrize("n, g", [(49, 7), (50, 7), (197, 14)])
def test_attention_grid(n, g):
    alpha = torch.softmax(torch.randn(3, n), -1)
    grid = attention_grid(alpha)
    assert grid.shape == (3, g, g)
    if n == 50:  # CLIP: bỏ CLS, giữ đúng thứ tự vùng
        assert torch.equal(grid.flatten(1), alpha[:, 1:])


def test_attention_grid_bad_size():
    with pytest.raises(ValueError):
        attention_grid(torch.rand(2, 48))


def test_upsample_range():
    # upsample trả tỉ số so với mức đều (1,0 = đều), không còn min–max về [0, 1] (commit 134bba3)
    maps = upsample(torch.rand(4, 7, 7), 224)
    assert maps.shape == (4, 224, 224)
    assert maps.min() >= 0
    assert np.allclose(maps.mean(axis=(1, 2)), 1.0, atol=1e-3)
    assert np.allclose(upsample(torch.ones(2, 7, 7), 224), 1.0)


@pytest.mark.parametrize("encoder", ["resnet50", "clip_b32"])
def test_display_transform_size(encoder):
    img = display_transform(encoder)(Image.new("RGB", (640, 480)))
    assert img.size == (224, 224)


def test_greedy_return_attn():
    torch.manual_seed(0)
    model = build_model(CFG, feat_dim=40, vocab_size=30).eval()
    feats = torch.randn(3, 49, 40)
    with torch.no_grad():
        plain = greedy_fallback(model, feats, 12, 1, 2)
        seqs, attns = greedy_fallback(model, feats, 12, 1, 2, return_attn=True)
    assert seqs == plain
    for s, a in zip(seqs, attns):
        assert a.shape == (len(s), 49)
        assert torch.allclose(a.sum(-1), torch.ones(len(s)), atol=1e-5)


def test_main_end_to_end(tmp_path, monkeypatch):
    import plot_attention

    try:
        import matplotlib  # noqa: F401
    except ImportError:  # chưa cài matplotlib: vẫn kiểm phần nạp checkpoint, decode, lưới attention
        def fake_plot(img, words, maps, out):
            assert maps.shape == (len(words), img.height, img.width)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"")
        monkeypatch.setattr(plot_attention, "plot_one", fake_plot)

    torch.manual_seed(0)
    tok_path = ROOT / "artifacts" / "tok_syllable.json"
    from src.tokenizers import load_tokenizer

    vocab = len(load_tokenizer(str(tok_path)))
    feat_dir = tmp_path / "feat" / "resnet50"
    feat_dir.mkdir(parents=True)
    ids = ["a1", "b2"]
    np.save(feat_dir / "ktvic.npy", np.random.randn(2, 49, 16).astype(np.float16))
    (feat_dir / "ktvic.ids.json").write_text(json.dumps(ids), encoding="utf-8")
    img_dir = tmp_path / "img"
    img_dir.mkdir()
    for i in ids:
        Image.new("RGB", (320, 240), "white").save(img_dir / f"{i}.jpg")

    model = build_model(CFG, feat_dim=16, vocab_size=vocab)
    cfg = {"data": {"encoder": "resnet50"}, "tokenizer": str(tok_path), "model": CFG,
           "paths": {"feat_root": str(tmp_path / "feat")}, "decode": {"max_len": 6}}
    run = tmp_path / "E1_s1"
    run.mkdir()
    torch.save({"model": model.state_dict(), "config": cfg}, run / "best.pt")

    out = tmp_path / "fig"
    monkeypatch.setattr(sys, "argv", ["plot_attention.py", "--ckpt", str(run / "best.pt"), "--dataset", "ktvic",
                                      "--image-dir", str(img_dir), "--image-ids", *ids, "--out", str(out)])
    plot_attention.main()
    assert sorted(p.name for p in out.iterdir()) == ["attn_lstm_E1_s1_a1.png", "attn_lstm_E1_s1_b2.png"]
