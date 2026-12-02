"""Đánh giá đầu-cuối (G8): dựng một run giả hoàn chỉnh rồi chạy src.evaluate thật."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.evaluate import evaluate
from src.models import build_model
from src.tokenizers.syllable import SyllableTokenizer

SPLIT, DATASET, ENCODER = "toy_test", "toy", "resnet50"
N_IMG, T, D = 6, 4, 16
CAPTIONS = [
    "một người đàn ông đang đi bộ",
    "hai con chó chạy trên bãi biển",
    "cô gái mặc áo dài trắng",
    "chiếc xe máy đỗ bên vỉa hè",
    "người bán hàng ở chợ quê",
    "trẻ em chơi bóng trong sân",
]
MODEL_CFG = {"type": "lstm", "d_model": 16, "emb": 16, "hidden": 16, "attn": 16,
             "dropout": 0.0, "lambda_attn": 1.0}


def _build_run(tmp_path: Path):
    """Tạo annotations + đặc trưng + config.yaml + best.pt giống hệt bố cục thật."""
    data_root, feat_root = tmp_path / "data", tmp_path / "feats"
    ann_dir = data_root / "annotations"
    ann_dir.mkdir(parents=True)
    (feat_root / ENCODER).mkdir(parents=True)

    ids = [f"img{i:03d}" for i in range(N_IMG)]
    ann = {
        "images": [{"id": i, "file_name": f"{i}.jpg"} for i in ids],
        "annotations": [{"id": k, "image_id": i, "caption": c}
                        for k, (i, c) in enumerate(zip(ids, CAPTIONS))],
    }
    (ann_dir / f"{SPLIT}.json").write_text(json.dumps(ann, ensure_ascii=False), encoding="utf-8")

    rng = np.random.default_rng(0)
    np.save(feat_root / ENCODER / f"{DATASET}.npy", rng.standard_normal((N_IMG, T, D), dtype=np.float32))
    (feat_root / ENCODER / f"{DATASET}.ids.json").write_text(json.dumps(ids), encoding="utf-8")

    vocab = dict(SyllableTokenizer().vocab)
    for word in sorted({w for c in CAPTIONS for w in c.split()}):
        vocab.setdefault(word, len(vocab))
    tok = SyllableTokenizer(vocab=vocab)
    tok_path = tmp_path / "tok.json"
    tok.save(tok_path)

    cfg = {
        "name": "TOY", "seed": 1,
        "paths": {"data_root": str(data_root), "feat_root": [str(feat_root)],
                  "run_root": str(tmp_path / "runs")},
        "data": {"train": SPLIT, "val": SPLIT, "encoder": ENCODER},
        "tokenizer": str(tok_path),
        "model": MODEL_CFG,
        "decode": {"max_len": 12},
    }
    run_dir = tmp_path / "runs" / "TOY_s1"
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")

    torch.manual_seed(0)
    model = build_model(MODEL_CFG, feat_dim=D, vocab_size=len(tok))
    torch.save({"model": model.state_dict(), "config": cfg}, run_dir / "best.pt")
    return run_dir, ann_dir


@pytest.mark.parametrize("decode", ["greedy", "beam3", "beam5"])
def test_evaluate_runs_for_real(tmp_path, decode):
    run_dir, ann_dir = _build_run(tmp_path)
    res = evaluate(run_dir=run_dir, split=SPLIT, decode=decode, annotations_dir=ann_dir)

    assert "simulated" not in res, "có checkpoint mà vẫn rơi vào chế độ mô phỏng"
    assert set(res["captions"]) == {f"img{i:03d}" for i in range(N_IMG)}
    assert res["decode"] == decode
    for key in ("BLEU-1", "BLEU-4", "CIDEr", "ROUGE-L"):
        assert key in res["metrics"]
    # Model ngẫu nhiên: điểm phải thấp. Gần 100 nghĩa là đang chép câu tham chiếu.
    assert res["metrics"]["CIDEr"] < 50.0
    assert (run_dir / "results" / f"{SPLIT}_{decode}.json").exists()


def test_missing_checkpoint_is_flagged(tmp_path):
    """Không có best.pt thì vẫn chạy được (notebook mảng A) nhưng phải gắn cờ simulated."""
    run_dir, ann_dir = _build_run(tmp_path)
    (run_dir / "best.pt").unlink()
    res = evaluate(run_dir=run_dir, split=SPLIT, decode="greedy", annotations_dir=ann_dir)
    assert res["simulated"] is True
    assert res["metrics"]["CIDEr"] > 50.0  # chép tham chiếu nên điểm cao giả tạo


def test_broken_import_is_not_swallowed(tmp_path, monkeypatch):
    """Module hỏng phải làm evaluate nổ, không được âm thầm trả điểm ảo."""
    run_dir, ann_dir = _build_run(tmp_path)
    monkeypatch.setitem(sys.modules, "src.decoding.search", None)
    with pytest.raises(Exception):
        evaluate(run_dir=run_dir, split=SPLIT, decode="greedy", annotations_dir=ann_dir)
