import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data.caption_dataset import CaptionDataset
from src.tokenizers import load_tokenizer

LONG = " ".join(["người"] * 50)


def _make_data(tmp_path):
    ann = {
        "images": [{"id": "a", "file_name": "a.jpg"}, {"id": "b", "file_name": "b.jpg"}],
        "annotations": [
            {"id": 1, "image_id": "a", "caption": "Một con mèo nằm trên bàn."},
            {"id": 2, "image_id": "a", "caption": LONG},
            {"id": 3, "image_id": "b", "caption": "Hai người đi xe máy."},
        ],
    }
    (tmp_path / "data" / "annotations").mkdir(parents=True)
    (tmp_path / "data" / "annotations" / "toy_test.json").write_text(json.dumps(ann, ensure_ascii=False), encoding="utf-8")
    feat_dir = tmp_path / "feat" / "fake"
    feat_dir.mkdir(parents=True)
    ids = ["b", "x", "a"]  # thứ tự hàng khác thứ tự ảnh
    feats = np.stack([np.full((4, 6), i, dtype=np.float16) for i in range(len(ids))])
    np.save(feat_dir / "toy.npy", feats)
    (feat_dir / "toy.ids.json").write_text(json.dumps(ids), encoding="utf-8")
    return {"data_root": str(tmp_path / "data"), "feat_root": [str(tmp_path / "missing"), str(tmp_path / "feat")]}


def _tok():
    return load_tokenizer(ROOT / "artifacts" / "tok_syllable.json")


def test_train_mode_tokens(tmp_path):
    paths = _make_data(tmp_path)
    tok = _tok()
    ds = CaptionDataset("toy_test", "fake", tok, paths, "train", max_len=12)
    assert len(ds) == 3 and ds.feat_dim == 6
    for i in range(len(ds)):
        feats, tokens = ds[i]
        assert feats.dtype.is_floating_point and feats.shape == (4, 6)
        assert tokens[0] == tok.bos_id and tokens[-1] == tok.eos_id
        assert len(tokens) <= 12
    assert ds[0][0][0, 0] == 2  # ảnh "a" ở hàng 2
    batch = ds.collate([ds[0], ds[1], ds[2]])
    assert batch["feats"].shape == (3, 4, 6) and batch["feats"].dtype.is_floating_point
    assert batch["tokens"].shape[1] == 12
    assert (batch["tokens"][2, len(ds[2][1]):] == tok.pad_id).all()


def test_eval_mode_references(tmp_path):
    paths = _make_data(tmp_path)
    ds = CaptionDataset("toy_test", "fake", _tok(), paths, "eval")
    assert len(ds) == 2
    batch = ds.collate([ds[0], ds[1]])
    assert batch["image_ids"] == ["a", "b"]
    refs = ds.references()
    assert refs["a"] == ["Một con mèo nằm trên bàn.", LONG]
    assert refs["b"] == ["Hai người đi xe máy."]


def test_missing_features_raise(tmp_path):
    paths = _make_data(tmp_path)
    ids_file = tmp_path / "feat" / "fake" / "toy.ids.json"
    ids_file.write_text(json.dumps(["b", "x", "zz"]), encoding="utf-8")
    with pytest.raises(KeyError):
        CaptionDataset("toy_test", "fake", _tok(), paths, "eval")
