import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from rq3_vn_words import contains, count_preds, count_refs, main


def test_contains_whole_syllable():
    assert contains("Một người mặc ÁO DÀI.", "áo dài")
    assert contains("đi chợ", "chợ")
    assert not contains("bỗng chợt mưa", "chợ")
    assert not contains("áo sơ mi dài", "áo dài")


def test_counts_per_image():
    preds = {"1": "chợ chợ đông người", "2": "người đi xe máy", "3": "con mèo"}
    assert count_preds(preds, ["chợ", "xe máy", "phở"]) == {"chợ": 1, "xe máy": 1, "phở": 0}
    refs = {"1": ["chợ đông", "chợ nổi"], "2": ["con chó"]}
    assert count_refs(refs, ["chợ"]) == {"chợ": 1}


def test_main_table(tmp_path, monkeypatch):
    res = []
    for run, caps in [("E3_s1", {"a": "cô gái mặc áo dài", "b": "chợ"}), ("E7_s1", {"a": "một người phụ nữ", "b": "chợ"})]:
        p = tmp_path / f"{run}.json"
        p.write_text(json.dumps({"run": run, "split": "openviic_test", "decode": "beam3", "captions": caps}), encoding="utf-8")
        res.append(str(p))
    refs = tmp_path / "refs.json"
    refs.write_text(json.dumps({"annotations": [{"image_id": "a", "caption": "áo dài trắng"}, {"image_id": "b", "caption": "phiên chợ"}]}), encoding="utf-8")
    out = tmp_path / "t.md"
    monkeypatch.setattr(sys, "argv", ["x", "--results", *res, "--refs", str(refs), "--out", str(out)])
    main()
    text = out.read_text(encoding="utf-8")
    assert "| áo dài | 1 | 0 | 1 |" in text
    assert "| chợ | 1 | 1 | 1 |" in text
