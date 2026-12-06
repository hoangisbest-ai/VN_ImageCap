import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts.run_r4 import evaluate_r4, infer_split, score_bm25, tokenize_vi
from src.eval.retrieval_metrics import retrieval_metrics


def _write_ann(path: Path, items):
    images = [{"id": img_id, "file_name": f"{img_id}.jpg"} for img_id, _ in items]
    annotations = []
    ann_id = 1
    for img_id, caps in items:
        for cap in caps:
            annotations.append({"id": ann_id, "image_id": img_id, "caption": cap})
            ann_id += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"images": images, "annotations": annotations}, ensure_ascii=False), encoding="utf-8")


def test_tokenize_vi_normalizes_case_punctuation_and_tone():
    assert tokenize_vi("Chú chó, HOÀ bình!") == ["chú", "chó", "hòa", "bình"]


def test_score_bm25_ranks_matching_document_highest():
    corpus = [
        "con mèo trắng đang ngủ trên ghế sofa",
        "người đàn ông đi xe đạp trên đường phố",
        "cầu thủ đá bóng trên sân cỏ xanh",
        "chiếc tàu thủy đậu ở bến cảng biển",
    ]
    queries = [
        "Một con mèo trắng ngủ trên ghế sofa",
        "Người đàn ông đang đạp xe đạp ngoài đường phố",
        "Sân cỏ xanh có cầu thủ đá bóng",
        "Bến cảng có chiếc tàu thủy",
    ]
    sim = score_bm25(corpus, queries)
    assert sim.shape == (4, 4)
    assert np.argmax(sim, axis=1).tolist() == [0, 1, 2, 3]
    metrics = retrieval_metrics(sim, [0, 1, 2, 3])
    assert metrics["t2i_r1"] == pytest.approx(100.0)
    assert metrics["i2t_r1"] == pytest.approx(100.0)
    assert metrics["mean"] == pytest.approx(100.0)


def test_score_bm25_handles_empty_corpus_safely():
    sim = score_bm25(["", ""], ["một câu truy vấn", ""])
    assert sim.shape == (2, 2)
    assert np.all(sim == 0.0)


def test_evaluate_r4_raises_on_disjoint_image_ids(tmp_path):
    ann_path = tmp_path / "annotations" / "openviic_val.json"
    _write_ann(ann_path, [("img1", ["con chó"]), ("img2", ["con mèo"])])
    pred_path = tmp_path / "openviic_val_beam3.json"
    pred_path.write_text(json.dumps({"captions": {"other": "con chó"}}), encoding="utf-8")

    with pytest.raises(ValueError, match="Không khớp image_id"):
        evaluate_r4(pred_path, ann_path)


def test_infer_split_from_payload_or_filename():
    assert infer_split(Path("x_beam3.json"), {"split": "xm3600_test"}) == "xm3600_test"
    assert infer_split(Path("openviic_val_beam3.json"), {}) == "openviic_val"


def test_cli_end_to_end_creates_make_tables_compatible_json(tmp_path):
    data_root = tmp_path / "data"
    ann_path = data_root / "annotations" / "openviic_val.json"
    _write_ann(
        ann_path,
        [
            ("001", ["con mèo tam thể nằm trên thảm", "một chú mèo đang ngủ trên thảm"]),
            ("002", ["xe buýt màu đỏ chạy qua cầu", "chiếc xe buýt đỏ đang qua cầu"]),
            ("003", ["bát phở bò nóng hổi trên bàn gỗ", "tô phở bò đặt trên bàn"]),
            ("004", ["cô gái đội nón lá bên hồ sen", "người phụ nữ đội nón lá cạnh hồ"]),
        ],
    )
    pred_path = tmp_path / "openviic_val_beam3.json"
    pred_path.write_text(
        json.dumps(
            {
                "run": "E5_s1",
                "split": "openviic_val",
                "decode": "beam3",
                "captions": {
                    "001": "con mèo nằm trên thảm",
                    "002": "xe buýt màu đỏ trên cầu",
                    "003": "bát phở bò trên bàn gỗ",
                    "004": "cô gái đội nón lá bên hồ",
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    out_path = tmp_path / "runs" / "R4" / "results" / "openviic_val.json"

    proc = subprocess.run(
        [
            sys.executable,
            "scripts/run_r4.py",
            "--pred-json",
            str(pred_path),
            "--data-root",
            str(data_root),
            "--out",
            str(out_path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    assert "[R4 | openviic_val]" in proc.stdout
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["run"] == "R4"
    assert saved["split"] == "openviic_val"
    assert saved["num_images"] == 4
    assert saved["matched_captions"] == 4
    assert set(saved["metrics"]) == {"t2i_r1", "t2i_r5", "t2i_r10", "i2t_r1", "i2t_r5", "i2t_r10", "mean"}
    assert saved["metrics"]["t2i_r1"] == pytest.approx(100.0)
