import csv
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from scripts.error_analysis import (
    ERROR_LABELS,
    render_summary_md,
    sample_rows,
    summarize_csv,
    write_html_preview,
    write_sheet_csv,
)


def _make_ann(path: Path, prefix: str, count: int):
    images = [{"id": f"{prefix}_{i:03d}", "file_name": f"{prefix}_{i:03d}.jpg"} for i in range(count)]
    annotations = []
    ann_id = 1
    for img in images:
        for ref_i in (1, 2):
            annotations.append(
                {"id": ann_id, "image_id": img["id"], "caption": f"câu {ref_i} cho {img['id']}"}
            )
            ann_id += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"images": images, "annotations": annotations}, ensure_ascii=False), encoding="utf-8")


def test_sample_rows_is_deterministic_balanced_and_merges_predictions(tmp_path):
    ov_ann = tmp_path / "openviic_test.json"
    xm_ann = tmp_path / "xm3600_test.json"
    _make_ann(ov_ann, "ov", 120)
    _make_ann(xm_ann, "xm", 70)

    pred_ov = tmp_path / "ov_beam3.json"
    pred_ov.write_text(
        json.dumps(
            {
                "split": "openviic_test",
                "captions": {f"ov_{i:03d}": f"dự đoán {i}" for i in range(120)},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    specs = [("openviic_test", ov_ann, 100), ("xm3600_test", xm_ann, 50)]
    rows_a = sample_rows(specs, seed=42)
    rows_b = sample_rows(specs, seed=42, pred_paths=[pred_ov])

    assert len(rows_a) == 150
    assert [(r["split"], r["image_id"], r["nguoi_gan"]) for r in rows_a] == [
        (r["split"], r["image_id"], r["nguoi_gan"]) for r in rows_b
    ]
    split_counts = Counter(r["split"] for r in rows_b)
    assert split_counts == {"openviic_test": 100, "xm3600_test": 50}
    assignee_counts = Counter(r["nguoi_gan"] for r in rows_b)
    assert assignee_counts == {
        "Trương Huy Hoàng": 50,
        "Dương Việt Hưng": 50,
        "Dương Quang Minh": 50,
    }
    assert all(r["caption_du_doan"].startswith("dự đoán ") for r in rows_b if r["split"] == "openviic_test")
    assert all(r["caption_du_doan"] == "" for r in rows_b if r["split"] == "xm3600_test")


def test_summarize_csv_computes_counts_and_percentages(tmp_path):
    csv_path = tmp_path / "labeled.csv"
    rows = [
        {"stt": 1, "split": "openviic_test", "image_id": "1", "file_name": "1.jpg", "nguoi_gan": "Trương Huy Hoàng", "caption_du_doan": "a", "tham_chieu_1": "r1", "tham_chieu_2": "r2", "nhan_loi": "đúng", "ghi_chu": ""},
        {"stt": 2, "split": "openviic_test", "image_id": "2", "file_name": "2.jpg", "nguoi_gan": "Dương Việt Hưng", "caption_du_doan": "b", "tham_chieu_1": "r1", "tham_chieu_2": "r2", "nhan_loi": "sai vật thể", "ghi_chu": ""},
        {"stt": 3, "split": "xm3600_test", "image_id": "3", "file_name": "3.jpg", "nguoi_gan": "Dương Quang Minh", "caption_du_doan": "c", "tham_chieu_1": "r1", "tham_chieu_2": "r2", "nhan_loi": "Đếm Sai", "ghi_chu": ""},
        {"stt": 4, "split": "xm3600_test", "image_id": "4", "file_name": "4.jpg", "nguoi_gan": "Trương Huy Hoàng", "caption_du_doan": "d", "tham_chieu_1": "r1", "tham_chieu_2": "r2", "nhan_loi": "", "ghi_chu": ""},
    ]
    write_sheet_csv(rows, csv_path)
    stats = summarize_csv(csv_path)
    assert stats["total"] == 4
    assert stats["labeled"] == 3
    assert stats["unlabeled"] == 1
    assert stats["by_label"]["đếm sai"] == 1

    md = render_summary_md(stats)
    for label in ERROR_LABELS:
        assert f"`{label}`" in md
    assert "33.33%" in md
    assert "openviic_test" in md and "xm3600_test" in md


def test_cli_prepare_html_and_summarize(tmp_path):
    data_root = tmp_path / "data"
    _make_ann(data_root / "annotations" / "openviic_test.json", "ov", 12)
    _make_ann(data_root / "annotations" / "xm3600_test.json", "xm", 6)

    imgs_root = tmp_path / "imgs"
    (imgs_root / "openviic").mkdir(parents=True)
    for i in range(12):
        (imgs_root / "openviic" / f"ov_{i:03d}.jpg").write_bytes(b"jpg")

    out_csv = tmp_path / "sheet.csv"
    out_html = tmp_path / "preview.html"
    subprocess.run(
        [
            sys.executable,
            "scripts/error_analysis.py",
            "--mode",
            "prepare",
            "--data-root",
            str(data_root),
            "--images-root",
            str(imgs_root),
            "--n-openviic",
            "6",
            "--n-xm3600",
            "3",
            "--out",
            str(out_csv),
            "--html",
            str(out_html),
        ],
        check=True,
    )
    with out_csv.open("r", encoding="utf-8-sig", newline="") as f:
        loaded = list(csv.DictReader(f))
    assert len(loaded) == 9
    assert out_html.is_file()
    assert "ov_" in out_html.read_text(encoding="utf-8")

    # Fill 3 labels and summarize via CLI
    for i, lbl in enumerate(("đúng", "sai màu", "lặp khuôn câu")):
        loaded[i]["nhan_loi"] = lbl
    write_sheet_csv(loaded, out_csv)
    out_md = tmp_path / "summary.md"
    subprocess.run(
        [
            sys.executable,
            "scripts/error_analysis.py",
            "--mode",
            "summarize",
            "--csv",
            str(out_csv),
            "--out",
            str(out_md),
        ],
        check=True,
    )
    summary = out_md.read_text(encoding="utf-8")
    assert "Đã gán nhãn: **3**" in summary
    assert "`sai màu` | 1 | 33.33%" in summary
