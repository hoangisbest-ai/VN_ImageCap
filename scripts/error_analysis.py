"""Chuẩn bị Google Sheet gán nhãn lỗi (150 ảnh) và tổng hợp tỷ lệ 6 loại lỗi.

Cách dùng:
    # 1. Tạo mẫu CSV 150 ảnh (100 openviic_test + 50 xm3600_test), chia đều 50/50/50 cho 3 thành viên:
    python scripts/error_analysis.py --mode prepare --out report/tables/error_sheet_150.csv

    # 2. Sau khi có file *_beam3.json của E5_s1, ghép thêm caption dự đoán (với cùng seed=42):
    python scripts/error_analysis.py --mode prepare --pred-json runs/E5_s1/results/openviic_test_beam3.json runs/E5_s1/results/xm3600_test_beam3.json --out report/tables/error_sheet_150.csv --html cache/error_sheet_preview.html

    # 3. Sau khi nhóm gán nhãn trên Google Sheet và xuất CSV, tổng hợp tỷ lệ lỗi:
    python scripts/error_analysis.py --mode summarize --csv report/tables/error_sheet_150.csv --out docs/error_analysis.md
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ERROR_LABELS = (
    "đúng",
    "sai vật thể",
    "đếm sai",
    "sai màu",
    "lặp khuôn câu",
    "khác",
)

CSV_COLUMNS = (
    "stt",
    "split",
    "image_id",
    "file_name",
    "nguoi_gan",
    "caption_du_doan",
    "tham_chieu_1",
    "tham_chieu_2",
    "nhan_loi",
    "ghi_chu",
)

ASSIGNEES = ("Trương Huy Hoàng", "Dương Việt Hưng", "Dương Quang Minh")


def load_split_records(ann_path: Path) -> List[dict]:
    data = json.loads(ann_path.read_text(encoding="utf-8"))
    refs_by_img: Dict[str, List[str]] = defaultdict(list)
    for ann in data.get("annotations", []):
        img_id = str(ann["image_id"])
        cap = str(ann.get("caption", "")).strip()
        if cap:
            refs_by_img[img_id].append(cap)

    records = []
    for img in data.get("images", []):
        img_id = str(img["id"])
        refs = refs_by_img.get(img_id, [])
        records.append(
            {
                "image_id": img_id,
                "file_name": str(img.get("file_name", f"{img_id}.jpg")),
                "tham_chieu_1": refs[0] if len(refs) >= 1 else "",
                "tham_chieu_2": refs[1] if len(refs) >= 2 else "",
            }
        )
    records.sort(key=lambda r: r["image_id"])
    return records


def load_predictions_map(pred_paths: Sequence[Path]) -> Tuple[Dict[str, Dict[str, str]], Dict[str, str]]:
    by_split: Dict[str, Dict[str, str]] = defaultdict(dict)
    fallback: Dict[str, str] = {}
    for path in pred_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw_caps = payload.get("captions", payload) if isinstance(payload, dict) else {}
        if not isinstance(raw_caps, dict):
            raise ValueError(f"File dự đoán không hợp lệ: {path}")
        caps = {str(k): str(v) for k, v in raw_caps.items()}
        split_name = str(payload.get("split", "")).strip() if isinstance(payload, dict) else ""
        if split_name:
            by_split[split_name].update(caps)
        fallback.update(caps)
    return by_split, fallback


def sample_rows(
    split_specs: Sequence[Tuple[str, Path, int]],
    seed: int = 42,
    pred_paths: Sequence[Path] = (),
    assignees: Sequence[str] = ASSIGNEES,
) -> List[dict]:
    rng = random.Random(seed)
    preds_by_split, fallback_preds = load_predictions_map(pred_paths)

    rows: List[dict] = []
    for split_name, ann_path, target_n in split_specs:
        records = load_split_records(ann_path)
        if target_n > len(records):
            raise ValueError(
                f"Split {split_name} chỉ có {len(records)} ảnh, không đủ lấy {target_n} ảnh"
            )
        chosen = rng.sample(records, target_n)
        split_preds = preds_by_split.get(split_name, fallback_preds)
        for rec in chosen:
            img_id = rec["image_id"]
            rows.append(
                {
                    "split": split_name,
                    "image_id": img_id,
                    "file_name": rec["file_name"],
                    "caption_du_doan": split_preds.get(img_id, ""),
                    "tham_chieu_1": rec["tham_chieu_1"],
                    "tham_chieu_2": rec["tham_chieu_2"],
                    "nhan_loi": "",
                    "ghi_chu": "",
                }
            )

    for idx, row in enumerate(rows):
        row["stt"] = idx + 1
        row["nguoi_gan"] = assignees[idx % len(assignees)]
    return rows


def write_sheet_csv(rows: Sequence[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in CSV_COLUMNS})


def resolve_image_path(images_root: Path, split_name: str, file_name: str) -> Optional[Path]:
    dataset_dir = split_name.split("_")[0]
    for candidate in (
        images_root / dataset_dir / file_name,
        images_root / split_name / file_name,
        images_root / file_name,
    ):
        if candidate.is_file():
            return candidate
    return None


def write_html_preview(rows: Sequence[dict], images_root: Path, html_path: Path) -> int:
    html_path.parent.mkdir(parents=True, exist_ok=True)
    cards = []
    found = 0
    for row in rows:
        img_path = resolve_image_path(images_root, row["split"], row["file_name"])
        if img_path is not None:
            found += 1
            rel = os.path.relpath(img_path, html_path.parent).replace("\\", "/")
            img_tag = f'<img src="{html.escape(rel)}" alt="{html.escape(row["image_id"])}" loading="lazy">'
        else:
            img_tag = f'<div class="missing">Không thấy ảnh: {html.escape(row["file_name"])}</div>'
        pred = html.escape(row["caption_du_doan"] or "(chưa ghép caption mô hình)")
        ref1 = html.escape(row["tham_chieu_1"])
        ref2 = html.escape(row["tham_chieu_2"])
        cards.append(
            f"""<article class="card">
  <div class="meta"><b>#{row['stt']}</b> | {html.escape(row['split'])} | <code>{html.escape(row['image_id'])}</code> | Người gán: <b>{html.escape(row['nguoi_gan'])}</b></div>
  {img_tag}
  <p><b>Dự đoán:</b> {pred}</p>
  <p><b>Tham chiếu 1:</b> {ref1}</p>
  <p><b>Tham chiếu 2:</b> {ref2}</p>
</article>"""
        )

    doc = f"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<title>Xem nhanh 150 ảnh gán nhãn lỗi</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 20px; background: #f6f7f9; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 16px; }}
.card {{ background: #fff; border: 1px solid #ddd; border-radius: 8px; padding: 12px; }}
.card img {{ width: 100%; height: 220px; object-fit: contain; background: #111; border-radius: 4px; }}
.missing {{ height: 120px; display: flex; align-items: center; justify-content: center; background: #eee; color: #666; }}
.meta {{ font-size: 13px; color: #333; margin-bottom: 8px; }}
p {{ font-size: 13px; margin: 6px 0; line-height: 1.4; }}
</style>
</head>
<body>
<h2>Mẫu gán nhãn lỗi ({len(rows)} ảnh — khớp {found} tệp ảnh cục bộ)</h2>
<p>Nhãn hợp lệ: {', '.join(ERROR_LABELS)}</p>
<div class="grid">
{chr(10).join(cards)}
</div>
</body>
</html>
"""
    html_path.write_text(doc, encoding="utf-8")
    return found


def summarize_csv(csv_path: Path) -> dict:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    total = len(rows)
    by_label: Counter[str] = Counter()
    by_split: Dict[str, Counter[str]] = defaultdict(Counter)
    by_assignee: Counter[str] = Counter()
    invalid_labels: Counter[str] = Counter()
    unlabeled = 0

    for row in rows:
        split_name = (row.get("split") or "unknown").strip()
        assignee = (row.get("nguoi_gan") or "?").strip()
        raw_label = (row.get("nhan_loi") or "").strip().lower()
        if not raw_label:
            unlabeled += 1
            continue
        by_assignee[assignee] += 1
        if raw_label not in ERROR_LABELS:
            invalid_labels[raw_label] += 1
        by_label[raw_label] += 1
        by_split[split_name][raw_label] += 1

    labeled = total - unlabeled
    return {
        "total": total,
        "labeled": labeled,
        "unlabeled": unlabeled,
        "by_label": by_label,
        "by_split": dict(by_split),
        "by_assignee": dict(by_assignee),
        "invalid_labels": dict(invalid_labels),
    }


def render_summary_md(stats: dict) -> str:
    labeled = stats["labeled"]
    lines = [
        "# Tổng hợp phân tích lỗi sinh chú thích",
        "",
        f"- Tổng số ảnh mẫu: **{stats['total']}**",
        f"- Đã gán nhãn: **{labeled}** | Chưa gán: **{stats['unlabeled']}**",
        "",
        "## Tỷ lệ chung (6 loại nhãn)",
        "",
        "| Nhãn lỗi | Số lượng | Tỷ lệ (%) |",
        "|---|---:|---:|",
    ]
    labels_to_show = list(ERROR_LABELS) + [
        lbl for lbl in sorted(stats["by_label"]) if lbl not in ERROR_LABELS
    ]
    for label in labels_to_show:
        cnt = stats["by_label"].get(label, 0)
        pct = (100.0 * cnt / labeled) if labeled > 0 else 0.0
        lines.append(f"| `{label}` | {cnt} | {pct:.2f}% |")

    if stats["by_split"]:
        splits = sorted(stats["by_split"])
        lines += ["", "## Phân bố theo tập kiểm thử", ""]
        header = "| Nhãn lỗi | " + " | ".join(f"`{s}`" for s in splits) + " |"
        sep = "|---|" + "|".join("---:" for _ in splits) + "|"
        lines += [header, sep]
        split_totals = {s: sum(stats["by_split"][s].values()) for s in splits}
        for label in labels_to_show:
            cells = []
            for s in splits:
                cnt = stats["by_split"][s].get(label, 0)
                st = split_totals[s]
                pct = (100.0 * cnt / st) if st > 0 else 0.0
                cells.append(f"{cnt} ({pct:.1f}%)")
            lines.append(f"| `{label}` | " + " | ".join(cells) + " |")

    if stats["invalid_labels"]:
        lines += ["", "## Cảnh báo nhãn ngoài quy chuẩn", ""]
        for lbl, cnt in sorted(stats["invalid_labels"].items()):
            lines.append(f"- `{lbl}`: {cnt} dòng")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="Tạo Google Sheet 150 ảnh và tổng hợp phân tích lỗi.")
    ap.add_argument("--mode", choices=("prepare", "summarize"), required=True)
    ap.add_argument("--data-root", default="data", help="Thư mục chứa annotations/*.json")
    ap.add_argument("--images-root", default="vicap-data/images", help="Thư mục ảnh cục bộ để tạo HTML xem trước")
    ap.add_argument("--n-openviic", type=int, default=100)
    ap.add_argument("--n-xm3600", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pred-json", nargs="*", default=[], help="Các file *_beam3.json chứa 'captions'")
    ap.add_argument("--out", default=None, help="Đường dẫn đầu ra (.csv cho prepare, .md cho summarize)")
    ap.add_argument("--csv", default="report/tables/error_sheet_150.csv", help="File CSV đầu vào cho summarize")
    ap.add_argument("--html", default=None, help="Tùy chọn xuất thêm trang HTML xem ảnh cục bộ")
    args = ap.parse_args()

    if args.mode == "prepare":
        ann_dir = Path(args.data_root) / "annotations"
        specs = [
            ("openviic_test", ann_dir / "openviic_test.json", args.n_openviic),
            ("xm3600_test", ann_dir / "xm3600_test.json", args.n_xm3600),
        ]
        rows = sample_rows(specs, seed=args.seed, pred_paths=[Path(p) for p in args.pred_json])
        out_csv = Path(args.out or "report/tables/error_sheet_150.csv")
        write_sheet_csv(rows, out_csv)
        filled = sum(1 for r in rows if r["caption_du_doan"])
        print(f"[V] {out_csv} ({len(rows)} ảnh, đã ghép caption mô hình: {filled}/{len(rows)})")
        if args.html:
            matched_imgs = write_html_preview(rows, Path(args.images_root), Path(args.html))
            print(f"[V] {args.html} (khớp {matched_imgs}/{len(rows)} ảnh cục bộ)")
    else:
        csv_path = Path(args.csv)
        stats = summarize_csv(csv_path)
        md = render_summary_md(stats)
        out_md = Path(args.out or "docs/error_analysis.md")
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")
        print(f"[V] {out_md} (đã gán {stats['labeled']}/{stats['total']})")


if __name__ == "__main__":
    main()
