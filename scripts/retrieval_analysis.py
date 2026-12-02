"""Phân tích kết quả tìm ảnh cho báo cáo RQ5 (HUONG_DAN_C ngày 13-14).

    python scripts/retrieval_analysis.py --split openviic_test \
        --data-root <data_root> --feat-root <feat_root> \
        [--checkpoint runs/R2_s1/best.pt] --out report/tables/retrieval_analysis.md

Sinh hai thứ:
  1. R@1 của câu→ảnh theo nhóm độ dài truy vấn (<= 10, 11-20, > 20 âm tiết).
  2. Bảng 20 truy vấn bị xếp sai top-1, kèm cờ gợi ý nguyên nhân.

Các cờ chỉ là gợi ý cơ học (câu có số đếm không, có từ màu không, …) để người viết
đọc và tự gán nhãn nguyên nhân — không phải kết luận tự động.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from scripts.rq3_vn_words import VN_WORDS, contains
from src.eval.retrieval_metrics import retrieval_metrics
from src.models.retrieval import (
    encode_texts,
    l2_normalize,
    load_clip,
    load_image_embeddings,
    load_r2,
    load_split,
)
from src.tokenizers.normalize import normalize

COUNT_WORDS = ["một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín", "mười",
               "nhiều", "vài", "đôi", "cặp"]
COLOR_WORDS = ["đỏ", "xanh", "vàng", "trắng", "đen", "tím", "hồng", "nâu", "cam", "xám"]
BUCKETS = [("<= 10 âm tiết", 0, 10), ("11-20 âm tiết", 11, 20), ("> 20 âm tiết", 21, 10**9)]


def flags(caption: str) -> dict:
    n_syllables = len(normalize(caption).split())
    return {
        "dài": n_syllables,
        "đếm": any(contains(caption, w) for w in COUNT_WORDS),
        "màu": any(contains(caption, w) for w in COLOR_WORDS),
        "từ VN": any(contains(caption, w) for w in VN_WORDS),
    }


def ranks_of(sim: np.ndarray, txt2img: np.ndarray) -> np.ndarray:
    """Thứ hạng (bắt đầu từ 1) của ảnh đúng cho từng câu."""
    order = np.argsort(-sim, axis=1)
    return np.array([int(np.where(order[i] == t)[0][0]) + 1 for i, t in enumerate(txt2img)])


def recall_by_length(captions, ranks) -> list:
    rows = []
    for label, lo, hi in BUCKETS:
        idx = [i for i, c in enumerate(captions) if lo <= len(normalize(c).split()) <= hi]
        if not idx:
            rows.append((label, 0, None))
            continue
        hit = float(np.mean([ranks[i] <= 1 for i in idx]) * 100.0)
        rows.append((label, len(idx), hit))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--feat-root", nargs="+", required=True)
    ap.add_argument("--checkpoint", default=None,
                    help="best.pt của R2; bỏ trống thì phân tích R1 zero-shot")
    ap.add_argument("--out", default="report/tables/retrieval_analysis.md")
    ap.add_argument("--top-errors", type=int, default=20)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ann = Path(args.data_root) / "annotations" / f"{args.split}.json"
    image_ids, captions, txt2img = load_split(ann)
    image_emb, _ = load_image_embeddings(args.feat_root, args.split.rsplit("_", 1)[0], image_ids)

    if args.checkpoint:
        model, tokenizer = load_r2(args.checkpoint, device)
        name = f"R2 ({Path(args.checkpoint).parent.name})"
    else:
        model, tokenizer = load_clip(device)
        name = "R1 (zero-shot)"

    text_emb = encode_texts(model, tokenizer, captions, device)
    sim = (text_emb @ l2_normalize(image_emb).T).numpy()
    txt2img = np.asarray(txt2img)
    metrics = retrieval_metrics(sim, txt2img)
    ranks = ranks_of(sim, txt2img)

    lines = [f"# Phân tích tìm ảnh — {name} trên `{args.split}`", "",
             f"{len(image_ids)} ảnh · {len(captions)} câu · "
             f"t2i R@1 {metrics['t2i_r1']:.2f} · mean {metrics['mean']:.2f}", "",
             "## R@1 câu→ảnh theo độ dài truy vấn", "",
             "| Nhóm | Số câu | R@1 |", "|---|---|---|"]
    for label, count, hit in recall_by_length(captions, ranks):
        lines.append(f"| {label} | {count} | {'–' if hit is None else f'{hit:.2f}'} |")

    worst = sorted((i for i in range(len(captions)) if ranks[i] > 1),
                   key=lambda i: -ranks[i])[: args.top_errors]
    lines += ["", f"## {len(worst)} truy vấn xếp sai top-1 (hạng tệ nhất trước)", "",
              "| Truy vấn | Hạng đúng | Ảnh đúng | Top-1 đoán | Dài | Đếm | Màu | Từ VN | Nguyên nhân |",
              "|---|---|---|---|---|---|---|---|---|"]
    mark = lambda b: "x" if b else ""
    for i in worst:
        f = flags(captions[i])
        top1 = image_ids[int(np.argmax(sim[i]))]
        lines.append(
            f"| {captions[i]} | {ranks[i]} | {image_ids[txt2img[i]]} | {top1} | "
            f"{f['dài']} | {mark(f['đếm'])} | {mark(f['màu'])} | {mark(f['từ VN'])} | |"
        )
    lines += ["", "> Cột *Nguyên nhân* để trống chủ ý: người viết xem ảnh rồi tự gán nhãn.", ""]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[V] {out}  ({len(worst)} lỗi top-1)")


if __name__ == "__main__":
    main()
