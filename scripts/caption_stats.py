import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Set

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.tokenizers.normalize import normalize, normalize_tone

def analyze_split(ann_file: Path, valid_ids: Set[str] = None) -> Dict[str, Any]:
    with open(ann_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    raw_annotations = data.get("annotations", [])
    if valid_ids is not None:
        annotations = [ann for ann in raw_annotations if str(ann.get("image_id", "")) in valid_ids]
    else:
        annotations = raw_annotations

    if not annotations:
        return None

    image_ids = set()
    lengths = []
    token_counter = Counter()
    norm_captions = []
    tone_diff_count = 0

    for ann in annotations:
        cap = ann.get("caption", "")
        img_id = str(ann.get("image_id", ""))
        image_ids.add(img_id)

        norm_cap = normalize(cap, unify_tone=False)
        norm_captions.append(norm_cap)

        words = norm_cap.split()
        lengths.append(len(words))
        for w in words:
            token_counter[w] += 1
            if normalize_tone(w) != w:
                tone_diff_count += 1

    total_tokens = sum(token_counter.values())
    unique_captions = len(set(norm_captions))

    return {
        "num_images": len(image_ids),
        "num_captions": len(annotations),
        "len_mean": float(np.mean(lengths)),
        "len_median": float(np.median(lengths)),
        "len_p95": float(np.percentile(lengths, 95)),
        "len_max": int(np.max(lengths)),
        "total_tokens": total_tokens,
        "vocab_total": len(token_counter),
        "vocab_ge5": sum(1 for cnt in token_counter.values() if cnt >= 5),
        "dup_rate": ((len(annotations) - unique_captions) / len(annotations)) * 100.0,
        "tone_diff_count": tone_diff_count,
        "tone_diff_ratio": (tone_diff_count / total_tokens * 100.0) if total_tokens > 0 else 0.0,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations-dir", type=str, default="data/annotations")
    parser.add_argument("--splits-dir", type=str, default="data/splits")
    parser.add_argument("--output-report", type=str, default="docs/data_stats.md")
    args = parser.parse_args()

    ann_dir = Path(args.annotations_dir)
    splits_dir = Path(args.splits_dir)

    target_splits = [
        "ktvic_test", "uitviic_test", "xm3600_test",
        "cocovi_train", "cocovi_val",
        "openviic_train", "openviic_val", "openviic_test"
    ]

    all_stats = {}
    total_corpus_tokens = 0
    total_corpus_tone_diff = 0
    openviic_p95 = None

    print(f"{'Split':<18} | {'Images':<8} | {'Captions':<9} | {'Mean':<5} | {'p95':<5} | {'Max':<5} | {'Vocab(>=5)':<10} | {'Dup%':<6} | {'Tone%':<6}")
    print("-" * 90)

    for sp_name in target_splits:
        ann_file = ann_dir / f"{sp_name}.json"
        split_file = splits_dir / f"{sp_name}.txt"
        if not ann_file.exists():
            continue

        valid_ids = None
        if split_file.exists():
            with open(split_file, "r", encoding="utf-8") as f:
                valid_ids = {line.strip() for line in f if line.strip()}

        stat = analyze_split(ann_file, valid_ids)
        if not stat:
            continue

        all_stats[sp_name] = stat
        total_corpus_tokens += stat["total_tokens"]
        total_corpus_tone_diff += stat["tone_diff_count"]

        if sp_name == "openviic_train":
            openviic_p95 = stat["len_p95"]

        print(f"{sp_name:<18} | {stat['num_images']:<8,d} | {stat['num_captions']:<9,d} | {stat['len_mean']:<5.1f} | {stat['len_p95']:<5.1f} | {stat['len_max']:<5d} | {stat['vocab_ge5']:<10,d} | {stat['dup_rate']:<5.1f}% | {stat['tone_diff_ratio']:<5.2f}%")

    print("-" * 90)
    corpus_tone_ratio = (total_corpus_tone_diff / total_corpus_tokens * 100.0) if total_corpus_tokens > 0 else 0.0
    print(f"Tổng tỷ lệ lệch dấu thanh: {corpus_tone_ratio:.3f}% ({total_corpus_tone_diff:,}/{total_corpus_tokens:,} tokens)")
    if corpus_tone_ratio > 0.5:
        print("[!] Tỷ lệ > 0.5%: Bắt buộc quy chuẩn dấu thanh trong normalize.")

    if openviic_p95:
        print(f"OpenViIC train p95: {openviic_p95:.1f} âm tiết")
        if openviic_p95 > 30:
            print("[!] Đề xuất nâng max_len lên 36 hoặc 40.")

    report_file = Path(args.output_report)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    tone_note = " (> 0.5% -> bắt buộc bật unify_tone=True)" if corpus_tone_ratio > 0.5 else " (đã bật unify_tone=True để chuẩn hóa đồng nhất)"
    with open(report_file, "w", encoding="utf-8") as f:
        f.write("# Báo cáo Thống kê Dữ liệu Chú thích\n\n")
        f.write("| Tập dữ liệu | Số ảnh | Số câu | Độ dài TB | p95 | Max | Từ vựng (>=5) | Tỉ lệ trùng | Lệch dấu thanh |\n")
        f.write("|---|---|---|---|---|---|---|---|---|\n")
        for sp_name, st in all_stats.items():
            f.write(f"| `{sp_name}` | {st['num_images']:,} | {st['num_captions']:,} | {st['len_mean']:.2f} | {st['len_p95']:.1f} | {st['len_max']} | {st['vocab_ge5']:,} | {st['dup_rate']:.2f}% | {st['tone_diff_ratio']:.3f}% |\n")
        f.write(f"\n- **Tổng tỷ lệ dấu thanh kiểu cũ:** {corpus_tone_ratio:.3f}%{tone_note}.\n")
        if openviic_p95:
            f.write(f"- **p95 OpenViIC:** {openviic_p95:.1f} âm tiết.\n")

if __name__ == "__main__":
    main()
