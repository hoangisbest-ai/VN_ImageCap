import argparse
import json
from collections import Counter
from pathlib import Path
from typing import List

from src.tokenizers.normalize import normalize
from src.tokenizers.syllable import SyllableTokenizer

def build_syllable_vocab(ann_paths: List[Path], min_freq: int = 5) -> SyllableTokenizer:
    counter = Counter()
    total_sentences = 0

    for path in ann_paths:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for ann in data.get("annotations", []):
            cap = ann.get("caption", "")
            words = normalize(cap).split()
            counter.update(words)
            total_sentences += 1

    # Khởi tạo 4 token đặc biệt cố định G3
    vocab = {
        SyllableTokenizer.PAD: SyllableTokenizer.pad_id,
        SyllableTokenizer.BOS: SyllableTokenizer.bos_id,
        SyllableTokenizer.EOS: SyllableTokenizer.eos_id,
        SyllableTokenizer.UNK: SyllableTokenizer.unk_id,
    }

    # Lọc min_freq và sắp xếp theo tần suất giảm dần
    sorted_words = [w for w, freq in counter.most_common() if freq >= min_freq]
    for w in sorted_words:
        if w not in vocab:
            vocab[w] = len(vocab)

    print(f"Tổng số câu xử lý: {total_sentences:,}")
    print(f"Tổng từ vựng thô: {len(counter):,} -> Giữ lại (freq >= {min_freq}): {len(vocab):,}")

    return SyllableTokenizer(vocab=vocab, kind="syllable", min_freq=min_freq)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", type=str, default="syllable")
    parser.add_argument("--train", type=str, default="openviic_train", help="Tên split train hoặc đường dẫn json")
    parser.add_argument("--min-freq", type=int, default=5)
    parser.add_argument("--out", type=str, default="artifacts/tok_syllable.json")
    args = parser.parse_args()

    # Dò tìm file annotation
    train_input = Path(args.train)
    if train_input.exists():
        ann_paths = [train_input]
    else:
        candidates = [
            Path(f"data/annotations/{args.train}.json"),
            Path(f"data/annotations/cocovi_train.json"),
            Path(f"data/annotations/uitviic_train.json"),
        ]
        ann_paths = [p for p in candidates if p.exists()]

    if not ann_paths:
        print(f"[!] Không tìm thấy file dữ liệu train: {args.train}")
        return

    print(f"[*] Đang build tokenizer [{args.kind}] từ: {[str(p) for p in ann_paths]}")
    tok = build_syllable_vocab(ann_paths, min_freq=args.min_freq)
    tok.save(args.out)
    print(f"[V] Đã lưu tokenizer tại: {args.out}")

if __name__ == "__main__":
    main()

