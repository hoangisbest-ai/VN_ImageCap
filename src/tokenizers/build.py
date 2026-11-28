import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.tokenizers.normalize import normalize
from src.tokenizers.syllable import SyllableTokenizer
from src.tokenizers.word import WordTokenizer
from src.tokenizers.bpe import BPETokenizer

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

    vocab = {
        SyllableTokenizer.PAD: SyllableTokenizer.pad_id,
        SyllableTokenizer.BOS: SyllableTokenizer.bos_id,
        SyllableTokenizer.EOS: SyllableTokenizer.eos_id,
        SyllableTokenizer.UNK: SyllableTokenizer.unk_id,
    }

    sorted_words = [w for w, freq in counter.most_common() if freq >= min_freq]
    for w in sorted_words:
        if w not in vocab:
            vocab[w] = len(vocab)

    print(f"Tổng số câu xử lý: {total_sentences:,}")
    print(f"Tổng từ vựng thô: {len(counter):,} -> Giữ lại (freq >= {min_freq}): {len(vocab):,}")

    return SyllableTokenizer(vocab=vocab, kind="syllable", min_freq=min_freq)

def build_word_vocab(ann_paths: List[Path], min_freq: int = 5, cache_seg_file: Path = None) -> WordTokenizer:
    counter = Counter()
    total_sentences = 0
    seg_cache = {}

    for path in ann_paths:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for ann in data.get("annotations", []):
            ann_id = str(ann.get("id"))
            cap = ann.get("caption", "")
            words = WordTokenizer.tokenize_text(cap)
            counter.update(words)
            total_sentences += 1
            if cache_seg_file is not None:
                seg_cache[ann_id] = " ".join(words)

    if cache_seg_file and seg_cache:
        cache_seg_file.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_seg_file, "w", encoding="utf-8") as f:
            json.dump(seg_cache, f, ensure_ascii=False)
        print(f"[V] Đã lưu cache tách từ tại: {cache_seg_file}")

    vocab = {
        WordTokenizer.PAD: WordTokenizer.pad_id,
        WordTokenizer.BOS: WordTokenizer.bos_id,
        WordTokenizer.EOS: WordTokenizer.eos_id,
        WordTokenizer.UNK: WordTokenizer.unk_id,
    }

    sorted_words = [w for w, freq in counter.most_common() if freq >= min_freq]
    for w in sorted_words:
        if w not in vocab:
            vocab[w] = len(vocab)

    print(f"Tổng số câu xử lý: {total_sentences:,}")
    print(f"Tổng từ vựng thô: {len(counter):,} -> Giữ lại (freq >= {min_freq}): {len(vocab):,}")

    return WordTokenizer(vocab=vocab, kind="word", min_freq=min_freq)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", type=str, default="syllable", choices=["syllable", "word", "bpe"])
    parser.add_argument("--train", nargs="+", default=None, help="Tên split train hoặc đường dẫn json (nhiều split cách nhau bởi khoảng trắng)")
    parser.add_argument("--min-freq", type=int, default=5)
    parser.add_argument("--vocab-size", type=int, default=3000)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--cache-seg", type=str, default=None)
    args = parser.parse_args()

    default_out = f"artifacts/tok_{args.kind}.json" if not args.out else args.out

    ann_paths = []
    if args.train:
        for item in args.train:
            for token in item.split(","):
                token = token.strip()
                if not token:
                    continue
                p_direct = Path(token)
                p_ann = Path(f"data/annotations/{token}.json")
                if p_direct.exists():
                    ann_paths.append(p_direct)
                elif p_ann.exists():
                    ann_paths.append(p_ann)
                else:
                    print(f"[!] Cảnh báo: không tìm thấy split '{token}'")
    else:
        for s in ["openviic_train", "cocovi_train", "uitviic_train"]:
            p = Path(f"data/annotations/{s}.json")
            if p.exists():
                ann_paths.append(p)
                break
        if not ann_paths:
            ann_paths = list(Path("data/annotations").glob("*train*.json"))

    if not ann_paths:
        print("[!] Không tìm thấy file dữ liệu train")
        return

    print(f"[*] Đang build tokenizer [{args.kind}] từ: {[str(p) for p in ann_paths]}")

    if args.kind == "word":
        cache_file = Path(args.cache_seg) if args.cache_seg else (Path("artifacts/openviic_wordseg.json") if any("openviic" in p.name for p in ann_paths) else None)
        tok = build_word_vocab(ann_paths, min_freq=args.min_freq, cache_seg_file=cache_file)
        tok.save(default_out)
    elif args.kind == "bpe":
        all_captions = []
        for path in ann_paths:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for ann in data.get("annotations", []):
                cap = ann.get("caption", "")
                if cap:
                    all_captions.append(cap)
        prefix = Path(default_out).with_suffix("")
        tok = BPETokenizer.train(all_captions, model_prefix=prefix, vocab_size=args.vocab_size)
    else:
        tok = build_syllable_vocab(ann_paths, min_freq=args.min_freq)
        tok.save(default_out)

    print(f"[V] Đã lưu tokenizer tại: {default_out}")

if __name__ == "__main__":
    main()
