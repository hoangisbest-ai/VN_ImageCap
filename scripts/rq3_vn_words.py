"""RQ3: đếm từ đặc thù Việt Nam trong caption sinh ra của từng mô hình (HUONG_DAN_B ngày 13-14).

python scripts/rq3_vn_words.py --results runs/E3_s1/results/openviic_test_beam3.json \
    runs/E6_s1/results/openviic_test_beam3.json runs/E7_s1/results/openviic_test_beam3.json \
    --refs data/annotations/openviic_test.json --out report/tables/rq3_vn_words.md
Mỗi ô: số ảnh có caption chứa từ đó (một ảnh đếm một lần). Cột "tham chiếu" đếm ảnh có ít nhất một câu
tham chiếu chứa từ đó, để so mô hình nói thiếu hay thừa.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.tokenizers.normalize import normalize

VN_WORDS = [
    "áo dài", "nón lá", "xe máy", "xích lô", "phở", "bánh mì", "bún", "cà phê", "chợ", "chùa",
    "đền", "ruộng", "lúa", "trâu", "thuyền", "đèn lồng", "vỉa hè", "quán", "hồ gươm", "tết",
]


def contains(caption: str, term: str) -> bool:
    """Khớp nguyên âm tiết sau chuẩn hóa: 'chợ' không khớp 'chợt'."""
    return f" {normalize(term)} " in f" {normalize(caption)} "


def count_preds(preds: dict, words) -> dict:
    return {w: sum(contains(c, w) for c in preds.values()) for w in words}


def count_refs(refs: dict, words) -> dict:
    return {w: sum(any(contains(c, w) for c in caps) for caps in refs.values()) for w in words}


def load_refs(path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    refs = {}
    for a in data["annotations"]:
        refs.setdefault(str(a["image_id"]), []).append(a["caption"])
    return refs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True, help="file <run>/results/<split>_<decode>.json (G8)")
    ap.add_argument("--refs", default=None, help="annotations json của cùng split")
    ap.add_argument("--words", default=None, help="file txt, mỗi dòng một từ; mặc định VN_WORDS")
    ap.add_argument("--out", default="report/tables/rq3_vn_words.md")
    args = ap.parse_args()

    words = VN_WORDS
    if args.words:
        words = [w.strip() for w in Path(args.words).read_text(encoding="utf-8").splitlines() if w.strip()]

    cols, splits = {}, set()
    for f in args.results:
        r = json.loads(Path(f).read_text(encoding="utf-8"))
        splits.add(r["split"])
        cols[f"{r['run']} ({r['decode']})"] = (count_preds(r["captions"], words), len(r["captions"]))
    if len(splits) > 1:
        sys.exit(f"Các file kết quả thuộc nhiều split khác nhau: {sorted(splits)}")
    if args.refs:
        refs = load_refs(args.refs)
        cols["tham chiếu"] = (count_refs(refs, words), len(refs))

    names = list(cols)
    lines = [f"Split `{splits.pop()}`: số ảnh có caption chứa từ (trên tổng số ảnh của cột)", "",
             "| Từ | " + " | ".join(f"{n} [/{cols[n][1]}]" for n in names) + " |",
             "|---|" + "---:|" * len(names)]
    for w in words:
        lines.append(f"| {w} | " + " | ".join(str(cols[n][0][w]) for n in names) + " |")
    lines.append("| **tổng** | " + " | ".join(str(sum(cols[n][0].values())) for n in names) + " |")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
