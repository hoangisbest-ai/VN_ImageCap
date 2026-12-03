"""Gộp kết quả thành bảng Markdown cho báo cáo (G8).

    python scripts/make_tables.py --runs-root runs --out report/tables/results.md

Chỉ đọc `<run>/results/*.json` do `src.evaluate` và `src.models.retrieval` ghi ra —
không chạy lại model, không đọc checkpoint. Nhiều seed của cùng một thí nghiệm
(`E1_s1`, `E1_s2`, …) được gộp thành "trung bình ± độ lệch chuẩn" theo PLAN.

File có cờ `"simulated": true` bị bỏ qua: đó là chế độ chạy thông đường ống khi
chưa có checkpoint, điểm số không có nghĩa.
"""
import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):  # console Windows mặc định cp1252, không in được tiếng Việt
    sys.stdout.reconfigure(encoding="utf-8")

CAPTION_KEYS = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "CIDEr", "ROUGE-L"]
RETRIEVAL_KEYS = ["t2i_r1", "t2i_r5", "t2i_r10", "i2t_r1", "i2t_r5", "i2t_r10", "mean"]
SEED_RE = re.compile(r"^(?P<name>.+)_s(?P<seed>\d+)$")


def experiment_name(run_dir_name: str) -> str:
    """E1_s2 -> E1; R1 giữ nguyên."""
    m = SEED_RE.match(run_dir_name)
    return m.group("name") if m else run_dir_name


def collect(runs_root: Path):
    """Trả {(thí nghiệm, split, decode): {chỉ số: [giá trị theo seed]}} và danh sách file bị bỏ."""
    table = defaultdict(lambda: defaultdict(list))
    skipped = []
    alphas = defaultdict(set)   # (thí nghiệm, split, giải mã) -> các α đã thấy
    for path in sorted(runs_root.glob("*/results/*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            skipped.append((path, "không đọc được JSON"))
            continue
        if payload.get("simulated"):
            skipped.append((path, "chế độ mô phỏng, không có checkpoint"))
            continue
        metrics = payload.get("metrics")
        if not metrics:
            skipped.append((path, "không có trường metrics"))
            continue
        key = (
            experiment_name(path.parent.parent.name),
            payload.get("split", path.stem),
            payload.get("decode", "-"),
        )
        if "alpha" in payload:
            alphas[key].add(float(payload["alpha"]))
        for metric, value in metrics.items():
            table[key][metric].append(float(value))
    return table, skipped, alphas


def cell(values) -> str:
    """Một seed -> '12.34'; nhiều seed -> '12.34 ± 0.56'."""
    if not values:
        return "–"
    if len(values) == 1:
        return f"{values[0]:.2f}"
    return f"{statistics.mean(values):.2f} ± {statistics.stdev(values):.2f}"


def render(table, keys, title: str, with_decode: bool) -> str:
    rows = {k: v for k, v in table.items() if any(m in v for m in keys)}
    if not rows:
        return ""
    head = ["Thí nghiệm", "Split"] + (["Giải mã"] if with_decode else []) + keys + ["Số seed"]
    lines = [f"### {title}", "", "| " + " | ".join(head) + " |",
             "|" + "---|" * len(head)]
    for (name, split, decode) in sorted(rows):
        metrics = rows[(name, split, decode)]
        n_seeds = max((len(v) for v in metrics.values()), default=0)
        cells = [name, split] + ([decode] if with_decode else [])
        cells += [cell(metrics.get(k, [])) for k in keys] + [str(n_seeds)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def ghi_chu_alpha(alphas):
    """Nêu rõ α mà bảng đang dùng, và báo động nếu các dòng không cùng một α.

    PLAN quy định α được chọn một lần trên val rồi dùng chung cho mọi mô hình, nên nhiều α
    trong cùng một bảng nghĩa là các dòng không so sánh được với nhau. Tên file kết quả
    không chứa α (hợp đồng G8), nên nếu không in ra thì chuyện này hoàn toàn vô hình.
    """
    if not alphas:
        return []
    tat_ca = sorted({a for aset in alphas.values() for a in aset})
    if len(tat_ca) == 1:
        return [f"Giải mã beam dùng hệ số phạt độ dài α = {tat_ca[0]:g}.", ""]
    dong = ["> **CẢNH BÁO: bảng trộn nhiều α, các dòng KHÔNG so sánh được với nhau.**",
            "> α phải được chọn một lần trên val rồi dùng chung cho mọi mô hình.", ">"]
    for key in sorted(alphas):
        ten, split, decode = key
        dong.append(f"> - {ten} · {split} · {decode}: α = "
                    + ", ".join(f"{a:g}" for a in sorted(alphas[key])))
    return dong + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--out", default="report/tables/results.md")
    args = ap.parse_args()

    runs_root = Path(args.runs_root)
    if not runs_root.is_dir():
        raise SystemExit(f"Không thấy thư mục {runs_root}")

    table, skipped, alphas = collect(runs_root)
    if not table:
        raise SystemExit(f"Không có file kết quả hợp lệ nào trong {runs_root}/*/results/")

    parts = ["# Bảng kết quả", "",
             "Sinh tự động bằng `scripts/make_tables.py`, đừng sửa tay.", ""]
    parts += ghi_chu_alpha(alphas)
    for section in (
        render(table, CAPTION_KEYS, "Sinh chú thích (RQ1–RQ4)", with_decode=True),
        render(table, RETRIEVAL_KEYS, "Tìm ảnh bằng câu tiếng Việt (RQ5)", with_decode=False),
    ):
        if section:
            parts.append(section)
    if skipped:
        parts.append("### Bị bỏ qua\n")
        parts += [f"- `{p}`: {why}" for p, why in skipped]
        parts.append("")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"[V] {out}  ({len(table)} dòng, bỏ qua {len(skipped)} file)")


if __name__ == "__main__":
    main()
