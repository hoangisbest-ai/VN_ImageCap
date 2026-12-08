"""Gộp kết quả thành bảng Markdown, CSV và LaTeX (booktabs) cho báo cáo (G8).

    python scripts/make_tables.py --runs-root runs --out report/tables/results.md

Chỉ đọc `<run>/results/*.json` do `src.evaluate` và `src.models.retrieval` ghi ra —
không chạy lại model, không đọc checkpoint. Nhiều seed của cùng một thí nghiệm
(`E1_s1`, `E1_s2`, …) được gộp thành "trung bình ± độ lệch chuẩn".

File có cờ `"simulated": true` bị bỏ qua: đó là chế độ chạy thông đường ống khi
chưa có checkpoint, điểm số không có nghĩa.
"""
import argparse
import csv
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional, Sequence

if hasattr(sys.stdout, "reconfigure"):  # console Windows mặc định cp1252, không in được tiếng Việt
    sys.stdout.reconfigure(encoding="utf-8")

CAPTION_KEYS = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "CIDEr", "ROUGE-L"]
RETRIEVAL_KEYS = ["t2i_r1", "t2i_r5", "t2i_r10", "i2t_r1", "i2t_r5", "i2t_r10", "mean"]
RETRIEVAL_LABELS = {
    "t2i_r1": "T2I R@1",
    "t2i_r5": "T2I R@5",
    "t2i_r10": "T2I R@10",
    "i2t_r1": "I2T R@1",
    "i2t_r5": "I2T R@5",
    "i2t_r10": "I2T R@10",
    "mean": "Mean",
}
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
        if key[2] != "greedy" and "alpha" in payload:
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

    Giao thức thực nghiệm quy định α được chọn một lần trên val rồi dùng chung cho mọi mô hình, nên nhiều α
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


def tex_escape(text: str) -> str:
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
    )


def tex_cell(values) -> str:
    formatted = cell(values)
    if formatted == "–":
        return "--"
    return formatted.replace(" ± ", r" $\pm$ ")


def write_csv(table, out_csv: Path) -> Path:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    all_keys = CAPTION_KEYS + RETRIEVAL_KEYS
    fieldnames = ["experiment", "split", "decode", "num_seeds"] + all_keys
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for (name, split, decode) in sorted(table):
            metrics = table[(name, split, decode)]
            n_seeds = max((len(v) for v in metrics.values()), default=0)
            row = {
                "experiment": name,
                "split": split,
                "decode": decode,
                "num_seeds": n_seeds,
            }
            for k in all_keys:
                row[k] = cell(metrics[k]) if k in metrics else ""
            writer.writerow(row)
    return out_csv


def _write_tex_table(
    path: Path,
    caption: str,
    label: str,
    headers: Sequence[str],
    align: str,
    rows: Sequence[Sequence[str]],
) -> Optional[Path]:
    if not rows:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "% Sinh tự động bởi scripts/make_tables.py, không sửa tay.",
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{align}}}",
        r"\toprule",
        " & ".join(headers) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(" & ".join(row) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return path


def _select_rows(
    table,
    exps: Sequence[str],
    splits: Sequence[str],
    decodes: Sequence[str],
    metric_keys: Sequence[str],
):
    selected = []
    for exp in exps:
        for split in splits:
            for decode in decodes:
                metrics = table.get((exp, split, decode))
                if metrics and any(k in metrics for k in metric_keys):
                    selected.append((exp, split, decode, metrics))
    return selected


def build_latex_tables(table, out_dir: Path) -> list[Path]:
    """Sinh 6 bảng LaTeX booktabs chuẩn báo cáo (bỏ qua bảng chưa có số liệu)."""
    test_splits = ("openviic_test", "xm3600_test", "ktvic_test", "uitviic_test")
    cross_splits = ("xm3600_test", "ktvic_test", "uitviic_test")
    written: list[Path] = []

    def emit(
        filename: str,
        caption: str,
        label: str,
        selected,
        metric_keys: Sequence[str],
        include_split: bool,
        include_decode: bool,
        metric_labels: Optional[dict] = None,
    ) -> None:
        if not selected:
            return
        meta_headers = ["Thí nghiệm"]
        if include_split:
            meta_headers.append("Tập kiểm thử")
        if include_decode:
            meta_headers.append("Giải mã")
        key_headers = [
            tex_escape(metric_labels[k] if metric_labels and k in metric_labels else k)
            for k in metric_keys
        ]
        align = ("l" * len(meta_headers)) + ("r" * len(metric_keys))
        body = []
        for exp, split, decode, metrics in selected:
            row = [tex_escape(exp)]
            if include_split:
                row.append(tex_escape(split))
            if include_decode:
                row.append(tex_escape(decode))
            row.extend(tex_cell(metrics.get(k, [])) for k in metric_keys)
            body.append(row)
        p = _write_tex_table(out_dir / filename, caption, label, meta_headers + key_headers, align, body)
        if p is not None:
            written.append(p)

    # Bảng 1: So sánh kiến trúc E1-E5 trên openviic_test (beam3)
    emit(
        "table1_rq1_architectures.tex",
        r"So sánh các kiến trúc E1--E5 trên tập \texttt{openviic\_test} (beam search, beam=3, $\alpha=0{,}8$).",
        "tab:rq1_architectures",
        _select_rows(table, ("E1", "E2", "E3", "E4", "E5"), ("openviic_test",), ("beam3",), CAPTION_KEYS),
        CAPTION_KEYS,
        include_split=False,
        include_decode=False,
    )

    # Bảng 2: Tổng hợp CIDEr của E1-E5 trên cả 4 tập kiểm thử (beam3)
    cross_exps = ("E1", "E2", "E3", "E4", "E5")
    if _select_rows(table, cross_exps, cross_splits, ("beam3",), ("CIDEr",)):
        t2_rows = []
        for exp in cross_exps:
            vals = [tex_cell(table.get((exp, sp, "beam3"), {}).get("CIDEr", [])) for sp in test_splits]
            if any(v != "--" for v in vals):
                t2_rows.append([tex_escape(exp)] + vals)
        p_t2 = _write_tex_table(
            out_dir / "table2_cross_domain.tex",
            r"Tổng hợp CIDEr của E1--E5 trên 4 tập kiểm thử (\texttt{openviic\_test}, \texttt{xm3600\_test}, \texttt{ktvic\_test}, \texttt{uitviic\_test}; beam=3, $\alpha=0{,}8$).",
            "tab:rq2_cross_domain",
            ["Thí nghiệm"] + [tex_escape(sp) for sp in test_splits],
            "lrrrr",
            t2_rows,
        )
        if p_t2 is not None:
            written.append(p_t2)

    # Bảng 3 (RQ3): So sánh gộp dữ liệu E4, E6, E7
    emit(
        "table3_rq3_multidata.tex",
        r"Ảnh hưởng của dữ liệu huấn luyện (E4, E6, E7, beam=3).",
        "tab:rq3_multidata",
        _select_rows(table, ("E4", "E6", "E7"), test_splits, ("beam3",), CAPTION_KEYS),
        CAPTION_KEYS,
        include_split=True,
        include_decode=False,
    )

    # Bảng 4 (RQ4): So sánh phương pháp tách từ (mốc E4 âm tiết, E8 từ ghép, E9 BPE)
    emit(
        "table4_rq4_tokenizer.tex",
        r"Ảnh hưởng của phương pháp tách từ (E4 âm tiết, E8 từ ghép, E9 BPE; beam=3).",
        "tab:rq4_tokenizer",
        _select_rows(table, ("E4", "E8", "E9"), test_splits, ("beam3",), CAPTION_KEYS),
        CAPTION_KEYS,
        include_split=True,
        include_decode=False,
    )

    # Bảng 5 (RQ5): Tìm ảnh bằng câu tiếng Việt R1-R4 trên openviic_test và xm3600_test
    r5_rows = _select_rows(
        table, ("R1", "R2", "R3", "R4"), ("openviic_test", "xm3600_test"), ("-",), RETRIEVAL_KEYS
    )
    emit(
        "table5_rq5_retrieval.tex",
        r"Kết quả tìm ảnh--câu hai chiều R1--R4 trên \texttt{openviic\_test} và \texttt{xm3600\_test}.",
        "tab:rq5_retrieval",
        r5_rows,
        RETRIEVAL_KEYS,
        include_split=True,
        include_decode=False,
        metric_labels=RETRIEVAL_LABELS,
    )

    # Bảng 6: Ảnh hưởng của giải mã greedy, beam3, beam5 cho E1-E4 trên openviic_test
    emit(
        "table6_decoding.tex",
        r"So sánh chiến lược giải mã (greedy, beam3, beam5) của E1--E4 trên \texttt{openviic\_test}.",
        "tab:decoding",
        _select_rows(table, ("E1", "E2", "E3", "E4"), ("openviic_test",), ("greedy", "beam3", "beam5"), CAPTION_KEYS),
        CAPTION_KEYS,
        include_split=False,
        include_decode=True,
    )

    return written


def _resolve_optional_path(value: str, auto_path: Path) -> Optional[Path]:
    norm = value.strip().lower()
    if norm in ("", "none", "false"):
        return None
    if norm == "auto":
        return auto_path
    return Path(value)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--out", default="report/tables/results.md")
    ap.add_argument("--tex-dir", default="auto", help="Thư mục xuất bảng LaTeX .tex ('auto' = cùng thư mục --out, 'none' để bỏ)")
    ap.add_argument("--csv", default="auto", help="File CSV tổng hợp ('auto' = results.csv cạnh --out, 'none' để bỏ)")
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
    out.write_text("\n".join(parts), encoding="utf-8", newline="\n")
    print(f"[V] {out}  ({len(table)} dòng, bỏ qua {len(skipped)} file)")

    csv_path = _resolve_optional_path(args.csv, out.parent / "results.csv")
    if csv_path is not None:
        write_csv(table, csv_path)
        print(f"[V] {csv_path}")

    tex_dir = _resolve_optional_path(args.tex_dir, out.parent)
    if tex_dir is not None:
        tex_files = build_latex_tables(table, tex_dir)
        print(f"[V] Đã xuất {len(tex_files)} bảng LaTeX vào {tex_dir}")


if __name__ == "__main__":
    main()
