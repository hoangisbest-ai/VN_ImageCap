import csv
import json
import subprocess
import sys
from pathlib import Path

from scripts.make_tables import (
    CAPTION_KEYS,
    RETRIEVAL_KEYS,
    build_latex_tables,
    collect,
    tex_cell,
    write_csv,
)


def _write_caption_result(
    runs_root: Path, run_name: str, split: str, decode: str, base_score: float, simulated: bool = False
):
    path = runs_root / run_name / "results" / f"{split}_{decode}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "run": run_name,
        "split": split,
        "decode": decode,
        "alpha": 0.0 if decode == "greedy" else 0.8,
        "metrics": {k: base_score + i for i, k in enumerate(CAPTION_KEYS)},
    }
    if simulated:
        payload["simulated"] = True
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_retrieval_result(runs_root: Path, run_name: str, split: str, base_score: float):
    path = runs_root / run_name / "results" / f"{split}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "run": run_name,
        "split": split,
        "metrics": {k: base_score + i for i, k in enumerate(RETRIEVAL_KEYS)},
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_tex_cell_formats_pm_and_missing():
    assert tex_cell([]) == "--"
    assert tex_cell([50.0]) == "50.00"
    assert tex_cell([10.0, 12.0]) == r"11.00 $\pm$ 1.41"


def test_make_tables_generates_markdown_csv_and_six_latex_tables(tmp_path):
    runs_root = tmp_path / "runs"
    for exp in ("E1", "E2", "E3", "E4"):
        for seed, delta in (("s1", 0.0), ("s2", 2.0)):
            run_name = f"{exp}_{seed}"
            _write_caption_result(runs_root, run_name, "openviic_test", "beam3", 40.0 + delta)
            _write_caption_result(runs_root, run_name, "openviic_test", "greedy", 38.0 + delta)
            _write_caption_result(runs_root, run_name, "openviic_test", "beam5", 39.5 + delta)

    for exp in ("E3", "E4", "E5"):
        _write_caption_result(runs_root, f"{exp}_s1", "openviic_test", "beam3", 45.0)
        _write_caption_result(runs_root, f"{exp}_s1", "xm3600_test", "beam3", 25.0)
        _write_caption_result(runs_root, f"{exp}_s1", "ktvic_test", "beam3", 30.0)
        _write_caption_result(runs_root, f"{exp}_s1", "uitviic_test", "beam3", 32.0)

    for exp in ("E6", "E7", "E8", "E9"):
        _write_caption_result(runs_root, f"{exp}_s1", "openviic_test", "beam3", 55.0)

    # Simulated file must be skipped
    _write_caption_result(runs_root, "E1_sim", "openviic_test", "beam3", 99.0, simulated=True)

    for run_name, score in (("R1", 5.0), ("R2", 15.0), ("R3", 35.0), ("R4", 45.0)):
        _write_retrieval_result(runs_root, run_name, "openviic_test", score)
        _write_retrieval_result(runs_root, run_name, "xm3600_test", score + 2.0)

    out_dir = tmp_path / "out"
    out_md = out_dir / "results.md"
    subprocess.run(
        [
            sys.executable,
            "scripts/make_tables.py",
            "--runs-root",
            str(runs_root),
            "--out",
            str(out_md),
        ],
        check=True,
    )

    assert out_md.is_file()
    md_text = out_md.read_text(encoding="utf-8")
    assert "| E1_sim |" not in md_text
    assert "### Bị bỏ qua" in md_text
    assert "CẢNH BÁO" not in md_text
    assert "R4" in md_text

    out_csv = out_dir / "results.csv"
    assert out_csv.is_file()
    with out_csv.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert all(r["experiment"] != "E1_sim" for r in rows)
    assert any(r["experiment"] == "E1" and "±" in r["BLEU-1"] for r in rows)
    assert any(r["experiment"] == "R4" and r["split"] == "openviic_test" for r in rows)

    expected_tex = [
        "table1_rq1_architectures.tex",
        "table2_cross_domain.tex",
        "table3_rq3_multidata.tex",
        "table4_rq4_tokenizer.tex",
        "table5_rq5_retrieval.tex",
        "table6_decoding.tex",
    ]
    for name in expected_tex:
        tex_path = out_dir / name
        assert tex_path.is_file(), f"Thiếu file {name}"
        content = tex_path.read_text(encoding="utf-8")
        assert r"\toprule" in content
        assert r"\midrule" in content
        assert r"\bottomrule" in content

    t1 = (out_dir / "table1_rq1_architectures.tex").read_text(encoding="utf-8")
    assert "E5" in t1
    t2 = (out_dir / "table2_cross_domain.tex").read_text(encoding="utf-8")
    assert r"uitviic\_test" in t2 and "E1" in t2 and "E5" in t2
    t5 = (out_dir / "table5_rq5_retrieval.tex").read_text(encoding="utf-8")
    assert "R4" in t5 and "T2I R@1" in t5
    t6 = (out_dir / "table6_decoding.tex").read_text(encoding="utf-8")
    assert "greedy" in t6 and "beam3" in t6 and "beam5" in t6


def test_direct_helpers_work_independently(tmp_path):
    runs_root = tmp_path / "runs"
    _write_caption_result(runs_root, "E4_s1", "openviic_test", "beam3", 50.0)
    table, skipped, _ = collect(runs_root)
    assert not skipped
    csv_path = write_csv(table, tmp_path / "sub" / "summary.csv")
    assert csv_path.is_file()
    tex_files = build_latex_tables(table, tmp_path / "tex")
    assert [p.name for p in tex_files] == [
        "table1_rq1_architectures.tex",
        "table3_rq3_multidata.tex",
        "table4_rq4_tokenizer.tex",
        "table6_decoding.tex",
    ]
