"""R4: Tìm ảnh bằng BM25 trên chú thích do mô hình tốt nhất sinh ra (rank_bm25).

Cách dùng:
    python scripts/run_r4.py --pred-json runs/E5_s1/results/openviic_val_beam3.json --split openviic_val
    python scripts/run_r4.py --pred-json runs/E5_s1/results/openviic_test_beam3.json --split openviic_test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.retrieval_metrics import retrieval_metrics
from src.models.retrieval import load_split
from src.tokenizers.normalize import normalize

CANONICAL_KEYS = ("t2i_r1", "t2i_r5", "t2i_r10", "i2t_r1", "i2t_r5", "i2t_r10", "mean")


def tokenize_vi(text: str) -> List[str]:
    return normalize(text).split()


def load_predictions(pred_path: Path) -> Tuple[Dict[str, str], dict]:
    payload = json.loads(pred_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"File dự đoán không phải JSON object: {pred_path}")
    raw_caps = payload.get("captions", payload)
    if not isinstance(raw_caps, dict) or not raw_caps:
        raise ValueError(f"Không tìm thấy từ điển 'captions' hợp lệ trong {pred_path}")
    pred_map = {str(img_id): str(cap) for img_id, cap in raw_caps.items()}
    return pred_map, payload


def infer_split(pred_path: Path, payload: dict) -> str:
    if isinstance(payload.get("split"), str) and payload["split"].strip():
        return payload["split"].strip()
    stem = pred_path.stem
    for suffix in ("_greedy", "_beam3", "_beam5"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def score_bm25(corpus_texts: Sequence[str], query_texts: Sequence[str]) -> np.ndarray:
    num_queries = len(query_texts)
    num_docs = len(corpus_texts)
    if num_queries == 0 or num_docs == 0:
        raise ValueError("Danh sách câu truy vấn và tập ảnh không được rỗng")

    corpus_tokens = [tokenize_vi(text) for text in corpus_texts]
    if all(len(toks) == 0 for toks in corpus_tokens):
        return np.zeros((num_queries, num_docs), dtype=np.float32)

    bm25 = BM25Okapi(corpus_tokens)
    sim = np.empty((num_queries, num_docs), dtype=np.float32)
    for idx, query in enumerate(query_texts):
        q_tokens = tokenize_vi(query)
        sim[idx] = bm25.get_scores(q_tokens) if q_tokens else 0.0
    return sim


def evaluate_r4(
    pred_json: Path,
    ann_path: Path,
    split: Optional[str] = None,
    out_path: Optional[Path] = None,
) -> dict:
    pred_map, pred_payload = load_predictions(pred_json)
    split_name = split or infer_split(pred_json, pred_payload)

    image_ids, captions, txt2img = load_split(ann_path)
    corpus_texts = [pred_map.get(str(img_id), "") for img_id in image_ids]
    matched = sum(1 for img_id in image_ids if str(img_id) in pred_map)
    if matched == 0:
        raise ValueError(f"Không khớp image_id nào giữa {pred_json} và {ann_path}")
    if matched < len(image_ids):
        print(
            f"[!] Cảnh báo: chỉ khớp {matched}/{len(image_ids)} ảnh từ {pred_json}",
            file=sys.stderr,
        )

    sim = score_bm25(corpus_texts, captions)
    raw_metrics = retrieval_metrics(sim, txt2img)
    metrics = {k: round(float(raw_metrics[k]), 2) for k in CANONICAL_KEYS}

    result = {
        "run": "R4",
        "split": split_name,
        "pred_json": str(pred_json),
        "source_run": str(pred_payload.get("run", "")),
        "source_decode": str(pred_payload.get("decode", "")),
        "num_images": len(image_ids),
        "matched_captions": matched,
        "num_queries": len(captions),
        "metrics": metrics,
    }

    target = out_path or (ROOT / "runs" / "R4" / "results" / f"{split_name}.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="R4 BM25 retrieval trên chú thích mô hình sinh ra.")
    ap.add_argument("--pred-json", required=True, help="File *_beam3.json chứa 'captions' của mô hình tốt nhất")
    ap.add_argument("--data-root", default="data", help="Thư mục dữ liệu chứa annotations/<split>.json")
    ap.add_argument("--split", default=None, help="Tên split (mặc định suy từ file dự đoán)")
    ap.add_argument("--out", default=None, help="File JSON đầu ra (mặc định: runs/R4/results/<split>.json)")
    args = ap.parse_args()

    pred_path = Path(args.pred_json)
    _, payload = load_predictions(pred_path)
    split_name = args.split or infer_split(pred_path, payload)
    ann_path = Path(args.data_root) / "annotations" / f"{split_name}.json"
    if not ann_path.is_file():
        raise SystemExit(f"Không tìm thấy file chú thích: {ann_path}")

    out_path = Path(args.out) if args.out else None
    result = evaluate_r4(pred_path, ann_path, split=split_name, out_path=out_path)
    m = result["metrics"]
    target = out_path or (ROOT / "runs" / "R4" / "results" / f"{split_name}.json")
    print(
        f"[R4 | {split_name}] T2I R@1={m['t2i_r1']:.2f} R@5={m['t2i_r5']:.2f} R@10={m['t2i_r10']:.2f} | "
        f"I2T R@1={m['i2t_r1']:.2f} R@5={m['i2t_r5']:.2f} R@10={m['i2t_r10']:.2f} | "
        f"Mean={m['mean']:.2f}"
    )
    print(f"[V] Đã ghi {target}")


if __name__ == "__main__":
    main()
