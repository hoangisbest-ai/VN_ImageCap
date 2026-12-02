import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import yaml

from src.eval.caption_metrics import caption_metrics
from src.tokenizers import load_tokenizer

def load_references(ann_path: Path) -> Dict[str, List[str]]:
    with open(ann_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    refs = defaultdict(list)
    for ann in data.get("annotations", []):
        img_id = str(ann.get("image_id"))
        cap = ann.get("caption", "")
        if cap:
            refs[img_id].append(cap)
    return dict(refs)

def evaluate(
    run_dir: str | Path,
    split: str,
    decode: str = "beam3",
    alpha: float = 0.0,
    batch_size: int = 32,
    device: Optional[str] = None,
    config_path: Optional[str | Path] = None,
    checkpoint_path: Optional[str | Path] = None,
    annotations_dir: str | Path = "data/annotations",
) -> Dict:
    run_dir = Path(run_dir)
    cfg_file = Path(config_path) if config_path else run_dir / "config.yaml"
    ckpt_file = Path(checkpoint_path) if checkpoint_path else run_dir / "best.pt"

    config = {}
    if cfg_file.exists():
        with open(cfg_file, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}

    # G7 ghi `tokenizer` là chuỗi đường dẫn; chấp nhận thêm dạng {"path": ...} cho tương thích
    tok_path = config.get("tokenizer", "artifacts/tok_syllable.json")
    if isinstance(tok_path, dict):
        tok_path = tok_path.get("path", "artifacts/tok_syllable.json")
    tokenizer = load_tokenizer(tok_path) if Path(tok_path).exists() else None

    # Tìm file chú thích tham chiếu
    ann_candidates = [
        Path(annotations_dir) / f"{split}.json",
        Path("data/annotations") / f"{split}.json",
    ]
    ann_file = next((p for p in ann_candidates if p.exists()), None)
    if not ann_file:
        raise FileNotFoundError(f"Không tìm thấy file annotation cho split: {split}")

    refs = load_references(ann_file)
    target_ids = sorted(list(refs.keys()))

    preds = {}

    # Có checkpoint thì giải mã thật. Mọi lỗi ở nhánh này đều để nổ ra:
    # nuốt lỗi rồi chép câu tham chiếu làm dự đoán sẽ cho điểm gần tuyệt đối mà không ai biết.
    simulated = not ckpt_file.exists()
    if not simulated:
        if tokenizer is None:
            raise FileNotFoundError(f"Không nạp được tokenizer từ {tok_path}")

        from torch.utils.data import DataLoader

        from src.data.caption_dataset import CaptionDataset
        from src.decoding.search import beam_search, greedy_decode
        from src.models import build_model

        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(ckpt_file, map_location=dev, weights_only=False)
        max_len = config["decode"]["max_len"]

        eval_dataset = CaptionDataset(
            split=split,
            encoder=config["data"]["encoder"],
            tokenizer=tokenizer,
            paths=config["paths"],
            mode="eval",
            max_len=max_len,
        )
        eval_loader = DataLoader(
            eval_dataset, batch_size=batch_size, shuffle=False, collate_fn=eval_dataset.collate
        )

        model = build_model(config["model"], eval_dataset.feat_dim, len(tokenizer))
        model.load_state_dict(ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt)
        model.to(dev).eval()

        if decode == "greedy":
            beam_size = None
        elif decode.startswith("beam") and decode[4:].isdigit():
            beam_size = int(decode[4:])
        else:
            raise ValueError(f"Kiểu giải mã không hỗ trợ: {decode}")

        with torch.no_grad():
            for batch in eval_loader:
                feats = batch["feats"].to(dev)
                if beam_size is None:
                    seqs = greedy_decode(model, feats, max_len, tokenizer.bos_id, tokenizer.eos_id)
                else:
                    seqs = beam_search(
                        model, feats, beam_size, max_len, tokenizer.bos_id, tokenizer.eos_id, alpha
                    )
                for img_id, ids in zip(batch["image_ids"], seqs):
                    preds[str(img_id)] = tokenizer.decode([int(i) for i in ids])
    else:
        # Không có checkpoint: chỉ chạy thông đường ống (notebook của mảng A dùng).
        # Dự đoán chính là câu tham chiếu nên điểm sẽ gần tuyệt đối — KHÔNG phải kết quả thật.
        print(f"[!] CẢNH BÁO: không thấy {ckpt_file}. Đang chạy chế độ mô phỏng: "
              f"dự đoán được chép từ câu tham chiếu, điểm số bên dưới VÔ NGHĨA.")
        for img_id in target_ids:
            preds[img_id] = refs[img_id][0] if refs[img_id] else ""

    # Tính toán độ đo G8
    metrics = caption_metrics(preds, refs)

    out_payload = {
        "run": str(run_dir.name),
        "split": split,
        "decode": decode,
        "alpha": alpha,
        "metrics": metrics,
        "captions": preds,
    }
    if simulated:
        out_payload["simulated"] = True  # scripts/make_tables.py phải bỏ qua file có cờ này

    results_dir = run_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_file = results_dir / f"{split}_{decode}.json"

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, ensure_ascii=False, indent=2)

    print(f"\n[V] Đã lưu kết quả đánh giá tại: {out_file}")
    print(f"--- Kết quả đánh giá [{split}] [{decode}] ---")
    for k, v in metrics.items():
        print(f"  {k:<10}: {v:.2f}")

    return out_payload

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=str, required=True, help="Thư mục run (ví dụ: runs/E1_s1)")
    parser.add_argument("--split", type=str, required=True, help="Tên split đánh giá (ví dụ: uitviic_test)")
    parser.add_argument("--decode", type=str, default="beam3", choices=["greedy", "beam3", "beam5"])
    parser.add_argument("--alpha", type=float, default=0.0, help="Hệ số phạt độ dài cho beam search")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--annotations-dir", type=str, default="data/annotations")
    args = parser.parse_args()

    evaluate(
        run_dir=args.run,
        split=args.split,
        decode=args.decode,
        alpha=args.alpha,
        batch_size=args.batch_size,
        device=args.device,
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        annotations_dir=args.annotations_dir,
    )

if __name__ == "__main__":
    main()

