"""Overfit 1 batch (cổng kiểm tra mô hình): CE train phải xuống dưới 0,1 sau khoảng 300 bước.

python scripts/overfit_batch.py --config configs/E1.yaml [--n 64 --steps 300]
Lấy n cặp từ n ảnh khác nhau (mỗi ảnh 1 câu) để bài toán có lời giải duy nhất.

Cổng này luôn chạy với label_smoothing = 0, bỏ qua giá trị trong config. Lý do:
smoothing sinh ra để *ngăn* mô hình đặt toàn bộ xác suất vào token đúng, nên nó
chặn đúng cái mà phép thử này muốn đo. Với ε = 0,1 và từ điển 1.918 token, CE có
smoothing không xuống dưới ~1,08 được, còn CE không smoothing cũng chỉ tới
-log(1 - ε) = 0,105 — cả hai đều trượt ngưỡng 0,1 dù mô hình hoàn toàn bình thường.
Tắt smoothing thì E1/E3 (vốn đã ε = 0) không đổi gì, còn E2/E4/E5 mới đo được.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
import yaml

from src.data.caption_dataset import CaptionDataset
from src.models import build_model
from src.tokenizers import load_tokenizer
from src.train import build_optimizer, compute_loss, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--steps", type=int, default=300)
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    set_seed(cfg.get("seed", 1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(cfg["train"].get("amp")) and device.type == "cuda"
    tok = load_tokenizer(cfg["tokenizer"])
    ds = CaptionDataset(cfg["data"]["train"], cfg["data"]["encoder"], tok, cfg["paths"], "train", cfg["decode"]["max_len"])

    picked, seen = [], set()
    for idx, (row, _) in enumerate(ds.items):
        if row not in seen:
            seen.add(row)
            picked.append(idx)
        if len(picked) == args.n:
            break
    batch = ds.collate([ds[i] for i in picked])

    model = build_model(cfg["model"], ds.feat_dim, len(tok)).to(device).train()
    opt = build_optimizer(model, cfg["optim"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    config_smoothing = cfg["train"].get("label_smoothing", 0.0)
    if config_smoothing:
        print(f"[i] Config đặt label_smoothing = {config_smoothing}, cổng overfit chạy với 0 "
              f"(xem docstring): có smoothing thì CE không xuống dưới ~1,08 được.")

    for step in range(1, args.steps + 1):
        loss, ce = compute_loss(model, batch, tok.pad_id, 0.0, device, amp)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if step % 50 == 0 or step == 1:
            print(f"step {step:4d}: loss {loss.item():.4f} | CE {ce.item():.4f}")
    verdict = "ĐẠT" if ce.item() < 0.1 else "CHƯA ĐẠT"
    print(f"[{verdict}] CE cuối = {ce.item():.4f} trên {len(picked)} cặp (ngưỡng 0,1)")


if __name__ == "__main__":
    main()
