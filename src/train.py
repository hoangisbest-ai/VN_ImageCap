"""Vòng train chung theo G7 (HUONG_DAN_B ngày 3).

python -m src.train --config configs/E1.yaml --seed 1 [--resume runs/E1_s1/last.pt]
"""
import argparse
import json
import math
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import nn
from torch.optim.lr_scheduler import LambdaLR, ReduceLROnPlateau
from torch.utils.data import DataLoader

from src.data.caption_dataset import CaptionDataset
from src.eval.caption_metrics import caption_metrics
from src.models import build_model
from src.tokenizers import load_tokenizer

try:
    from src.decoding.search import greedy_decode  # G6, mảng C
except ImportError:
    greedy_decode = None


def greedy_fallback(model, feats, max_len, bos_id, eos_id, return_attn=False):
    # shortcut: greedy tạm để train chạy được trước khi mảng C giao src/decoding (G6); có rồi thì tự dùng bản của C
    # return_attn=True: trả thêm danh sách tensor α [số từ, T], mỗi hàng ứng với một từ sinh ra
    state = model.init_state(feats)
    prefix = torch.full((feats.size(0), 1), bos_id, dtype=torch.long, device=feats.device)
    done = torch.zeros(feats.size(0), dtype=torch.bool, device=feats.device)
    alphas = []
    for _ in range(max_len - 1):
        logp, state, a = model.step(prefix, state)
        if return_attn:
            alphas.append(a.float().cpu())
        nxt = logp.argmax(-1).masked_fill(done, eos_id)
        prefix = torch.cat([prefix, nxt[:, None]], dim=1)
        done |= nxt == eos_id
        if done.all():
            break
    seqs = [row[: row.index(eos_id)] if eos_id in row else row for row in prefix[:, 1:].tolist()]
    if not return_attn:
        return seqs
    att = torch.stack(alphas, dim=1)  # [B, bước, T]
    return seqs, [att[i, : len(s)] for i, s in enumerate(seqs)]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def build_optimizer(model, ocfg):
    cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[ocfg["name"]]
    return cls(model.parameters(), lr=ocfg["lr"], weight_decay=ocfg.get("weight_decay", 0.0))


def build_scheduler(opt, ocfg, total_steps):
    kind = ocfg.get("schedule")
    if kind == "plateau":
        # patience=1: giảm lr còn một nửa khi CIDEr val không tăng 2 epoch liền
        return ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=1)
    if kind == "warmup_cosine":
        warm = max(1, ocfg.get("warmup_steps", 0))

        def factor(s):
            if s < warm:
                return (s + 1) / warm
            p = min(1.0, (s - warm) / max(1, total_steps - warm))
            return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p))  # cosine về 10%

        return LambdaLR(opt, factor)
    return None


def compute_loss(model, batch, pad_id, label_smoothing, device, amp):
    feats = batch["feats"].to(device, non_blocking=True)
    tokens = batch["tokens"].to(device, non_blocking=True)
    with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
        out = model(feats, tokens)
    logits = out["logits"].float()
    ce = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), tokens[:, 1:].reshape(-1),
        ignore_index=pad_id, label_smoothing=label_smoothing,
    )
    return ce + out["aux_loss"].float(), ce


@torch.no_grad()
def decode_split(model, loader, tokenizer, max_len, device):
    model.eval()
    decode = greedy_decode or greedy_fallback
    preds = {}
    for batch in loader:
        seqs = decode(model, batch["feats"].to(device), max_len, tokenizer.bos_id, tokenizer.eos_id)
        for image_id, ids in zip(batch["image_ids"], seqs):
            preds[image_id] = tokenizer.decode([int(i) for i in ids])
    model.train()
    return preds


class Logger:
    """Ghi log.jsonl; thêm W&B nếu đã cài (tắt bằng WANDB_MODE=disabled)."""

    def __init__(self, cfg, run_dir: Path, run_name: str):
        self.file = open(run_dir / "log.jsonl", "a", encoding="utf-8")
        self.wb = None
        try:
            import wandb
        except ImportError:
            print("[!] Chưa cài wandb, chỉ ghi log.jsonl")
            return
        wcfg = cfg.get("wandb") or {}
        id_file = run_dir / "wandb_id.txt"
        run_id = id_file.read_text().strip() if id_file.exists() else wandb.util.generate_id()
        id_file.write_text(run_id)
        entity = wcfg.get("entity")
        self.wb = wandb.init(
            project=wcfg.get("project", "vi-captioning"), entity=None if entity in (None, "___") else entity,
            name=run_name, group=cfg["name"], id=run_id, resume="allow", config=cfg, dir=str(run_dir),
        )

    def log(self, data: dict, step: int):
        self.file.write(json.dumps({"step": step, **data}, ensure_ascii=False) + "\n")
        self.file.flush()
        if self.wb:
            self.wb.log(data, step=step)

    def samples(self, rows, step: int):
        if self.wb:
            import wandb

            self.wb.log({"val/samples": wandb.Table(columns=["image_id", "pred", "ref"], data=rows)}, step=step)

    def close(self):
        self.file.close()
        if self.wb:
            self.wb.finish()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--resume", default=None, help="đường dẫn last.pt")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.seed is not None:
        cfg["seed"] = args.seed
    seed = cfg.get("seed", 1)
    set_seed(seed)
    paths, dcfg, tcfg, ocfg = cfg["paths"], cfg["data"], cfg["train"], cfg["optim"]
    max_len = cfg["decode"]["max_len"]

    run_name = f"{cfg['name']}_s{seed}"
    run_dir = Path(args.resume).parent if args.resume else Path(paths["run_root"]) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg["git_commit"] = git_commit()
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(tcfg.get("amp")) and device.type == "cuda"
    tok = load_tokenizer(cfg["tokenizer"])
    train_ds = CaptionDataset(dcfg["train"], dcfg["encoder"], tok, paths, "train", max_len)
    val_ds = CaptionDataset(dcfg["val"], dcfg["encoder"], tok, paths, "eval", max_len)
    workers = tcfg.get("num_workers", 2)
    gen = torch.Generator().manual_seed(seed)
    train_dl = DataLoader(
        train_ds, batch_size=tcfg["batch_size"], shuffle=True, generator=gen, num_workers=workers,
        collate_fn=train_ds.collate, pin_memory=device.type == "cuda", persistent_workers=workers > 0,
    )
    val_dl = DataLoader(val_ds, batch_size=tcfg["batch_size"], num_workers=workers, collate_fn=val_ds.collate)

    model = build_model(cfg["model"], train_ds.feat_dim, len(tok)).to(device)
    opt = build_optimizer(model, ocfg)
    sched = build_scheduler(opt, ocfg, tcfg["max_epochs"] * len(train_dl))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    start_epoch, best, bad_epochs, step = 0, float("-inf"), 0, 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        if sched is not None and ck.get("scheduler"):
            sched.load_state_dict(ck["scheduler"])
        start_epoch, best = ck["epoch"], ck["best_val_cider"]
        bad_epochs, step = ck.get("bad_epochs", 0), ck.get("step", 0)
        print(f"[*] Resume từ {args.resume}: epoch {start_epoch}, CIDEr tốt nhất {best:.2f}")
    elif tcfg.get("init_from"):
        model.load_state_dict(torch.load(tcfg["init_from"], map_location=device, weights_only=False)["model"])
        print(f"[*] Nạp trọng số model từ {tcfg['init_from']}")

    def save(path: Path, epochs_done: int):
        torch.save({
            "model": model.state_dict(), "optimizer": opt.state_dict(), "scaler": scaler.state_dict(),
            "epoch": epochs_done, "best_val_cider": best, "config": cfg, "git_commit": cfg["git_commit"],
            "scheduler": sched.state_dict() if sched is not None else None, "bad_epochs": bad_epochs, "step": step,
        }, path)

    logger = Logger(cfg, run_dir, run_name)
    refs = val_ds.references()
    smoothing, clip = tcfg.get("label_smoothing", 0.0), ocfg.get("grad_clip")
    save_every = tcfg.get("save_every_steps", 0)
    print(f"[*] {run_name}: {len(train_ds)} cặp train, {len(val_ds)} ảnh val, device={device}, amp={amp}")

    for epoch in range(start_epoch, tcfg["max_epochs"]):
        model.train()
        t0 = time.time()
        for batch in train_dl:
            loss, ce = compute_loss(model, batch, tok.pad_id, smoothing, device, amp)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if clip:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(opt)
            scaler.update()
            if isinstance(sched, LambdaLR):
                sched.step()
            step += 1
            if step % 50 == 0:
                logger.log({"train/loss": loss.item(), "train/ce": ce.item(), "lr": opt.param_groups[0]["lr"], "epoch": epoch}, step)
            if save_every and step % save_every == 0:
                save(run_dir / "last.pt", epoch)  # epoch đang dở: resume sẽ chạy lại epoch này

        epoch_time = time.time() - t0
        preds = decode_split(model, val_dl, tok, max_len, device)
        metrics = caption_metrics(preds, refs)
        cider = metrics["CIDEr"]
        if isinstance(sched, ReduceLROnPlateau):
            sched.step(cider)
        improved = cider > best
        if improved:
            best, bad_epochs = cider, 0
        else:
            bad_epochs += 1
        logger.log({**{f"val/{k}": v for k, v in metrics.items()}, "epoch": epoch + 1, "epoch_time_s": epoch_time}, step)
        logger.samples([[i, preds[i], refs[i][0]] for i in list(preds)[:5]], step)
        save(run_dir / "last.pt", epoch + 1)
        if improved:
            save(run_dir / "best.pt", epoch + 1)
        print(f"epoch {epoch + 1}: loss {loss.item():.3f} | CIDEr val {cider:.2f} (tốt nhất {best:.2f}) | {epoch_time:.0f}s")
        if bad_epochs >= tcfg["patience"]:
            print(f"[*] Dừng sớm sau {bad_epochs} epoch không tăng CIDEr")
            break
    logger.close()


if __name__ == "__main__":
    main()
