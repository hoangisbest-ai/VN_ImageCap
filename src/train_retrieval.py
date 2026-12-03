"""R2 — tinh chỉnh nhánh văn bản kiểu LiT bằng InfoNCE (mảng C, HUONG_DAN_C ngày 10-12).

    python -m src.train_retrieval --config configs/R2.yaml [--seed 1]

Nhánh ảnh bị khóa hoàn toàn: dùng thẳng `pooled.npy` đã trích sẵn (G2), không có
forward ảnh nào trong vòng train. Nhánh văn bản khóa embedding và `freeze_layers`
lớp XLM-R đầu, chỉ tinh chỉnh các lớp cuối và lớp chiếu văn bản.
"""
import argparse
import json
import random
import re
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import yaml
from torch.optim.lr_scheduler import LambdaLR

from src.eval.retrieval_metrics import retrieval_metrics
from src.models.retrieval import (
    encode_texts,
    info_nce,
    l2_normalize,
    load_clip,
    load_image_embeddings,
    load_split,
)
from src.train import set_seed

MAX_LOGIT_SCALE = float(np.log(100.0))


def group_captions(captions: List[str], txt2img: List[int], n_images: int) -> List[List[str]]:
    """Gom câu theo ảnh: trả list n_images phần tử, mỗi phần tử là list câu của ảnh đó."""
    per_image: List[List[str]] = [[] for _ in range(n_images)]
    for caption, img in zip(captions, txt2img):
        per_image[img].append(caption)
    return per_image


def diem_chon(metrics: Dict[str, float], tieu_chi: str) -> float:
    """Điểm dùng để chọn checkpoint tốt nhất trên val.

    Đề tài là "tìm ảnh bằng tiếng Việt", tức chiều **văn bản → ảnh** (`t2i`), nên đó là
    mặc định. Dùng `mean` của cả hai chiều là sai cho bài toán này, và lần chạy đầu đã cho
    thấy rõ: `mean` tăng đều qua 5 epoch (55,22 → 56,20) nhưng **toàn bộ** mức tăng đến từ
    chiều ảnh → văn bản (61,81 → 66,05), còn chiều văn bản → ảnh thì tệ dần
    (48,62 → 46,34; `t2i_r1` 30,49 → 26,64). Chọn theo `mean` nên lại chọn đúng epoch tệ
    nhất cho chiều mà đề tài cần.
    """
    if tieu_chi == "t2i":
        return (metrics["t2i_r1"] + metrics["t2i_r5"] + metrics["t2i_r10"]) / 3
    if tieu_chi == "i2t":
        return (metrics["i2t_r1"] + metrics["i2t_r5"] + metrics["i2t_r10"]) / 3
    if tieu_chi == "mean":
        return float(metrics["mean"])
    raise ValueError(f"train.select_by không hợp lệ: {tieu_chi!r} (chọn t2i | i2t | mean)")


def split_text_parameters(model, freeze_layers: int) -> Dict[str, list]:
    """Khóa embedding + `freeze_layers` lớp đầu của XLM-R; chia phần còn lại thành 2 nhóm lr.

    Bám theo tên tham số (`...layer.<i>...`) nên không phụ thuộc cấu trúc cụ thể của
    open_clip. Trả {"encoder": [...], "projection": [...]} và in lại để kiểm tra trên Kaggle.
    """
    layer_re = re.compile(r"\.layers?\.(\d+)\.")
    text_params = [(n, p) for n, p in model.named_parameters() if n.startswith("text")]
    if not text_params:
        raise RuntimeError("Không thấy tham số nào thuộc nhánh văn bản (tiền tố 'text')")

    depths = {int(m.group(1)) for n, _ in text_params if (m := layer_re.search(n))}
    if not depths:
        raise RuntimeError("Không dò được chỉ số lớp trong tên tham số nhánh văn bản")
    n_layers = max(depths) + 1
    if freeze_layers > n_layers:
        raise RuntimeError(
            f"freeze_layers = {freeze_layers} nhưng XLM-R chỉ có {n_layers} lớp"
        )

    groups: Dict[str, list] = {"encoder": [], "projection": []}
    frozen = 0
    for name, param in text_params:
        match = layer_re.search(name)
        depth = int(match.group(1)) if match else None
        is_embedding = "embeddings" in name and depth is None
        if is_embedding or (depth is not None and depth < freeze_layers):
            param.requires_grad_(False)
            frozen += 1
        elif depth is None:
            groups["projection"].append(param)  # lớp chiếu văn bản, LayerNorm cuối
        else:
            groups["encoder"].append(param)

    for name, param in model.named_parameters():
        if not name.startswith("text") and name != "logit_scale":
            param.requires_grad_(False)  # toàn bộ nhánh ảnh: khóa (LiT)

    print(f"XLM-R {n_layers} lớp | khóa {freeze_layers} lớp đầu + embedding "
          f"({frozen} tensor) | mở {len(groups['encoder'])} tensor encoder, "
          f"{len(groups['projection'])} tensor chiếu")
    if not groups["encoder"] and not groups["projection"]:
        raise RuntimeError("Không còn tham số nào để train: kiểm tra lại freeze_layers")
    return groups


@torch.no_grad()
def evaluate_split(model, tokenizer, split_data, feat_roots, split, device, batch_size) -> dict:
    image_ids, captions, txt2img = split_data
    image_emb, _ = load_image_embeddings(feat_roots, split.rsplit("_", 1)[0], image_ids)
    model.eval()
    text_emb = encode_texts(model, tokenizer, captions, device, batch_size)
    sim = (text_emb @ l2_normalize(image_emb).T).numpy()
    model.train()
    return retrieval_metrics(sim, np.asarray(txt2img))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = args.seed if args.seed is not None else cfg.get("seed", 1)
    set_seed(seed)
    tcfg, ocfg, paths = cfg["train"], cfg["optim"], cfg["paths"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(tcfg.get("amp")) and device.type == "cuda"

    run_dir = Path(paths["run_root"]) / f"{cfg['name']}_s{seed}"
    (run_dir / "results").mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")

    ann_dir = Path(paths["data_root"]) / "annotations"
    train_split, val_split = cfg["data"]["train"], cfg["data"]["val"]
    train_ids, train_caps, train_t2i = load_split(ann_dir / f"{train_split}.json")
    val_data = load_split(ann_dir / f"{val_split}.json")
    per_image = group_captions(train_caps, train_t2i, len(train_ids))
    print(f"train {len(train_ids)} ảnh / {len(train_caps)} câu · val {len(val_data[0])} ảnh")

    image_emb, _ = load_image_embeddings(paths["feat_root"], train_split.rsplit("_", 1)[0], train_ids)
    image_emb = l2_normalize(image_emb).to(device)  # nhánh ảnh khóa -> tính một lần

    model, tokenizer = load_clip(device)
    model.train()
    groups = split_text_parameters(model, tcfg.get("freeze_layers", 6))
    # Trọng số pretrained mang sẵn logit_scale = ln(100), đúng bằng trần clamp, nên nếu
    # để nguyên thì temperature chỉ giảm được chứ không học hai chiều. HUONG_DAN_C yêu
    # cầu khởi tạo lại ở log(1/0,07) = 2,659 (temperature 0,07 như CLIP gốc).
    logit_scale = model.logit_scale
    with torch.no_grad():
        logit_scale.fill_(float(np.log(1 / 0.07)))
    logit_scale.requires_grad_(True)
    print(f"logit_scale khởi tạo = {float(logit_scale):.4f} (temperature "
          f"{1 / float(logit_scale.exp()):.3f}), trần {MAX_LOGIT_SCALE:.4f}")

    opt = torch.optim.AdamW(
        [
            {"params": groups["encoder"], "lr": ocfg["lr_encoder"]},
            {"params": groups["projection"], "lr": ocfg["lr_projection"]},
            {"params": [logit_scale], "lr": ocfg["lr_projection"], "weight_decay": 0.0},
        ],
        weight_decay=ocfg.get("weight_decay", 0.1),
    )

    batch_size, epochs = tcfg["batch_size"], tcfg["max_epochs"]
    steps_per_epoch = max(1, len(train_ids) // batch_size)
    total_steps = steps_per_epoch * epochs
    warmup = max(1, ocfg.get("warmup_steps", 100))
    sched = LambdaLR(opt, lambda s: (s + 1) / warmup if s < warmup
                     else max(0.0, (total_steps - s) / max(1, total_steps - warmup)))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    tieu_chi = tcfg.get("select_by", "t2i")   # xem docstring của diem_chon()
    diem_chon({k: 0.0 for k in ("t2i_r1", "t2i_r5", "t2i_r10",
                                "i2t_r1", "i2t_r5", "i2t_r10", "mean")}, tieu_chi)
    print(f"Chọn checkpoint theo: {tieu_chi}")
    best, step, history = -1.0, 0, []
    for epoch in range(epochs):
        order = list(range(len(train_ids)))
        random.shuffle(order)
        t0 = time.time()
        for start in range(0, steps_per_epoch * batch_size, batch_size):
            rows = order[start : start + batch_size]
            # Mỗi ảnh trong batch là một ảnh khác nhau, lấy ngẫu nhiên 1 câu của nó
            texts = [random.choice(per_image[r]) for r in rows]
            tokens = tokenizer(texts).to(device)

            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                text_emb = model.encode_text(tokens)
            loss = info_nce(text_emb.float(), image_emb[rows], logit_scale)

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            with torch.no_grad():
                logit_scale.clamp_(max=MAX_LOGIT_SCALE)
            step += 1
            if step % 20 == 0:
                print(f"  epoch {epoch} step {step}: loss {loss.item():.4f} "
                      f"| temp {1 / logit_scale.exp().item():.4f}")

        metrics = evaluate_split(model, tokenizer, val_data, paths["feat_root"], val_split,
                                 device, tcfg.get("eval_batch_size", 256))
        diem = diem_chon(metrics, tieu_chi)
        # Ghi cả điểm chọn và tên tiêu chí vào log: nếu không, nhìn log.jsonl sẽ không biết
        # checkpoint được chọn theo gì, mà `mean` và `t2i` có thể chọn hai epoch khác nhau.
        history.append({"epoch": epoch + 1, "select_by": tieu_chi, "diem_chon": diem,
                        **metrics})
        print(f"epoch {epoch + 1}: {tieu_chi} R@K val {diem:.2f} "
              f"(tốt nhất {max(best, diem):.2f}) · mean cả hai chiều {metrics['mean']:.2f}"
              f" | {time.time() - t0:.0f}s")
        if diem > best:
            best = diem
            torch.save({"text_state": {k: v for k, v in model.state_dict().items()
                                       if k.startswith("text") or k == "logit_scale"},
                        "config": cfg, "epoch": epoch + 1, "select_by": tieu_chi,
                        "diem_chon": diem, "val_metrics": metrics},
                       run_dir / "best.pt")
    (run_dir / "log.jsonl").write_text(
        "\n".join(json.dumps(h, ensure_ascii=False) for h in history), encoding="utf-8")
    print(f"[V] {tieu_chi} R@K val tốt nhất = {best:.2f} · {run_dir}")

    # Chấm các tập test và ghi đúng định dạng mà `src.models.retrieval` (R1) dùng, để
    # `scripts/make_tables.py` gộp R1/R2/R3 vào cùng một bảng RQ5. Không có bước này thì
    # R2 chỉ có số val, nên không so được với R1 và R3.
    test_splits = cfg["data"].get("test") or []
    if test_splits:
        # Dùng checkpoint TỐT NHẤT theo val, không phải trạng thái cuối vòng train.
        ck = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
        ket_qua = model.load_state_dict(ck["text_state"], strict=False)
        # strict=False là cần: checkpoint chỉ chứa nhánh văn bản, nhánh ảnh bị khóa nên
        # không được lưu. Nhưng khóa LẠ thì phải báo, không được bỏ qua im lặng.
        assert not ket_qua.unexpected_keys, f"checkpoint có khóa lạ: {ket_qua.unexpected_keys[:3]}"
        model.eval()
        for split in test_splits:
            du_lieu = load_split(ann_dir / f"{split}.json")
            metrics = evaluate_split(model, tokenizer, du_lieu, paths["feat_root"], split,
                                     device, tcfg.get("eval_batch_size", 256))
            payload = {"run": cfg["name"], "split": split,
                       "model": f"LiT text-tower, epoch {ck['epoch']}",
                       "n_images": len(du_lieu[0]), "n_captions": len(du_lieu[1]),
                       "metrics": metrics}
            out_file = run_dir / "results" / f"{split}.json"
            out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                encoding="utf-8")
            print(f"[V] {out_file} · mean R@K {metrics['mean']:.2f}")


if __name__ == "__main__":
    main()
