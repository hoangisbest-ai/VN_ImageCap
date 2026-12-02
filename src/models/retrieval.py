"""Tìm ảnh bằng câu tiếng Việt — R1 zero-shot và InfoNCE cho R2 (mảng C).

R1: OpenCLIP `xlm-roberta-base-ViT-B-32` (laion5b_s13b_b90k) — nhánh văn bản đa ngữ
nên mã hóa thẳng tiếng Việt, không cần dịch. Embedding ảnh lấy từ `pooled.npy` (G2),
chính là đầu ra của nhánh ảnh cùng model đó.

    python -m src.models.retrieval --split openviic_test \
        --data-root /kaggle/input/vicap-data --feat-root /kaggle/input/vicap-features \
        --out runs/R1/results/openviic_test.json

Phần toán (chuẩn hóa, ma trận tương đồng, InfoNCE) tách khỏi phần nạp model để test
được mà không phải tải 1GB trọng số.
"""
import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

CLIP_ARCH, CLIP_TAG = "xlm-roberta-base-ViT-B-32", "laion5b_s13b_b90k"


def l2_normalize(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x.float(), p=2, dim=-1)


def similarity(text_emb: torch.Tensor, image_emb: torch.Tensor) -> torch.Tensor:
    """[số câu, d] × [số ảnh, d] -> [số câu, số ảnh] đúng quy ước G8."""
    return l2_normalize(text_emb) @ l2_normalize(image_emb).T


def info_nce(
    text_emb: torch.Tensor, image_emb: torch.Tensor, logit_scale: torch.Tensor
) -> torch.Tensor:
    """InfoNCE đối xứng: mỗi batch có n ảnh khác nhau, cặp đúng nằm trên đường chéo.

    logits = exp(logit_scale) · t @ iᵀ; loss = (CE(logits) + CE(logitsᵀ)) / 2.
    """
    if text_emb.shape != image_emb.shape:
        raise ValueError(f"lệch shape: {tuple(text_emb.shape)} vs {tuple(image_emb.shape)}")
    logits = logit_scale.exp() * (l2_normalize(text_emb) @ l2_normalize(image_emb).T)
    target = torch.arange(logits.size(0), device=logits.device)
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2


def find_pooled(feat_roots: Sequence[str], dataset: str) -> Path:
    """Tìm <feat_root>/clip_b32/<dataset>.pooled.npy (G2)."""
    roots = [feat_roots] if isinstance(feat_roots, (str, Path)) else list(feat_roots)
    for root in roots:
        path = Path(root) / "clip_b32" / f"{dataset}.pooled.npy"
        if path.exists():
            return path
    raise FileNotFoundError(f"Không thấy clip_b32/{dataset}.pooled.npy trong {roots}")


def load_image_embeddings(
    feat_roots: Sequence[str], dataset: str, keep: Sequence[str]
) -> Tuple[torch.Tensor, List[str]]:
    """Trả (embedding [n, 512] theo đúng thứ tự `keep`, danh sách image_id)."""
    path = find_pooled(feat_roots, dataset)
    ids_file = path.parent / f"{dataset}.ids.json"  # dùng chung với <dataset>.npy (G2)
    with open(ids_file, encoding="utf-8") as f:
        row_of = {str(i): r for r, i in enumerate(json.load(f))}
    missing = [i for i in keep if i not in row_of]
    if missing:
        raise KeyError(f"{len(missing)} ảnh không có embedding, ví dụ {missing[:3]}")
    arr = np.load(path)
    rows = [row_of[i] for i in keep]
    return torch.from_numpy(np.asarray(arr[rows], dtype=np.float32)), list(keep)


def load_split(ann_path: Path) -> Tuple[List[str], List[str], List[int]]:
    """Trả (image_ids, captions, txt2img) — txt2img[i] là chỉ số ảnh đúng của câu i (G8)."""
    data = json.loads(Path(ann_path).read_text(encoding="utf-8"))
    image_ids = [str(im["id"]) for im in data["images"]]
    index_of = {i: k for k, i in enumerate(image_ids)}
    captions, txt2img = [], []
    for a in data["annotations"]:
        img = str(a["image_id"])
        if img in index_of and a.get("caption"):
            captions.append(a["caption"])
            txt2img.append(index_of[img])
    return image_ids, captions, txt2img


def load_clip(device: torch.device, pretrained: bool = True):
    """Trả (model, tokenizer) của OpenCLIP đa ngữ dùng cho R1/R2."""
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        CLIP_ARCH, pretrained=CLIP_TAG if pretrained else None
    )
    return model.eval().to(device), open_clip.get_tokenizer(CLIP_ARCH)


def load_r2(checkpoint, device, pretrained: bool = True):
    """Nạp CLIP rồi áp trọng số nhánh văn bản đã tinh chỉnh của R2.

    Đây là "hàm nạp model cho demo" bàn giao cho mảng A (HUONG_DAN_C ngày 12):
    checkpoint của R2 chỉ chứa nhánh văn bản + logit_scale, nhánh ảnh giữ nguyên
    trọng số gốc (LiT khóa nhánh ảnh) nên `missing_keys` toàn khóa `visual.*` là đúng.
    """
    model, tokenizer = load_clip(device, pretrained)
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    if "text_state" not in ckpt:
        raise ValueError(f"{checkpoint} không có 'text_state': đây có phải best.pt của R2 không?")
    result = model.load_state_dict(ckpt["text_state"], strict=False)
    if result.unexpected_keys:
        raise ValueError(f"Checkpoint có khóa lạ: {result.unexpected_keys[:5]}")
    return model.eval(), tokenizer


@torch.no_grad()
def encode_texts(model, tokenizer, texts: Sequence[str], device, batch_size: int = 256) -> torch.Tensor:
    """Mã hóa câu tiếng Việt thành [n, 512] đã chuẩn hóa L2."""
    out = []
    for start in range(0, len(texts), batch_size):
        tokens = tokenizer(list(texts[start : start + batch_size])).to(device)
        out.append(l2_normalize(model.encode_text(tokens)).cpu())
    return torch.cat(out) if out else torch.zeros(0, 512)


def main():
    ap = argparse.ArgumentParser(description="R1: tìm ảnh zero-shot bằng CLIP đa ngữ")
    ap.add_argument("--split", required=True, help="ví dụ openviic_test, xm3600_test")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--feat-root", nargs="+", required=True)
    ap.add_argument("--out", default=None, help="mặc định runs/R1/results/<split>.json")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    from src.eval.retrieval_metrics import retrieval_metrics

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ann = Path(args.data_root) / "annotations" / f"{args.split}.json"
    image_ids, captions, txt2img = load_split(ann)
    print(f"{args.split}: {len(image_ids)} ảnh, {len(captions)} câu")

    image_emb, _ = load_image_embeddings(args.feat_root, args.split.rsplit("_", 1)[0], image_ids)
    model, tokenizer = load_clip(device)
    text_emb = encode_texts(model, tokenizer, captions, device, args.batch_size)

    metrics = retrieval_metrics(similarity(text_emb, image_emb).numpy(), np.asarray(txt2img))

    out_file = Path(args.out or f"runs/R1/results/{args.split}.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {"run": "R1", "split": args.split, "model": f"{CLIP_ARCH}/{CLIP_TAG}",
               "n_images": len(image_ids), "n_captions": len(captions), "metrics": metrics}
    out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[V] {out_file}")
    for k, v in metrics.items():
        print(f"  {k:<8}: {v:.2f}")


if __name__ == "__main__":
    main()
