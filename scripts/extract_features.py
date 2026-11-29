"""Trích đặc trưng ảnh theo G2 (HUONG_DAN_B ngày 1).

python scripts/extract_features.py --encoder resnet50 --dataset ktvic --image-dir <thư mục ảnh> --out <feat_root>

Ghi <out>/<encoder>/<dataset>.npy (fp16 [N, T, D]) kèm <dataset>.ids.json;
clip_b32 có thêm <dataset>.pooled.npy [N, 512]. Chạy lại sẽ bỏ qua phần đã xong.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

IMG_EXT = {".jpg", ".jpeg", ".png"}
SPECS = {"resnet50": (49, 2048), "clip_b32": (50, 768), "clip_b16": (197, 768)}


class ImageListDataset(Dataset):
    def __init__(self, files, transform):
        self.files, self.transform = files, transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        try:
            with Image.open(self.files[i]) as im:
                return self.transform(im.convert("RGB")), True
        except Exception:
            # Ảnh hỏng: trả ảnh đen cho đủ batch, hàng đặc trưng sẽ được ghi 0
            return self.transform(Image.new("RGB", (224, 224))), False


def build_encoder(name: str, device: torch.device, pretrained: bool = True):
    """Trả (transform, fn) với fn(x) -> (tokens [B, T, D], pooled [B, 512] hoặc None)."""
    if name == "resnet50":
        from torchvision.models import ResNet50_Weights, resnet50

        weights = ResNet50_Weights.IMAGENET1K_V2
        model = resnet50(weights=weights if pretrained else None)
        body = torch.nn.Sequential(*list(model.children())[:-2]).eval().to(device)  # bỏ avgpool, fc

        def fn(x):
            return body(x).flatten(2).transpose(1, 2), None  # [B, 2048, 7, 7] -> [B, 49, 2048]

        return weights.transforms(), fn

    import open_clip

    arch, tag = {
        "clip_b32": ("xlm-roberta-base-ViT-B-32", "laion5b_s13b_b90k"),
        "clip_b16": ("ViT-B-16-quickgelu", "openai"),  # trọng số OpenAI train với QuickGELU
    }[name]
    model, _, preprocess = open_clip.create_model_and_transforms(arch, pretrained=tag if pretrained else None)
    model = model.eval().to(device)
    grabbed = {}
    model.visual.ln_post.register_forward_hook(lambda mod, inp, out: grabbed.__setitem__("x", out))

    def fn(x):
        pooled = model.encode_image(x)
        return grabbed["x"], (pooled if name == "clip_b32" else None)

    fn.model = model  # test dùng để kiểm tra ln_post[:, 0] @ proj ≈ pooled
    return preprocess, fn


def extract(encoder, dataset, image_dir, out, batch_size=None, num_workers=4, pretrained=True, device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    files = sorted(p for p in Path(image_dir).iterdir() if p.suffix.lower() in IMG_EXT)
    if not files:
        raise FileNotFoundError(f"Không có ảnh trong {image_dir}")
    ids = [p.stem for p in files]
    n_total = len(ids)
    T, D = SPECS[encoder]

    out_dir = Path(out) / encoder
    out_dir.mkdir(parents=True, exist_ok=True)
    npy = out_dir / f"{dataset}.npy"
    pooled_npy = out_dir / f"{dataset}.pooled.npy"
    ids_file = out_dir / f"{dataset}.ids.json"
    prog_file = out_dir / f"{dataset}.progress.json"
    fail_file = out_dir / f"{dataset}.failed.txt"

    done = 0
    if prog_file.exists() and ids_file.exists() and npy.exists():
        if json.loads(ids_file.read_text(encoding="utf-8")) == ids:
            done = json.loads(prog_file.read_text())["done"]
    if done >= n_total:
        print(f"[V] {npy} đã xong ({n_total} ảnh)")
        return npy

    mode = "r+" if done else "w+"
    feats = np.lib.format.open_memmap(npy, mode=mode, dtype=np.float16, shape=(n_total, T, D))
    pooled = None
    if encoder == "clip_b32":
        pooled = np.lib.format.open_memmap(pooled_npy, mode=mode, dtype=np.float16, shape=(n_total, 512))
    if not done:
        ids_file.write_text(json.dumps(ids), encoding="utf-8")
        fail_file.unlink(missing_ok=True)
    print(f"[*] {encoder}/{dataset}: {n_total} ảnh, bắt đầu từ {done}, device={device}")

    transform, fn = build_encoder(encoder, device, pretrained)
    loader = DataLoader(
        ImageListDataset(files[done:], transform),
        batch_size=batch_size or (64 if encoder == "clip_b16" else 128),
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    i, n_nan = done, 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
        for x, ok in loader:
            tokens, pool = fn(x.to(device, non_blocking=True))
            if tuple(tokens.shape[1:]) != (T, D):
                raise RuntimeError(f"Shape {tuple(tokens.shape)} khác G2 [{T}, {D}]")
            bad = ~ok.to(device)
            tokens = tokens.float().masked_fill(bad[:, None, None], 0)
            n_nan += int(torch.isnan(tokens).any(dim=(1, 2)).sum())
            n = x.size(0)
            feats[i : i + n] = tokens.cpu().numpy().astype(np.float16)
            if pooled is not None:
                pooled[i : i + n] = pool.float().masked_fill(bad[:, None], 0).cpu().numpy().astype(np.float16)
                pooled.flush()
            failed = [ids[i + k] for k in range(n) if not ok[k]]
            if failed:
                with open(fail_file, "a", encoding="utf-8") as f:
                    f.write("\n".join(failed) + "\n")
                print(f"[!] Ảnh không đọc được (ghi 0, báo mảng A): {failed}")
            i += n
            feats.flush()
            prog_file.write_text(json.dumps({"done": i}))
            print(f"  {i}/{n_total}", end="\r")
    print(f"\n[V] Xong {npy} shape={feats.shape}; số ảnh có NaN: {n_nan}")
    return npy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True, choices=list(SPECS))
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--image-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args()
    extract(args.encoder, args.dataset, args.image_dir, args.out, args.batch_size, args.num_workers)


if __name__ == "__main__":
    main()
