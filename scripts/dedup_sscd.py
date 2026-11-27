import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Set, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

VALID_IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

class ImageFolderDataset(Dataset):
    def __init__(self, image_dir: Path, image_ids: List[str] = None, transform=None):
        self.image_dir = image_dir
        self.transform = transform
        self.file_map: Dict[str, Path] = {}

        if image_dir.exists():
            with os.scandir(image_dir) as it:
                for entry in it:
                    if not entry.is_file():
                        continue
                    ext = os.path.splitext(entry.name)[1].lower()
                    if ext in VALID_IMG_EXTS:
                        stem = os.path.splitext(entry.name)[0]
                        if stem not in self.file_map:
                            self.file_map[stem] = Path(entry.path)

        if image_ids is not None:
            self.image_ids = [i for i in image_ids if i in self.file_map]
            print(f"[Dataset] {image_dir}: khớp {len(self.image_ids):,}/{len(image_ids):,} ảnh")
        else:
            self.image_ids = sorted(self.file_map.keys())
            print(f"[Dataset] {image_dir}: tìm thấy {len(self.image_ids):,} ảnh")

        if not self.image_ids:
            raise FileNotFoundError(f"Không tìm thấy ảnh nào khớp trong thư mục: {image_dir}")

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        img_path = self.file_map.get(img_id)
        try:
            img = Image.open(img_path).convert("RGB") if (img_path and img_path.exists()) else Image.new("RGB", (288, 288), (0, 0, 0))
        except Exception:
            img = Image.new("RGB", (288, 288), (0, 0, 0))

        if self.transform:
            img = self.transform(img)
        return img, img_id

def get_sscd_transform(no_crop: bool = False):
    if no_crop:
        return transforms.Compose([
            transforms.Resize((288, 288), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Resize(288, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(288),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

@torch.no_grad()
def extract_sscd_descriptors(
    model: torch.jit.ScriptModule,
    dataset: Dataset,
    batch_size: int = 128,
    num_workers: int = 4,
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
) -> Tuple[torch.Tensor, List[str]]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    all_descriptors, all_ids = [], []

    for imgs, ids in tqdm(loader, desc="Trích xuất đặc trưng SSCD"):
        imgs = imgs.to(device)
        desc = F.normalize(model(imgs), p=2, dim=-1)
        all_descriptors.append(desc.cpu())
        all_ids.extend(ids)

    return torch.cat(all_descriptors, dim=0), all_ids

def compute_similarity_chunks(
    desc_a: torch.Tensor,
    desc_b: torch.Tensor,
    threshold: float = 0.8,
    chunk_size: int = 2048,
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
) -> Tuple[List[Tuple[int, int, float]], List[Tuple[int, int, float]]]:
    matches, borderline = [], []
    desc_b_dev = desc_b.to(device)
    n_a = desc_a.size(0)

    for i in range(0, n_a, chunk_size):
        a_chunk = desc_a[i : i + chunk_size].to(device)
        sim = torch.mm(a_chunk, desc_b_dev.t())

        match_mask = sim >= threshold
        if match_mask.any():
            r_idx, c_idx = torch.where(match_mask)
            for r, c, s in zip(r_idx.cpu().numpy(), c_idx.cpu().numpy(), sim[r_idx, c_idx].cpu().numpy()):
                matches.append((i + int(r), int(c), float(s)))

        border_mask = (sim >= 0.75) & (sim < threshold)
        if border_mask.any():
            r_idx, c_idx = torch.where(border_mask)
            for r, c, s in zip(r_idx.cpu().numpy(), c_idx.cpu().numpy(), sim[r_idx, c_idx].cpu().numpy()):
                borderline.append((i + int(r), int(c), float(s)))

    return matches, borderline

def load_dataset_ids(data_root: Path, dataset_name: str, split_name: str) -> List[str]:
    ann_path = data_root / "annotations" / f"{dataset_name}_{split_name}.json"
    if not ann_path.exists():
        return []
    with open(ann_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return sorted(list({str(img["id"]) for img in data.get("images", [])}))

def _find_subdir_shallow(base: Path, target_check, max_depth: int = 4) -> Path | None:
    if not base.exists():
        return None
    skip_dirs = {"images", "train2017", "val2017", "test2017", "annotations"}
    queue = [(base, 0)]
    while queue:
        cur, depth = queue.pop(0)
        res = target_check(cur)
        if res is not None:
            return res
        if depth >= max_depth:
            continue
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    if entry.is_dir() and entry.name not in skip_dirs:
                        queue.append((Path(entry.path), depth + 1))
        except OSError:
            pass
    return None

def resolve_data_root(raw_root: Path) -> Path:
    if (raw_root / "annotations").exists():
        return raw_root
    if (raw_root / "vicap-data" / "annotations").exists():
        return raw_root / "vicap-data"
    check_fn = lambda d: d if (d / "annotations" / "openviic_train.json").exists() else None
    found = _find_subdir_shallow(raw_root, check_fn, max_depth=3) or _find_subdir_shallow(Path("/kaggle/input"), check_fn, max_depth=4)
    if found is not None:
        return found
    available = [str(p) for p in Path("/kaggle/input").glob("*/*")] if Path("/kaggle/input").exists() else []
    raise FileNotFoundError(
        f"Không tìm thấy thư mục 'annotations/' trong '{raw_root}'. "
        f"Thư mục đang có trong /kaggle/input: {available}"
    )

def resolve_coco_dir(coco_arg: str | None, data_root: Path) -> Path | None:
    candidates = [
        Path(coco_arg) if coco_arg else None,
        Path("/kaggle/input/coco-2017-dataset/coco2017/train2017"),
        Path("/kaggle/input/coco2017/train2017"),
        Path("/kaggle/input/datasets/awsaf49/coco-2017-dataset/coco2017/train2017"),
        Path("/kaggle/input/notebooks/derekxue/coco-2017-dataset/coco2017/train2017"),
        Path("/kaggle/input/notebooks/derekxue/coco-2017-dataset/train2017"),
        data_root / "images" / "cocovi",
    ]
    found = next((p for p in candidates if p and p.exists()), None)
    if found is not None:
        return found
    return _find_subdir_shallow(Path("/kaggle/input"), lambda d: d if d.name == "train2017" else None, max_depth=5)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="/kaggle/input/vicap-data")
    parser.add_argument("--coco-img-dir", type=str, default=None, help="Thư mục ảnh COCO train2017 (mặc định tự tìm trên Kaggle hoặc data-root/images/cocovi)")
    parser.add_argument("--model-path", type=str, default="sscd_disc_mixup.torchscript.pt")
    parser.add_argument("--output-dir", type=str, default="data/splits")
    parser.add_argument("--report-path", type=str, default="docs/dedup_report.md")
    parser.add_argument("--cache-dir", type=str, default="cache/sscd_features")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=0.8)
    args = parser.parse_args()

    data_root = resolve_data_root(Path(args.data_root))
    print(f"[*] Sử dụng data_root: {data_root}")
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = Path(args.model_path)
    if not model_path.exists() and Path("SSCD/sscd_disc_mixup.torchscript.pt").exists():
        model_path = Path("SSCD/sscd_disc_mixup.torchscript.pt")
    if not model_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file model SSCD: {args.model_path}")

    model = torch.jit.load(str(model_path), map_location=device)
    model.eval()
    transform = get_sscd_transform()

    target_splits = [
        ("openviic", "train"), ("openviic", "val"), ("openviic", "test"),
        ("ktvic", "test"), ("uitviic", "test"), ("xm3600", "test"),
        ("cocovi", "train"),
    ]

    descriptors: Dict[str, torch.Tensor] = {}
    id_lists: Dict[str, List[str]] = {}

    for ds, sp in target_splits:
        key = f"{ds}_{sp}"
        cache_file = cache_dir / f"{key}_sscd.pt"
        if cache_file.exists():
            cached = torch.load(cache_file, map_location="cpu")
            descriptors[key] = cached["desc"]
            id_lists[key] = cached["ids"]
        else:
            img_ids = load_dataset_ids(data_root, ds, sp)
            if not img_ids:
                raise FileNotFoundError(f"Không tìm thấy annotation hoặc ảnh cho '{key}' tại {data_root / 'annotations'}")
            if ds == "cocovi":
                img_dir = resolve_coco_dir(args.coco_img_dir, data_root)
                if img_dir is None:
                    raise FileNotFoundError(
                        "Không tìm thấy thư mục ảnh COCO train2017 trên Kaggle! "
                        "Hãy Add Input bộ COCO 2017 vào Kaggle Notebook hoặc truyền --coco-img-dir đúng đường dẫn."
                    )
                print(f"[*] Sử dụng ảnh COCO train2017 tại: {img_dir}")
            else:
                img_dir = data_root / "images" / ds
            dataset = ImageFolderDataset(img_dir, img_ids, transform=transform)
            desc, ids = extract_sscd_descriptors(model, dataset, batch_size=args.batch_size, num_workers=args.num_workers, device=device)
            descriptors[key] = desc
            id_lists[key] = ids
            torch.save({"desc": desc, "ids": ids}, cache_file)

    # Loại ảnh UIT-ViIC khỏi COCO train theo ID
    uitviic_ids = set(id_lists.get("uitviic_test", []))
    for f_uit in (data_root / "annotations").glob("uitviic_*.json"):
        with open(f_uit, "r", encoding="utf-8") as f:
            uitviic_ids.update({str(x["id"]) for x in json.load(f).get("images", [])})

    coco_train_ids_initial = id_lists.get("cocovi_train", [])
    coco_train_dropped_by_id = {i for i in coco_train_ids_initial if i in uitviic_ids}

    dropped_openviic_train: Set[str] = set()
    dropped_coco_train: Set[str] = set(coco_train_dropped_by_id)
    dropped_ktvic_test: Set[str] = set()
    dropped_uitviic_test: Set[str] = set()
    all_borderline_pairs = []
    comparison_stats = []

    # So OpenViIC train với các tập val/test
    if "openviic_train" in descriptors:
        desc_ov_train = descriptors["openviic_train"]
        ids_ov_train = id_lists["openviic_train"]
        for target_key in ["openviic_val", "openviic_test", "ktvic_test", "uitviic_test", "xm3600_test"]:
            if target_key not in descriptors:
                continue
            matches, border = compute_similarity_chunks(desc_ov_train, descriptors[target_key], threshold=args.threshold, device=device)
            for r, c, s in border:
                all_borderline_pairs.append((f"openviic_train:{ids_ov_train[r]}", f"{target_key}:{id_lists[target_key][c]}", s))

            dups_ov_train = {ids_ov_train[r] for r, c, s in matches}
            dropped_openviic_train.update(dups_ov_train)

            dups_target = {id_lists[target_key][c] for r, c, s in matches}
            if target_key == "ktvic_test":
                dropped_ktvic_test.update(dups_target)
            elif target_key == "uitviic_test":
                dropped_uitviic_test.update(dups_target)

            comparison_stats.append({"pair": f"openviic_train vs {target_key}", "train_dups": len(dups_ov_train), "target_dups": len(dups_target)})

    # So COCO train với các tập test
    if "cocovi_train" in descriptors:
        desc_coco = descriptors["cocovi_train"]
        ids_coco = id_lists["cocovi_train"]
        for target_key in ["openviic_val", "openviic_test", "ktvic_test", "xm3600_test"]:
            if target_key not in descriptors:
                continue
            matches, border = compute_similarity_chunks(desc_coco, descriptors[target_key], threshold=args.threshold, device=device)
            for r, c, s in border:
                all_borderline_pairs.append((f"cocovi_train:{ids_coco[r]}", f"{target_key}:{id_lists[target_key][c]}", s))

            dups_coco = {ids_coco[r] for r, c, s in matches}
            dropped_coco_train.update(dups_coco)

            dups_target = {id_lists[target_key][c] for r, c, s in matches}
            if target_key == "ktvic_test":
                dropped_ktvic_test.update(dups_target)

            comparison_stats.append({"pair": f"cocovi_train vs {target_key}", "train_dups": len(dups_coco), "target_dups": len(dups_target)})

    # Ghi split sạch
    final_splits = {
        "openviic_train": [i for i in id_lists.get("openviic_train", []) if i not in dropped_openviic_train],
        "openviic_val": id_lists.get("openviic_val", []),
        "openviic_test": id_lists.get("openviic_test", []),
        "ktvic_test": [i for i in id_lists.get("ktvic_test", []) if i not in dropped_ktvic_test],
        "uitviic_test": [i for i in id_lists.get("uitviic_test", []) if i not in dropped_uitviic_test],
        "xm3600_test": id_lists.get("xm3600_test", []),
    }
    if "cocovi_train" in id_lists:
        final_splits["cocovi_train"] = [i for i in id_lists["cocovi_train"] if i not in dropped_coco_train]

    for sp_name, sp_ids in final_splits.items():
        with open(out_dir / f"{sp_name}.txt", "w", encoding="utf-8") as f:
            for item in sp_ids:
                f.write(f"{item}\n")

    # Báo cáo lọc trùng
    report_path = Path(args.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    ktvic_initial = len(id_lists.get("ktvic_test", []))
    ktvic_rem = len(final_splits["ktvic_test"])
    ktvic_dropped = len(dropped_ktvic_test)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Báo cáo lọc trùng SSCD\n\n")
        f.write("| Cặp đối sánh | Trùng ở Train | Trùng ở Target |\n|---|---|---|\n")
        for stat in comparison_stats:
            f.write(f"| `{stat['pair']}` | {stat['train_dups']} | {stat['target_dups']} |\n")

        f.write("\n## Thống kê sau lọc\n\n| Tập | Ban đầu | Bị loại | Còn lại |\n|---|---|---|---|\n")
        for sp_name, sp_ids in final_splits.items():
            init_cnt = len(id_lists.get(sp_name, []))
            rem_cnt = len(sp_ids)
            f.write(f"| `{sp_name}` | {init_cnt} | {init_cnt - rem_cnt} | {rem_cnt} |\n")

        f.write(f"\n## Đối chiếu KTVIC Test (ViCLIP-OT)\n- Ban đầu: {ktvic_initial} | Bị loại: {ktvic_dropped} | Còn lại: {ktvic_rem} (mốc tham chiếu ViCLIP-OT: ~157 ảnh sạch / 401 trùng trên 558).\n")
        f.write("\n## 20 cặp cận biên (Cosine 0.75 - 0.85)\n\n| STT | Ảnh A | Ảnh B | Cosine |\n|---|---|---|---|\n")
        for idx, (img_a, img_b, score) in enumerate(all_borderline_pairs[:20], 1):
            f.write(f"| {idx} | `{img_a}` | `{img_b}` | {score:.4f} |\n")

if __name__ == "__main__":
    main()
