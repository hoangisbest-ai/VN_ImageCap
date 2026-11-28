import argparse
import json
import unicodedata
from pathlib import Path
from typing import Dict

def clean_raw_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    return " ".join(unicodedata.normalize("NFC", text).split())

def _find_split_file(ov_dir: Path, split: str) -> Path | None:
    patterns = [f"*{split}*.json"]
    if split == "val":
        patterns.append("*dev*.json")
    for pat in patterns:
        matches = sorted(ov_dir.glob(pat))
        if matches:
            return matches[0]
    return None

def process_openviic(raw_dir: Path, out_dir: Path) -> Dict[str, Dict[str, int]]:
    stats = {}
    for split in ["train", "val", "test"]:
        ann_file = _find_split_file(raw_dir, split)
        if not ann_file:
            continue
        with open(ann_file, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        images = []
        annotations = []

        if isinstance(raw_data, dict) and "images" not in raw_data:
            ann_id = 0
            for fname, entry in raw_data.items():
                stem_id = Path(fname).stem
                images.append({"id": stem_id, "file_name": fname})
                caps = entry.get("captions", []) if isinstance(entry, dict) else []
                for cap_text in caps:
                    cap = clean_raw_text(cap_text)
                    if cap:
                        annotations.append({"id": ann_id, "image_id": stem_id, "caption": cap})
                        ann_id += 1
        else:
            for img in raw_data.get("images", []):
                fn = img.get("file_name", f"{Path(str(img.get('id', ''))).stem}.jpg")
                stem_id = Path(str(img.get("id", fn))).stem
                images.append({"id": stem_id, "file_name": fn})
            for idx, ann in enumerate(raw_data.get("annotations", [])):
                cap = clean_raw_text(ann.get("caption", ""))
                if cap:
                    stem_id = Path(str(ann.get("image_id", ""))).stem
                    annotations.append({"id": ann.get("id", idx), "image_id": stem_id, "caption": cap})

        with open(out_dir / f"openviic_{split}.json", "w", encoding="utf-8") as f:
            json.dump({"images": images, "annotations": annotations}, f, ensure_ascii=False, indent=2)
        stats[f"openviic_{split}"] = {"images": len(images), "captions": len(annotations)}
    return stats

def process_xm3600(captions_file: Path, out_dir: Path) -> Dict[str, Dict[str, int]]:
    images, annotations, seen_imgs = [], [], set()
    ann_id = 0

    with open(captions_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            # image_id là image/key
            img_id = str(item.get("image/key", item.get("id", "")))
            if not img_id:
                continue

            vi_field = item.get("vi", {})
            vi_captions = vi_field.get("caption", []) if isinstance(vi_field, dict) else (vi_field if isinstance(vi_field, list) else [])

            if img_id not in seen_imgs:
                seen_imgs.add(img_id)
                images.append({"id": img_id, "file_name": f"{img_id}.jpg"})

            for cap_text in vi_captions:
                cleaned_cap = clean_raw_text(cap_text)
                if cleaned_cap:
                    annotations.append({"id": ann_id, "image_id": img_id, "caption": cleaned_cap})
                    ann_id += 1

    with open(out_dir / "xm3600_test.json", "w", encoding="utf-8") as f:
        json.dump({"images": images, "annotations": annotations}, f, ensure_ascii=False, indent=2)
    return {"xm3600_test": {"images": len(images), "captions": len(annotations)}}

def process_ktvic(ktvic_dir: Path, out_dir: Path) -> Dict[str, Dict[str, int]]:
    stats = {}
    for split_key in ["test", "train"]:
        candidates = list(ktvic_dir.glob(f"*{split_key}*.json"))
        if not candidates:
            continue
        with open(candidates[0], "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        id_to_stem = {}
        images = []
        for img in raw_data.get("images", []):
            raw_id = img["id"]
            filename = img.get("filename", img.get("file_name", f"{str(raw_id).zfill(11)}.jpg"))
            stem = Path(filename).stem
            id_to_stem[raw_id] = stem
            images.append({"id": stem, "file_name": filename})

        annotations = []
        for ann in raw_data.get("annotations", []):
            cap = clean_raw_text(ann.get("caption", ""))
            if cap:
                stem_id = id_to_stem.get(ann.get("image_id"), str(ann.get("image_id")))
                annotations.append({"id": ann.get("id"), "image_id": stem_id, "caption": cap})

        with open(out_dir / f"ktvic_{split_key}.json", "w", encoding="utf-8") as f:
            json.dump({"images": images, "annotations": annotations}, f, ensure_ascii=False, indent=2)
        stats[f"ktvic_{split_key}"] = {"images": len(images), "captions": len(annotations)}
    return stats

def process_cocovi(coco_dir: Path, out_dir: Path) -> Dict[str, Dict[str, int]]:
    stats = {}
    for split in ["train2017", "val2017"]:
        candidates = [c for c in coco_dir.glob(f"*{split}*.json") if "uitviic" not in c.name.lower()]
        if not candidates:
            continue
        sp_key = "train" if "train" in split else "val"
        with open(candidates[0], "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        # G1: image_id đổi sang chuỗi 12 chữ số
        images = [{"id": str(int(img["id"])).zfill(12), "file_name": f"{str(int(img['id'])).zfill(12)}.jpg"} for img in raw_data.get("images", [])]
        annotations = []
        for ann in raw_data.get("annotations", []):
            cap = clean_raw_text(ann.get("caption", ""))
            if cap:
                annotations.append({"id": ann.get("id"), "image_id": str(int(ann["image_id"])).zfill(12), "caption": cap})

        with open(out_dir / f"cocovi_{sp_key}.json", "w", encoding="utf-8") as f:
            json.dump({"images": images, "annotations": annotations}, f, ensure_ascii=False, indent=2)
        stats[f"cocovi_{sp_key}"] = {"images": len(images), "captions": len(annotations)}
    return stats

def process_uitviic(coco_dir: Path, out_dir: Path) -> Dict[str, Dict[str, int]]:
    stats = {}
    for split in ["test2017", "train2017", "val2017"]:
        candidates = list(coco_dir.glob(f"uitviic_captions_{split}.json"))
        if not candidates:
            continue
        sp_key = "test" if "test" in split else ("train" if "train" in split else "val")
        with open(candidates[0], "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        images = [{"id": str(int(img["id"])).zfill(12), "file_name": f"{str(int(img['id'])).zfill(12)}.jpg"} for img in raw_data.get("images", [])]
        annotations = []
        for ann in raw_data.get("annotations", []):
            cap = clean_raw_text(ann.get("caption", ""))
            if cap:
                annotations.append({"id": ann.get("id"), "image_id": str(int(ann["image_id"])).zfill(12), "caption": cap})

        with open(out_dir / f"uitviic_{sp_key}.json", "w", encoding="utf-8") as f:
            json.dump({"images": images, "annotations": annotations}, f, ensure_ascii=False, indent=2)
        stats[f"uitviic_{sp_key}"] = {"images": len(images), "captions": len(annotations)}
    return stats

def filter_by_splits(out_dir: Path, splits_dir: Path) -> Dict[str, Dict[str, int]]:
    filtered_stats = {}
    for ann_file in sorted(out_dir.glob("*.json")):
        split_file = splits_dir / f"{ann_file.stem}.txt"
        if not split_file.exists():
            continue
        with open(split_file, "r", encoding="utf-8") as f:
            valid_ids = {line.strip() for line in f if line.strip()}
        if not valid_ids:
            raise ValueError(f"File split rỗng (0 IDs): {split_file}. Hãy kiểm tra lại bước dedup_sscd trước khi lọc.")
        with open(ann_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        imgs = [img for img in data.get("images", []) if str(img.get("id", "")) in valid_ids]
        anns = [ann for ann in data.get("annotations", []) if str(ann.get("image_id", "")) in valid_ids]
        with open(ann_file, "w", encoding="utf-8") as f:
            json.dump({"images": imgs, "annotations": anns}, f, ensure_ascii=False, indent=2)
        filtered_stats[ann_file.stem] = {"images": len(imgs), "captions": len(anns)}
    return filtered_stats

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default="data/annotations")
    parser.add_argument("--splits-dir", type=str, default=None, help="Nếu truyền vào, lọc lại annotations theo data/splits/*.txt")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    search_dirs = [Path(args.raw_dir)] if args.raw_dir else [Path("test"), Path("data/raw"), Path("/kaggle/input/vicap-data")]
    all_stats = {}

    for s_dir in search_dirs:
        if not s_dir.exists():
            continue
        ov_candidates = list(s_dir.glob("**/uit-openviic-annotation-*.json")) + list(s_dir.glob("**/*openviic*.json"))
        if ov_candidates and "openviic_train" not in all_stats:
            all_stats.update(process_openviic(ov_candidates[0].parent, out_dir))

        xm = list(s_dir.glob("**/captions.jsonl")) + list(s_dir.glob("*caption*.jsonl"))
        if xm and "xm3600_test" not in all_stats:
            all_stats.update(process_xm3600(xm[0], out_dir))

        kt = list(s_dir.glob("**/ktvic_dataset")) + list(s_dir.glob("**/ktvic"))
        target_kt = kt[0] if kt else s_dir
        if list(target_kt.glob("*test_data*.json")):
            all_stats.update(process_ktvic(target_kt, out_dir))

        coco = list(s_dir.glob("**/COCO")) + list(s_dir.glob("**/cocovi"))
        target_coco = coco[0] if coco else s_dir
        if list(target_coco.glob("*captions_*2017_trans*.json")):
            all_stats.update(process_cocovi(target_coco, out_dir))
        if list(target_coco.glob("uitviic_captions_*.json")):
            all_stats.update(process_uitviic(target_coco, out_dir))

    if args.splits_dir and Path(args.splits_dir).exists():
        all_stats.update(filter_by_splits(out_dir, Path(args.splits_dir)))

    for key, val in all_stats.items():
        print(f"{key:<18}: {val['images']:,} ảnh | {val['captions']:,} câu")

if __name__ == "__main__":
    main()
