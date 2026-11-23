import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.tokenizers.normalize import normalize

def clean_uitviic_annotations(data: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, int]]:
    annotations = data.get("annotations", [])
    images = data.get("images", [])

    total_initial = len(annotations)
    removed_short = 0
    removed_duplicate = 0

    seen_per_image: Dict[str, Set[str]] = defaultdict(set)
    valid_annotations: List[Dict[str, Any]] = []

    for ann in annotations:
        raw_caption = ann.get("caption", "")
        img_id = str(ann.get("image_id", ""))

        norm_cap = normalize(raw_caption)
        syllables = norm_cap.split()

        # Lọc câu < 3 âm tiết
        if len(syllables) < 3:
            removed_short += 1
            continue

        # Lọc câu trùng lặp trong cùng ảnh
        if norm_cap in seen_per_image[img_id]:
            removed_duplicate += 1
            continue

        seen_per_image[img_id].add(norm_cap)
        valid_annotations.append(ann)

    valid_image_ids = set(seen_per_image.keys())
    valid_images = [img for img in images if str(img.get("id", "")) in valid_image_ids]

    stats = {
        "total_initial": total_initial,
        "removed_short": removed_short,
        "removed_duplicate": removed_duplicate,
        "total_remaining": len(valid_annotations),
        "images_initial": len(images),
        "images_remaining": len(valid_images),
    }

    return {"images": valid_images, "annotations": valid_annotations}, stats

def process_file(input_path: Path, output_path: Path) -> Dict[str, int]:
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    cleaned_data, stats = clean_uitviic_annotations(data)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(cleaned_data, f, ensure_ascii=False, indent=2)

    print(f"[{input_path.stem}] Ban đầu: {stats['total_initial']:,} | Bỏ ngắn: {stats['removed_short']} | Bỏ trùng: {stats['removed_duplicate']} | Còn lại: {stats['total_remaining']:,} ({stats['images_remaining']:,} ảnh)")
    return stats

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-json", type=str, default=None)
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--data-root", type=str, default=None)
    args = parser.parse_args()

    if args.input_json and args.output_json:
        process_file(Path(args.input_json), Path(args.output_json))
    elif args.data_root:
        ann_dir = Path(args.data_root) / "annotations"
        for file in ann_dir.glob("uitviic_*.json"):
            process_file(file, file)

if __name__ == "__main__":
    main()
