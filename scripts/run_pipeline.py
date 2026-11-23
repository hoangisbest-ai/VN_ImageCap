import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

def run_step(desc: str, cmd: list[str]):
    print(f"\n==================================================")
    print(f"[*] {desc}")
    print(f"==================================================")
    res = subprocess.run(cmd, text=True)
    if res.returncode != 0:
        print(f"[X] Thất bại ở bước: {desc}")
        sys.exit(res.returncode)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean", action="store_true", help="Xóa thư mục data và artifacts cũ trước khi chạy")
    parser.add_argument("--raw-dir", type=str, default="test")
    args = parser.parse_args()

    if args.clean:
        print("[*] Đang xóa toàn bộ dữ liệu và artifacts sinh ra từ lần chạy trước...")
        for target in [Path("data"), Path("artifacts"), Path("docs/data_stats.md")]:
            if target.is_dir():
                shutil.rmtree(target)
            elif target.is_file():
                target.unlink()
        print("[V] Đã dọn dẹp sạch sẽ!")

    print("BẮT ĐẦU CHẠY TOÀN BỘ PIPELINE DỮ LIỆU & ĐÁNH GIÁ")

    # 1. Chuẩn hóa dữ liệu thô về định dạng G1
    run_step("1. Chuẩn hóa dữ liệu thô (prepare_data)", [
        sys.executable, "scripts/prepare_data.py", "--raw-dir", args.raw_dir, "--out-dir", "data/annotations"
    ])

    # 2. Làm sạch chú thích UIT-ViIC
    run_step("2. Làm sạch UIT-ViIC (clean_uitviic)", [
        sys.executable, "scripts/clean_uitviic.py", "--data-root", "data"
    ])

    # 3. Xuất danh sách split text files
    print(f"\n==================================================")
    print(f"[*] 3. Xuất danh sách split ra data/splits/")
    print(f"==================================================")
    import json
    out_dir = Path("data/splits")
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in Path("data/annotations").glob("*.json"):
        with open(p, "r", encoding="utf-8") as f:
            d = json.load(f)
        ids = sorted(list({str(img["id"]) for img in d.get("images", [])}))
        with open(out_dir / f"{p.stem}.txt", "w", encoding="utf-8") as f:
            for item in ids:
                f.write(f"{item}\n")
        print(f"  + {p.stem:<18}: {len(ids):,} ảnh -> data/splits/{p.stem}.txt")

    # 4. Xây dựng vocabulary âm tiết
    run_step("4. Xây dựng bộ từ điển âm tiết (build)", [
        sys.executable, "-m", "src.tokenizers.build", "--kind", "syllable", "--train", "cocovi_train", "--min-freq", "5", "--out", "artifacts/tok_syllable.json"
    ])

    # 5. Phân tích thống kê & xuất báo cáo docs/data_stats.md
    run_step("5. Phân tích thống kê dữ liệu (caption_stats)", [
        sys.executable, "scripts/caption_stats.py", "--annotations-dir", "data/annotations", "--splits-dir", "data/splits", "--output-report", "docs/data_stats.md"
    ])

    # 6. Chạy bộ unit tests kiểm thử chất lượng
    run_step("6. Chạy unit tests", [
        sys.executable, "tests/test_normalize.py"
    ])
    run_step("6.1 Chạy test tokenizer", [
        sys.executable, "tests/test_tokenizers.py"
    ])
    run_step("6.2 Chạy test metric caption", [
        sys.executable, "tests/test_caption_metrics.py"
    ])

    print("\n[V] HOÀN TẤT TOÀN BỘ QUY TRÌNH! TẤT CẢ DỮ LIỆU & BÁO CÁO ĐÃ SẴN SÀNG.")

if __name__ == "__main__":
    main()
