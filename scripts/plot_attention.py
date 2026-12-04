"""Vẽ bản đồ attention phủ lên ảnh (HUONG_DAN_B ngày 13-14; cross-attention: PLAN dòng 88).

Dùng được cho cả hai decoder: alpha của LSTM + attention, và cross-attention lớp cuối của
Transformer (đã trung bình theo head trong `TransformerDecoder.step`). Tên file mang tiền tố
`attn_lstm_` hoặc `attn_xattn_` theo `model.type` để hai bộ hình không trộn vào nhau.

python scripts/plot_attention.py --ckpt runs/E1_s1/best.pt --dataset ktvic --image-dir <thư mục ảnh> \
    --image-ids 000123 000456 [--feat-root <feat_root>] [--out report/figures]
Mỗi ảnh một hình report/figures/attn_lstm_<run>_<image_id>.png, mỗi từ một ô.
Ảnh được resize và center crop đúng như encoder lúc trích đặc trưng, nên lưới attention khớp vị trí.
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T

from src.data.caption_dataset import find_feature_file
from src.models import build_model
from src.tokenizers import load_tokenizer
from src.train import greedy_decode, greedy_fallback

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def display_transform(encoder: str):
    """Phần hình học (resize + center crop) của tiền xử lý encoder, bỏ ToTensor/Normalize."""
    if encoder == "resnet50":
        from torchvision.models import ResNet50_Weights

        t = ResNet50_Weights.IMAGENET1K_V2.transforms()  # không tải trọng số
        return T.Compose([T.Resize(t.resize_size, interpolation=t.interpolation), T.CenterCrop(t.crop_size)])
    # shortcut: tiền xử lý mặc định của open_clip cho ViT 224 (bicubic, cạnh ngắn 224, crop giữa); đổi nếu dùng model khác
    return T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224)])


def attention_grid(alpha: torch.Tensor) -> torch.Tensor:
    """α [L, T] -> [L, g, g]. T không chính phương mà T-1 chính phương thì bỏ token CLS ở đầu (CLIP)."""
    n = alpha.size(-1)
    if math.isqrt(n) ** 2 != n:
        if math.isqrt(n - 1) ** 2 != n - 1:
            raise ValueError(f"Không dựng được lưới vuông từ {n} vùng")
        alpha = alpha[:, 1:]
        n -= 1
    g = math.isqrt(n)
    return alpha.reshape(-1, g, g)


def upsample(grid: torch.Tensor, size: int) -> np.ndarray:
    """[L, g, g] -> [L, size, size] bilinear, giá trị là **tỉ số so với mức đều** (1,0 = đều).

    KHÔNG min–max chuẩn hóa từng bản đồ. Bản cũ làm vậy "để dễ nhìn", nhưng nó phá thang
    tuyệt đối và làm mọi con số đỉnh in ra thành vô nghĩa: đo trên bản đồ tổng hợp, một bản
    đồ có đỉnh thật 2,88 lần mức đều bị in ra 47,5 lần, còn một bản đồ nhọn thật 41 lần cũng
    in ra 48 lần — tức con số phản ánh phép co giãn chứ không phản ánh độ tập trung.

    Tỉ số được tính trên α thô (chuẩn hóa lại cho tổng bằng 1 sau khi bỏ token CLS, rồi chia
    cho mức đều 1/T) *trước khi* nội suy, nên giá trị đọc trên hình là tuyệt đối: 1,0 đúng
    bằng mức đều, 3,0 là gấp ba mức đều.
    """
    L, g, _ = grid.shape
    a = grid.reshape(L, -1).float()
    a = a / a.sum(1, keepdim=True).clamp_min(1e-12)
    ti_so = (a * a.shape[1]).reshape(L, g, g)
    return F.interpolate(ti_so[:, None], size=(size, size), mode="bilinear", align_corners=False)[:, 0].numpy()


def plot_one(img: Image.Image, words, maps: np.ndarray, out: Path, cols: int = 5):
    """Vẽ attention với thang màu NEO VÀO MỨC ĐỀU, không để mỗi ô tự co giãn.

    Bản cũ gọi `imshow(m, cmap="jet")` không truyền `vmin`/`vmax`, nên matplotlib co giãn
    từng ô theo min–max của riêng ô đó. Với bản đồ attention gần như phẳng, việc đó phóng
    đại chênh lệch cực nhỏ thành mảng đỏ/xanh rực rỡ, khiến hình **trông như** mô hình đang
    nhìn chăm chú vào một vùng trong khi thực tế nó nhìn gần như đều khắp. Đo trên E1 và E3:
    entropy chuẩn hóa của α là 0,998 và 0,992 (1,000 = phẳng tuyệt đối).

    Giờ mỗi bản đồ được chia cho giá trị đều (= trung bình của chính nó, vì α cộng lại bằng 1
    trên T ô nên trung bình theo pixel đúng bằng 1/T). Tỉ số 1,0 = đúng mức đều, và thang màu
    phân kỳ đặt tâm tại 1,0: **phẳng thì ra màu trung tính**, cao hơn mức đều mới ra đỏ. Hình
    vì vậy nói đúng mức độ tập trung thật.
    """
    from matplotlib.colors import TwoSlopeNorm

    # `maps` đã là tỉ số so với mức đều (xem upsample), nên KHÔNG chia cho mean lần nữa.
    _dinh = max(float(m.max()) for m in maps) if len(maps) else 2.0
    _norm = TwoSlopeNorm(vmin=0.0, vcenter=1.0, vmax=max(_dinh, 1.05))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(words) + 1
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.4, rows * 2.6))
    axes = np.atleast_1d(axes).ravel()
    axes[0].imshow(img)
    axes[0].set_title("ảnh", fontsize=10)
    for k, (w, m) in enumerate(zip(words, maps), start=1):
        axes[k].imshow(img)
        axes[k].imshow(m, cmap="coolwarm", norm=_norm,
                       alpha=0.55, extent=(0, img.width, img.height, 0))
        axes[k].set_title(w, fontsize=10)
    for ax in axes:
        ax.axis("off")
    # Chừa chỗ cho tiêu đề, nếu không nó đè lên nhãn từ ở hàng đầu.
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.suptitle(
        f"α so với mức đều (1,0 = đều; trắng = đều, đỏ = cao hơn). "
        f"Đỉnh của hình này: {_dinh:.2f}× mức đều.", fontsize=9, y=0.99)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return _dinh


def find_image(image_dir: Path, image_id: str) -> Path:
    """Dò ảnh theo id, có xét cả đuôi chữ HOA.

    `openviic` có ảnh đuôi `.JPG`; chỉ dò chữ thường thì chạy được trên Windows (không phân
    biệt hoa thường) nhưng chết trên Linux của Kaggle — đúng lỗi đã gặp ở scripts/retrieval_r3.py.
    """
    for ext in IMG_EXT:
        for e in (ext, ext.upper()):
            p = image_dir / f"{image_id}{e}"
            if p.exists():
                return p
    raise FileNotFoundError(f"Không thấy ảnh {image_id} trong {image_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dataset", required=True, help="ktvic, uitviic, xm3600, ...")
    ap.add_argument("--image-dir", required=True)
    ap.add_argument("--image-ids", nargs="+", required=True)
    ap.add_argument("--feat-root", nargs="+", default=None, help="mặc định lấy từ config trong checkpoint")
    ap.add_argument("--tokenizer", default=None, help="mặc định lấy từ config trong checkpoint")
    ap.add_argument("--out", default="report/figures")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = ck["config"]
    encoder = cfg["data"]["encoder"]
    tok = load_tokenizer(args.tokenizer or cfg["tokenizer"])

    feat_path = find_feature_file(args.feat_root or cfg["paths"]["feat_root"], encoder, args.dataset)
    row_of = {str(i): r for r, i in enumerate(json.loads(feat_path.with_suffix(".ids.json").read_text(encoding="utf-8")))}
    arr = np.load(feat_path, mmap_mode="r")
    feats = torch.from_numpy(np.stack([np.asarray(arr[row_of[i]], dtype=np.float32) for i in args.image_ids])).to(device)

    model = build_model(cfg["model"], arr.shape[-1], len(tok)).to(device).eval()
    model.load_state_dict(ck["model"])
    decode = greedy_decode or greedy_fallback
    with torch.no_grad():
        seqs, attns = decode(model, feats, cfg["decode"]["max_len"], tok.bos_id, tok.eos_id, return_attn=True)

    run = Path(args.ckpt).parent.name
    tf = display_transform(encoder)
    for image_id, ids, alpha in zip(args.image_ids, seqs, attns):
        words = [tok.decode([int(i)]) for i in ids]
        img = tf(Image.open(find_image(Path(args.image_dir), image_id)).convert("RGB"))
        # Tiền tố theo loại decoder, đừng hardcode "lstm": cùng script này vẽ được cả
        # cross-attention của Transformer (`step()` của nó trả alpha cùng dạng [B, T]),
        # và PLAN dòng 88 giao phần cross-attention cho mảng C. Đặt tên sai thì hai bộ
        # hình trộn vào nhau trong report/figures/ mà không phân biệt được.
        kieu = "xattn" if cfg["model"].get("type") == "transformer" else "lstm"
        out = Path(args.out) / f"attn_{kieu}_{run}_{image_id}.png"
        dinh = plot_one(img, words, upsample(attention_grid(alpha), img.width), out)
        # In cả đỉnh ra log, đừng để con số chỉ nằm trong ảnh: có nó mới kiểm lại được.
        print(f"{out}: đỉnh {dinh:.2f}× mức đều | {' '.join(words)}")


if __name__ == "__main__":
    main()
