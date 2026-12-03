"""R3 — tìm ảnh zero-shot bằng Jina CLIP v2, mốc so sánh mạnh (HUONG_DAN_C ngày 10-11).

    python scripts/retrieval_r3.py --split openviic_test \
        --data-root /kaggle/input/vicap-data --out runs/R3/results/openviic_test.json

Khác R1 ở chỗ Jina là model riêng, không dùng được `pooled.npy` của OpenCLIP, nên
phải mã hóa thẳng từ ảnh gốc trong `<data_root>/images/<dataset>/` (G1).

Lưu ý: `trust_remote_code=True` cho phép tải và chạy mã của repo `jinaai/jina-clip-v2`
trên Hugging Face — đây là yêu cầu của model, chỉ chạy trên Kaggle/môi trường dùng một lần.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import ImageFile

# Mã remote của Jina tự gọi `Image.open(img).convert("RGB")`, nên nếu PIL từ chối ảnh thì cả
# lần chạy chết — không vá được từ phía ta ngoài cờ toàn cục này. `openviic_test` có 3 ảnh là
# JPEG bị cắt cụt 1–155 byte cuối (xem docs/rq5_tim_anh.md); cờ này cho PIL giải mã phần đã có
# thay vì raise. Hai ảnh phục hồi trọn vẹn, hai ảnh mất ~33 % phía dưới — vẫn hơn hẳn việc
# hỏng cả lần chạy, và 3/2001 ảnh thì không đủ xê dịch R@K.
ImageFile.LOAD_TRUNCATED_IMAGES = True

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.eval.retrieval_metrics import retrieval_metrics
from src.models.retrieval import load_split

MODEL_ID = "jinaai/jina-clip-v2"


def va_clip_loss():
    """Bù `clip_loss` mà `transformers` mới đã bỏ, nếu không mã remote của Jina không nạp được.

    Mã remote của Jina CLIP v2 có `from transformers.models.clip.modeling_clip import
    (CLIPOutput, CLIPTextModelOutput, CLIPVisionModelOutput, clip_loss)`. Từ transformers 5.x
    `clip_loss` không còn, nên cả module chết với `ImportError` ngay lúc nạp — đã làm hỏng
    lần chạy thứ 9 trên Kaggle. Ba tên kia vẫn còn, chỉ thiếu đúng hàm này.

    `clip_loss` chỉ được gọi khi `return_loss=True`, tức lúc huấn luyện; R3 là zero-shot nên
    nó không bao giờ chạy. Dù vậy vẫn cài đúng định nghĩa gốc của HuggingFace thay vì một hàm
    rỗng: nếu sau này có ai bật `return_loss` thì nhận kết quả đúng chứ không phải một cái bẫy.

    Import được giải quyết lúc nạp module, nên phải gọi hàm này TRƯỚC `from_pretrained`.
    """
    from torch import nn
    from transformers.models.clip import modeling_clip

    if hasattr(modeling_clip, "clip_loss"):
        return False

    def contrastive_loss(logits: torch.Tensor) -> torch.Tensor:
        return nn.functional.cross_entropy(
            logits, torch.arange(len(logits), device=logits.device))

    def clip_loss(similarity: torch.Tensor) -> torch.Tensor:
        return (contrastive_loss(similarity) + contrastive_loss(similarity.t())) / 2.0

    modeling_clip.clip_loss = clip_loss
    print("[vá] đã bù transformers.models.clip.modeling_clip.clip_loss "
          f"(transformers {__import__('transformers').__version__} không còn hàm này)")
    return True
IMG_EXT = (".jpg", ".jpeg", ".png")


def find_images(image_dir: Path, image_ids, ten_file=None):
    """Trả (đường dẫn theo đúng thứ tự image_ids, danh sách id thiếu file).

    Ưu tiên `file_name` trong annotations — đó là nguồn chuẩn theo hợp đồng G1 và là cách
    duy nhất đúng với mọi đuôi file. Chỉ khi thiếu `file_name` mới dò đuôi, và lúc đó phải
    dò **cả chữ hoa chữ thường**: `openviic_test` có 1 ảnh đuôi `.JPG`, nên bản cũ chỉ dò
    chữ thường tìm thấy nó trên Windows (không phân biệt hoa thường) nhưng **không** tìm
    thấy trên Linux của Kaggle, làm cả lần chạy R3 trên split đó chết.
    """
    ten_file = ten_file or {}
    paths, missing = [], []
    for image_id in image_ids:
        hit = None
        ten = ten_file.get(str(image_id))
        if ten and (image_dir / ten).exists():
            hit = image_dir / ten
        else:
            for e in IMG_EXT:
                for ext in (e, e.upper()):
                    if (image_dir / f"{image_id}{ext}").exists():
                        hit = image_dir / f"{image_id}{ext}"
                        break
                if hit:
                    break
        if hit is None:
            missing.append(image_id)
        else:
            paths.append(str(hit))
    return paths, missing


def kiem_embedding(image_emb, text_emb, txt2img, n_images):
    """Chặn việc ghi ra số rác như thể nó là kết quả.

    Lần chạy thứ 10 cho R@1 = 0,03 % trên 3.600 ảnh — đúng bằng mức ngẫu nhiên (1/3600).
    Model nạp xong, không báo lỗi gì, và script vẫn ghi file kết quả; `make_tables.py` đưa
    luôn con số đó vào bảng RQ5. Đây đúng là cái bẫy "nuốt lỗi" mà CLAUDE.md cảnh báo, chỉ
    ở dạng khác: không có exception nào, chỉ có số vô nghĩa.

    In chẩn đoán trước, rồi mới chặn, để lần chạy sau tự nói ra nguyên nhân.
    """
    import torch as _t

    if image_emb.shape[1] != text_emb.shape[1]:
        raise SystemExit(f"Hai tháp ra số chiều khác nhau ({image_emb.shape[1]} và "
                         f"{text_emb.shape[1]}), không so được")
    sim = text_emb @ image_emb.T
    ngau_nhien = 100.0 / n_images
    cos_anh = (image_emb @ image_emb.T)
    cos_cau = (text_emb @ text_emb.T)
    n = cos_anh.size(0)
    ngoai_cheo_anh = (cos_anh.sum() - cos_anh.diag().sum()) / max(n * (n - 1), 1)
    m = cos_cau.size(0)
    ngoai_cheo_cau = (cos_cau.sum() - cos_cau.diag().sum()) / max(m * (m - 1), 1)
    khop = _t.tensor([sim[i, txt2img[i]] for i in range(len(txt2img))]).mean()

    print("--- chẩn đoán embedding ---")
    print(f"  shape: ảnh {tuple(image_emb.shape)}, câu {tuple(text_emb.shape)}")
    print(f"  độ lệch chuẩn theo chiều: ảnh {image_emb.std(0).mean():.4f}, "
          f"câu {text_emb.std(0).mean():.4f}")
    print(f"  cos trung bình giữa các ảnh khác nhau: {ngoai_cheo_anh:.4f} "
          f"(≈1 nghĩa là mọi ảnh ra cùng một embedding)")
    print(f"  cos trung bình giữa các câu khác nhau: {ngoai_cheo_cau:.4f}")
    print(f"  cos cặp ĐÚNG {khop:.4f}  vs  cặp bất kỳ {sim.mean():.4f}")

    # Ma trận 5x5 của 5 cặp (ảnh, câu của chính nó) đầu tiên. Nếu đường chéo KHÔNG trội thì
    # lỗi nằm ở cách dùng model hoặc ở việc hai tháp không cùng không gian, chứ không phải ở
    # quy mô dữ liệu — phân biệt được hai khả năng đó mà không cần đoán.
    dau = []
    for j in range(min(5, n)):
        i = next((k for k, v in enumerate(txt2img) if int(v) == j), None)
        if i is not None:
            dau.append((i, j))
    if len(dau) >= 2:
        print("  ma trận cos 5x5 (hàng = câu, cột = ảnh của chính câu đó; "
              "đường chéo phải trội):")
        for i, _ in dau:
            print("    " + " ".join(f"{sim[i, j]:+7.4f}" for _, j in dau))
        cheo = sum(sim[i, j] for i, j in dau) / len(dau)
        ngoai = (sum(sim[i, j2] for i, _ in dau for _, j2 in dau) - cheo * len(dau))
        ngoai = ngoai / max(len(dau) * (len(dau) - 1), 1)
        print(f"    đường chéo {cheo:+.4f} vs ngoài đường chéo {ngoai:+.4f}")

    if ngoai_cheo_anh > 0.99 or ngoai_cheo_cau > 0.99:
        raise SystemExit("Embedding gần như giống nhau hết — model không mã hóa được đầu vào")
    # So thô "khớp > trung bình" là KHÔNG đủ: với embedding ngẫu nhiên, cặp đúng vẫn có thể
    # tình cờ cao hơn trung bình một chút. Phải đòi một biên đáng kể so với độ phân tán của
    # chính ma trận tương đồng — đại lượng này không phụ thuộc thang đo.
    bien = float(khop - sim.mean())
    phan_tan = float(sim.std())
    print(f"  biên của cặp đúng: {bien:+.4f} = {bien / max(phan_tan, 1e-8):.2f}× độ phân tán")
    if bien < 0.5 * phan_tan:
        raise SystemExit(
            f"Cặp đúng chỉ hơn cặp bất kỳ {bien:.4f} ({bien / max(phan_tan, 1e-8):.2f}× độ "
            "phân tán) — embedding không mang thông tin ghép cặp")
    return sim, ngau_nhien


@torch.no_grad()
def encode_in_batches(fn, items, batch_size, label):
    out = []
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        emb = fn(chunk)
        emb = emb if isinstance(emb, np.ndarray) else np.asarray(emb)
        # Chặn tại lô hỏng đầu tiên. Cổng `kiem_embedding` chỉ bắt được sau khi đã mã hóa
        # xong toàn bộ, nên lần chạy v13 tốn 116 phút mới nói được điều mà lô đầu đã biết.
        if not np.isfinite(emb).all():
            raise RuntimeError(
                f"{label}: lô tại vị trí {start} ra NaN/inf "
                f"({int((~np.isfinite(emb)).sum())}/{emb.size} phần tử). Nguyên nhân thường"
                " gặp là model nạp ở bfloat16 trên GPU không hỗ trợ bf16 — xem chú thích ở"
                " chỗ gọi `from_pretrained`.")
        out.append(emb)
        print(f"  {label}: {min(start + batch_size, len(items))}/{len(items)}", end="\r")
    print()
    arr = torch.from_numpy(np.concatenate(out)).float()
    return torch.nn.functional.normalize(arr, p=2, dim=-1)


def sua_rope_khong_ben(model, cfg):
    """Dựng lại `rope.freqs_cos` / `rope.freqs_sin`, hai buffer mà transformers 5.x trả về
    dưới dạng bộ nhớ chưa khởi tạo. Trả về (|max| trước, |max| sau).

    Lỗi đã biết của transformers 5.x (huggingface/transformers#43950 và #48892):
    `_move_missing_keys_from_meta_to_device` gọi `torch.empty_like` trên mọi buffer **không
    bền** (`register_buffer(..., persistent=False)`) rồi bỏ qua bước khởi tạo lại — theo
    logic của nó thì hợp lý, vì buffer không bền vốn không nằm trong checkpoint nên bị xem
    là "khóa thiếu". Hậu quả với jina-clip-v2: `freqs_cos`/`freqs_sin` lẽ ra nằm trong
    [-1, 1] (chúng đúng là cos và sin) thì nhận rác cỡ **2,3e38**. Giá trị đó vẫn *hữu hạn*
    nên không cờ nào bắt được, nhưng `q @ k.T` tràn fp32 (trần 3,4e38) thành inf, softmax
    trên hàng có inf ra NaN, và **toàn bộ** embedding ảnh thành NaN mà không một exception
    nào được nêu — `t2i R@1` rơi đúng mức ngẫu nhiên, trông y như một kết quả thật.

    Tham số của rope suy từ **hình dạng buffer** chứ không từ chuỗi số học trên config:
    `freqs_cos` có shape `(ft_seq_len**2, 2*dim)` (xem `rope_embeddings.py`), nên hình dạng
    tự nó chốt cả hai ẩn, và chỉ `pt_seq_len` phải lấy từ config. Rồi gọi đúng `__init__`
    của Jina để nó tự tính, thay vì ta chép lại công thức. Hình dạng được kiểm lại sau khi
    dựng, nên nếu suy sai thì dừng với thông báo rõ chứ không ghi đè giá trị sai.

    Phạm vi: **chỉ** rope. Bản vá tổng quát (dựng model thứ hai bằng `from_config` rồi chép
    mọi buffer không bền) **không dùng được**: mã của Jina tự gọi
    `AutoModel.from_config(..., code_revision=...)` trong `hf_model.py`, mà
    `XLMRobertaLoRA.__init__` của transformers 5.x không nhận `code_revision` nên nổ
    `TypeError`. Các buffer không bền còn lại đều là `lora_dropout_mask` của tháp văn bản;
    chúng chỉ được đọc khi dropout hoạt động, mà truy xuất luôn chạy `eval()`. Tháp văn bản
    cho cos giữa các câu 0,27-0,35 (hợp lý) nên xác nhận được điều đó bằng số.

    Mảng C giữ quyền sửa file này. Xem docs/rq5_tim_anh.md.
    """
    rope = getattr(getattr(model, "vision_model", None), "rope", None)
    if rope is None:
        return float("nan"), float("nan")

    cu_cos = getattr(rope, "freqs_cos", None)
    cu_sin = getattr(rope, "freqs_sin", None)
    if cu_cos is None or cu_sin is None:
        return float("nan"), float("nan")

    truoc = float(cu_cos.abs().max())
    ft = math.isqrt(cu_cos.shape[0])
    if ft * ft != cu_cos.shape[0] or cu_cos.shape[1] % 2:
        raise SystemExit(
            f"freqs_cos shape {tuple(cu_cos.shape)} không khớp dạng (ft**2, 2*dim) mà "
            "`rope_embeddings.py` sinh ra; không suy được tham số để dựng lại.")

    moi = type(rope)(
        dim=cu_cos.shape[1] // 2,
        pt_seq_len=getattr(cfg.vision_config, "pt_hw_seq_len", 16),
        ft_seq_len=ft,
    )
    for ten, cu in (("freqs_cos", cu_cos), ("freqs_sin", cu_sin)):
        mm = getattr(moi, ten)
        if mm.shape != cu.shape:
            raise SystemExit(f"dựng lại rope.{ten} ra shape {tuple(mm.shape)}, cần "
                             f"{tuple(cu.shape)} — tham số suy ra sai, dừng.")
        cu.data.copy_(mm.to(device=cu.device, dtype=cu.dtype))
    return truoc, float(cu_cos.abs().max())


def chan_doan_nan(model, paths, device):
    """Dò xem NaN trong tháp ảnh của Jina CLIP v2 sinh ra ở đâu.

    Dùng khi `encode_image` trả về toàn NaN mà **không** nêu một exception nào. Chạy một lượt
    với forward hook trên mọi submodule, rồi báo module đầu tiên có đầu ra không hữu hạn trong
    khi đầu vào **vẫn còn** hữu hạn — đó là chỗ NaN được sinh, khác với hàng loạt module phía
    sau chỉ thừa hưởng nó. Chạy lại trên CPU để biết lỗi có phụ thuộc GPU hay không.

    Lý do cần hàm này: ép fp32 (run v14) không sửa được NaN, nên giả thuyết bfloat16-trên-T4
    đã bị bác bỏ và không nên đoán tiếp. Mảng C giữ quyền sửa file này.
    """
    def huu_han(x):
        if torch.is_tensor(x):
            return bool(torch.isfinite(x).all())
        if isinstance(x, (tuple, list)):
            return all(huu_han(i) for i in x)
        return True

    def dem_xau(x):
        if torch.is_tensor(x):
            return int((~torch.isfinite(x)).sum())
        if isinstance(x, (tuple, list)):
            return sum(dem_xau(i) for i in x)
        return 0

    print()
    print("--- 1. trọng số và buffer sau khi nạp ---")
    ds_p = list(model.named_parameters())
    ds_b = list(model.named_buffers())
    xau_p = [(n, dem_xau(t)) for n, t in ds_p if not huu_han(t)]
    xau_b = [(n, dem_xau(t)) for n, t in ds_b if not huu_han(t)]
    print(f"  {len(ds_p)} tham số ({len(xau_p)} xấu) · {len(ds_b)} buffer ({len(xau_b)} xấu)")
    for n, c in (xau_p + xau_b)[:25]:
        print(f"    [XẤU] {n}: {c} phần tử")
    if not xau_p and not xau_b:
        print("  tất cả hữu hạn -> NaN sinh trong lúc TÍNH, không phải do nạp trọng số")

    print()
    print("--- 2. môi trường ---")
    print(f"  torch {torch.__version__} · cuda {torch.version.cuda}")
    for ten in ("transformers", "xformers", "flash_attn", "timm", "einops"):
        try:
            m = __import__(ten)
            print(f"  {ten} {getattr(m, '__version__', '?')}")
        except Exception as e:
            print(f"  {ten}: KHÔNG CÓ ({type(e).__name__})")

    def do_lon(x):
        """Trị tuyệt đối lớn nhất trong phần HỮU HẠN. `isfinite` không đủ: fp32 tràn ở
        3,4e38, nên hoạt hóa cỡ 1e20 vẫn "hữu hạn" mà `q @ k.T` thì ra inf, rồi softmax
        trên hàng có inf ra NaN. Và bf16 có **cùng dải số mũ** với fp32 nên không đỡ được."""
        if torch.is_tensor(x):
            t = x[torch.isfinite(x)]
            return float(t.abs().max()) if t.numel() else float("nan")
        if isinstance(x, (tuple, list)):
            gt = [do_lon(i) for i in x if torch.is_tensor(i) or isinstance(i, (tuple, list))]
            gt = [g for g in gt if g == g]
            return max(gt) if gt else float("nan")
        return float("nan")

    def chay(mod, nhan):
        ve, moi_cho, dem = [], [], {"i": 0}

        def lam_hook(ten):
            def hook(m, inp, out):
                dem["i"] += 1
                moi_cho.append((dem["i"], ten, type(m).__name__,
                                do_lon(inp), do_lon(out), dem_xau(out)))
                if not huu_han(out):
                    ve.append((dem["i"], ten, type(m).__name__, huu_han(inp), dem_xau(out)))
            return hook

        hs = [m.register_forward_hook(lam_hook(n or "<root>")) for n, m in mod.named_modules()]
        try:
            emb = np.asarray(mod.encode_image(paths))
            print(f"  {nhan}: đầu ra {emb.shape}, xấu {int((~np.isfinite(emb)).sum())}/{emb.size}")
        except Exception as e:
            print(f"  {nhan}: NỔ {type(e).__name__}: {e}")
        finally:
            for h in hs:
                h.remove()
        if not ve:
            print(f"  {nhan}: không module nào ra NaN — NaN hẳn sinh ở ngoài submodule"
                  " (hàm thuần, phép tính trong `encode_image`, hoặc tiền xử lý ảnh)")
            return
        sinh = [v for v in ve if v[3]]
        print(f"  {nhan}: {len(ve)} module ra NaN, {len(sinh)} trong đó ĐẦU VÀO còn hữu hạn"
              " (= chỗ sinh)")
        for i, ten, lop, vao_ok, c in (sinh or ve)[:8]:
            print(f"    #{i} {ten} ({lop}) vào_hữu_hạn={vao_ok} ra_xấu={c}")
        print(f"  {nhan}: độ lớn theo thứ tự thực thi (20 module đầu) —"
              " cột |vào| / |ra| là trị tuyệt đối lớn nhất của phần hữu hạn:")
        for i, ten, lop, lvao, lra, c in moi_cho[:20]:
            print(f"    #{i:<3} {ten[:52]:<52} ({lop[:18]:<18})"
                  f" |vào|={lvao:11.4g} |ra|={lra:11.4g} xấu={c}")

    print()
    print(f"--- 3. chạy có hook trên {device} ---")
    chay(model, device)

    if device == "cuda":
        print()
        print("--- 4. chạy lại trên CPU (cùng trọng số) ---")
        model.to("cpu")
        chay(model, "cpu")
        print("  CPU hữu hạn mà GPU NaN => lỗi kernel/GPU. Cả hai NaN => lỗi mã hoặc trọng số.")


def main():
    ap = argparse.ArgumentParser(description="R3: Jina CLIP v2 zero-shot")
    ap.add_argument("--split", required=True, help="openviic_test hoặc xm3600_test")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--image-dir", default=None, help="mặc định <data_root>/images/<dataset>")
    ap.add_argument("--out", default=None, help="mặc định runs/R3/results/<split>.json")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--chan-doan", action="store_true",
                    help="dò chỗ NaN xuất hiện lần đầu rồi thoát, không tính chỉ số")
    args = ap.parse_args()

    dataset = args.split.rsplit("_", 1)[0]
    data_root = Path(args.data_root)
    image_dir = Path(args.image_dir) if args.image_dir else data_root / "images" / dataset

    ann_file = data_root / "annotations" / f"{args.split}.json"
    image_ids, captions, txt2img = load_split(ann_file)
    ten_file = {str(im["id"]): im["file_name"]
                for im in json.loads(ann_file.read_text(encoding="utf-8"))["images"]
                if im.get("file_name")}
    paths, missing = find_images(image_dir, image_ids, ten_file)
    if missing:
        raise FileNotFoundError(f"Thiếu {len(missing)} ảnh trong {image_dir}, ví dụ {missing[:3]}")
    print(f"{args.split}: {len(paths)} ảnh, {len(captions)} câu")

    va_clip_loss()   # phải gọi trước from_pretrained, xem docstring
    from transformers import AutoModel

    # `dtype` ghi rõ fp32 chứ đừng để mặc định. transformers 5.x đổi mặc định của
    # `from_pretrained` từ fp32 sang `dtype="auto"`, tức lấy `torch_dtype` trong config của
    # model — mà config của jina-clip-v2 ghi `bfloat16`, còn T4 của Kaggle (sm_75) không có
    # bfloat16 phần cứng. Trọng số trong checkpoint lưu fp16 (999/999 tensor là `F16`) nên mở
    # ra fp32 không mất mát gì, và fp32 tránh được chuyện EVA02 tràn số ở fp16.
    #
    # LƯU Ý: ép fp32 **không** sửa được lỗi tháp ảnh ra NaN. Run v14 chạy đúng fp32
    # (`dtype=torch.float32` in ra trong log) mà vẫn NaN 16384/16384 phần tử ở lô đầu. Giữ
    # fp32 vì nó đúng, nhưng nguyên nhân NaN nằm ở chỗ khác — chạy `--chan-doan` để dò.
    model = AutoModel.from_pretrained(MODEL_ID, trust_remote_code=True, dtype=torch.float32)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # `.float()` là lưới an toàn: transformers 5.x đổi tên tham số `torch_dtype` -> `dtype`,
    # nên ở một phiên bản khác tham số trên có thể bị bỏ qua **im lặng** thay vì báo lỗi.
    model = model.eval().float().to(device)
    cfg = getattr(model, "config", None)
    dtype_thuc = next(model.parameters()).dtype
    print(f"  model: {type(model).__name__} · truncate_dim="
          f"{getattr(cfg, 'truncate_dim', '?')} · "
          f"projection_dim={getattr(cfg, 'projection_dim', '?')} · dtype={dtype_thuc}")
    if device == "cuda":
        try:   # torch mới thêm `including_emulation`, mặc định True -> T4 cũng trả True
            co_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        except TypeError:
            co_bf16 = torch.cuda.is_bf16_supported()
        print(f"  GPU: {torch.cuda.get_device_name(0)} · bf16 phần cứng: {co_bf16}")
    assert dtype_thuc == torch.float32, f"model phải ở fp32, đang là {dtype_thuc}"

    truoc, sau = sua_rope_khong_ben(model, model.config)
    print(f"  rope.freqs_cos |max|: trước {truoc:.4g} -> sau {sau:.4g}"
          "  (phải <= 1, vì nó là cos — transformers#43950)")
    if sau == sau and sau > 1.01:
        raise SystemExit(
            f"rope.freqs_cos vẫn còn |max| = {sau:.4g} > 1 sau khi dựng lại. Nó là cos nên"
            " phải nằm trong [-1, 1]; giá trị lớn sẽ làm `q @ k.T` tràn fp32 thành inf rồi"
            " softmax ra NaN. Dừng ở đây thay vì ghi ra số vô nghĩa.")

    if args.chan_doan:
        chan_doan_nan(model, paths[:2], device)
        return

    image_emb = encode_in_batches(model.encode_image, paths, args.batch_size, "ảnh")
    text_emb = encode_in_batches(model.encode_text, captions, args.batch_size * 8, "câu")
    sim, ngau_nhien = kiem_embedding(image_emb, text_emb, txt2img, len(paths))
    metrics = retrieval_metrics(sim.numpy(), np.asarray(txt2img))
    if metrics["t2i_r1"] < 5 * ngau_nhien:
        raise SystemExit(
            f"t2i_R@1 = {metrics['t2i_r1']:.3f} %, mức ngẫu nhiên là {ngau_nhien:.3f} % "
            f"({len(paths)} ảnh) — kết quả này là hỏng, không ghi ra file. "
            "Xem phần chẩn đoán ở trên.")

    out_file = Path(args.out or f"runs/R3/results/{args.split}.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(
        {"run": "R3", "split": args.split, "model": MODEL_ID, "n_images": len(paths),
         "n_captions": len(captions), "metrics": metrics},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[V] {out_file}")
    for k, v in metrics.items():
        print(f"  {k:<8}: {v:.2f}")


if __name__ == "__main__":
    main()
