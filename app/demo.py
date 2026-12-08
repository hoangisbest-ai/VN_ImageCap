import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from typing import List, Tuple, Optional
from PIL import Image
import gradio as gr

class DemoBackend:
    """Nạp mô hình sinh chú thích ảnh và chỉ mục tìm ảnh CLIP (R1/R2).

    Tab sinh chú thích cần `--checkpoint`: encoder ảnh và tokenizer đọc thẳng từ
    `config` nằm trong checkpoint (G7), không phải truyền lại.
    Tab tìm ảnh cần `--features` (clip_b32/<dataset>.pooled.npy) và `--image-dir`.
    """

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        tokenizer_path: Optional[str] = "artifacts/tok_syllable.json",
        features_path: Optional[str] = None,
        image_dir: Optional[str] = None,
        device: Optional[str] = None,
        r2_checkpoint: Optional[str] = None,
    ):
        import torch

        self.checkpoint_path = checkpoint_path
        self.tokenizer_path = tokenizer_path
        self.features_path = features_path
        self.r2_checkpoint = r2_checkpoint
        self.image_dir = Path(image_dir) if image_dir else None
        self.device = torch.device(device or "cpu")

        self.model = None          # decoder sinh caption
        self.tokenizer = None
        self.encode_image = None   # fn(tensor ảnh) -> đặc trưng [1, T, D]
        self.transform = None
        self.max_len = 32
        self.encoder_name = None

        self.image_emb = None      # [N, 512] đã chuẩn hóa L2
        self.image_ids = None
        self._clip = None          # (model, tokenizer) của OpenCLIP, nạp khi cần

        self._init_captioner()
        self._init_features()

    # ---------- nạp ----------
    def _init_captioner(self):
        if not (self.checkpoint_path and Path(self.checkpoint_path).exists()):
            return
        import torch

        from scripts.extract_features import SPECS, build_encoder
        from src.models import build_model
        from src.tokenizers import load_tokenizer

        ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        cfg = ckpt.get("config")
        if cfg is None:
            raise ValueError(f"{self.checkpoint_path} không có 'config': cần checkpoint theo G7")

        self.encoder_name = cfg["data"]["encoder"]
        self.max_len = cfg.get("decode", {}).get("max_len", 32)
        self.tokenizer = load_tokenizer(cfg.get("tokenizer") or self.tokenizer_path)

        feat_dim = SPECS[self.encoder_name][1]
        self.model = build_model(cfg["model"], feat_dim, len(self.tokenizer))
        self.model.load_state_dict(ckpt["model"])
        self.model.to(self.device).eval()

        self.transform, self.encode_image = build_encoder(self.encoder_name, self.device)
        print(f"[demo] caption: {cfg['name']} · {self.encoder_name} · {cfg['model']['type']}")

    def _init_features(self):
        if not (self.features_path and Path(self.features_path).exists()):
            return
        import json

        import numpy as np
        import torch

        from src.models.retrieval import l2_normalize

        path = Path(self.features_path)
        dataset = path.name.split(".")[0]
        ids_file = path.parent / f"{dataset}.ids.json"
        if not ids_file.exists():
            raise FileNotFoundError(f"Thiếu {ids_file} đi kèm {path}")
        self.image_ids = [str(i) for i in json.loads(ids_file.read_text(encoding="utf-8"))]
        self.image_emb = l2_normalize(torch.from_numpy(np.load(path).astype("float32")))
        print(f"[demo] tìm ảnh: {len(self.image_ids)} ảnh từ {path.name}")

    def _get_clip(self):
        """Nạp CLIP khi lần đầu tìm ảnh. Có --r2-checkpoint thì dùng bản tinh chỉnh R2."""
        if self._clip is None:
            from src.models.retrieval import load_clip, load_r2

            if self.r2_checkpoint:
                self._clip = load_r2(self.r2_checkpoint, self.device)
                print(f"[demo] tìm ảnh bằng R2: {self.r2_checkpoint}")
            else:
                self._clip = load_clip(self.device)
                print("[demo] tìm ảnh bằng R1 zero-shot (thêm --r2-checkpoint để dùng R2)")
        return self._clip

    def _find_image(self, image_id: str) -> Optional[Path]:
        for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
            candidate = self.image_dir / f"{image_id}{ext}"
            if candidate.exists():
                return candidate
        return None

    # ---------- hai tab ----------
    def search_images(self, query: str, top_k: int = 8) -> List[Tuple[Image.Image, str]]:
        if not query or not query.strip():
            return []
        if self.image_emb is None:
            gr.Info("Chưa nạp đặc trưng CLIP: chạy lại với --features <clip_b32/xxx.pooled.npy>.")
            return []
        if self.image_dir is None:
            gr.Info("Chưa có thư mục ảnh để hiển thị: thêm --image-dir.")
            return []

        import torch

        from src.models.retrieval import encode_texts

        model, tokenizer = self._get_clip()
        text_emb = encode_texts(model, tokenizer, [query.strip()], self.device)
        scores = (text_emb @ self.image_emb.T)[0]
        k = min(int(top_k), scores.numel())
        top = torch.topk(scores, k)

        results, missing = [], 0
        for score, idx in zip(top.values.tolist(), top.indices.tolist()):
            image_id = self.image_ids[idx]
            path = self._find_image(image_id)
            if path is None:
                missing += 1
                continue
            results.append((Image.open(path).convert("RGB"), f"{image_id} · cosine {score:.3f}"))
        if missing:
            gr.Info(f"{missing} ảnh trong top-{k} không có file trong {self.image_dir}.")
        return results

    def generate_caption(self, image: Optional[Image.Image], decode_method: str = "beam3", alpha: float = 0.8) -> Tuple[str, str]:
        if image is None:
            return "Vui lòng tải lên một bức ảnh.", "N/A"
        if self.model is None:
            return (
                "Chưa nạp trọng số mô hình: chạy lại với --checkpoint <runs/E4_s1/best.pt>.",
                f"Chiến lược: {decode_method} | Trạng thái: chờ checkpoint",
            )

        import time

        import torch

        from src.decoding.search import beam_search, greedy_decode

        started = time.time()
        with torch.no_grad():
            pixels = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
            feats, _ = self.encode_image(pixels)
            feats = feats.float()
            if decode_method == "greedy":
                seqs = greedy_decode(self.model, feats, self.max_len,
                                     self.tokenizer.bos_id, self.tokenizer.eos_id)
            else:
                beam = int(decode_method.replace("beam", "") or 3)
                seqs = beam_search(self.model, feats, beam, self.max_len,
                                   self.tokenizer.bos_id, self.tokenizer.eos_id, alpha)
        caption = self.tokenizer.decode([int(i) for i in seqs[0]])
        meta = (f"Chiến lược: {decode_method} | Encoder: {self.encoder_name} | "
                f"{len(seqs[0])} token | {time.time() - started:.2f}s")
        return caption or "(mô hình trả về chuỗi rỗng)", meta

def build_demo(backend: DemoBackend) -> gr.Blocks:
    with gr.Blocks(title="CLIP Vietnamese Image Captioning & Retrieval") as demo:
        gr.Markdown(
            """
            # Hệ thống Chú thích Ảnh và Tìm kiếm Ảnh bằng Tiếng Việt
            Hỗ trợ hai tác vụ liên phương thức:
            - **Tìm kiếm ảnh (Text-to-Image):** truy vấn câu tiếng Việt qua đặc trưng CLIP (`--features`, tùy chọn tinh chỉnh LiT `--r2-checkpoint`).
            - **Sinh chú thích ảnh (Image Captioning):** mô tả ảnh tiếng Việt bằng mô hình đã huấn luyện (`--checkpoint`) với `greedy`, `beam3`, `beam5`.
            """
        )

        with gr.Tabs():
            with gr.Tab("Tìm kiếm ảnh (Text-to-Image)"):
                with gr.Row():
                    with gr.Column(scale=4):
                        query_input = gr.Textbox(
                            label="Câu truy vấn tiếng Việt",
                            placeholder="Nhập câu mô tả ảnh cần tìm...",
                            lines=2
                        )
                        top_k_slider = gr.Slider(
                            minimum=1,
                            maximum=16,
                            value=8,
                            step=1,
                            label="Số lượng ảnh kết quả (Top-K)"
                        )
                        search_btn = gr.Button("Tìm ảnh", variant="primary")
                    with gr.Column(scale=8):
                        gallery_output = gr.Gallery(
                            label="Kết quả tìm kiếm (Top-K CLIP cosine similarity)",
                            columns=4,
                            rows=2,
                            height=480,
                            object_fit="contain"
                        )

                search_btn.click(
                    fn=backend.search_images,
                    inputs=[query_input, top_k_slider],
                    outputs=[gallery_output]
                )

            with gr.Tab("Sinh chú thích ảnh (Image Captioning)"):
                with gr.Row():
                    with gr.Column(scale=5):
                        image_input = gr.Image(type="pil", label="Tải ảnh lên")
                        decode_radio = gr.Radio(
                            choices=["greedy", "beam3", "beam5"],
                            value="beam3",
                            label="Thuật toán giải mã (Decoding Strategy)"
                        )
                        caption_btn = gr.Button("Sinh chú thích", variant="primary")
                    with gr.Column(scale=7):
                        caption_output = gr.Textbox(
                            label="Chú thích tiếng Việt dự đoán",
                            lines=3,
                            interactive=False
                        )
                        meta_output = gr.Textbox(
                            label="Thông số suy luận",
                            lines=2,
                            interactive=False
                        )

                caption_btn.click(
                    fn=backend.generate_caption,
                    inputs=[image_input, decode_radio],
                    outputs=[caption_output, meta_output]
                )

    return demo

def main():
    parser = argparse.ArgumentParser(description="Ứng dụng demo Gradio — Chú thích ảnh và Tìm ảnh tiếng Việt")
    parser.add_argument("--checkpoint", type=str, default=None, help="Đường dẫn file trọng số mô hình sinh chú thích")
    parser.add_argument("--tokenizer", type=str, default="artifacts/tok_syllable.json", help="Đường dẫn tokenizer")
    parser.add_argument("--features", type=str, default=None,
                        help="Đường dẫn clip_b32/<dataset>.pooled.npy (kèm <dataset>.ids.json cùng thư mục)")
    parser.add_argument("--image-dir", type=str, default=None,
                        help="Thư mục ảnh của kho tìm kiếm, ví dụ <data_root>/images/openviic")
    parser.add_argument("--r2-checkpoint", type=str, default=None,
                        help="best.pt của R2; bỏ trống thì tìm ảnh bằng R1 zero-shot")
    parser.add_argument("--device", type=str, default="cpu", help="cpu hoặc cuda")
    parser.add_argument("--port", type=int, default=7860, help="Cổng chạy demo")
    parser.add_argument("--share", action="store_true", help="Tạo public link qua Gradio share")
    args = parser.parse_args()

    backend = DemoBackend(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        features_path=args.features,
        image_dir=args.image_dir,
        device=args.device,
        r2_checkpoint=args.r2_checkpoint,
    )
    demo = build_demo(backend)
    demo.launch(server_port=args.port, share=args.share, theme=gr.themes.Soft(primary_hue="blue", secondary_hue="slate"))

if __name__ == "__main__":
    main()
