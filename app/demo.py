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
    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        tokenizer_path: Optional[str] = "artifacts/tok_syllable.json",
        features_path: Optional[str] = None
    ):
        self.checkpoint_path = checkpoint_path
        self.tokenizer_path = tokenizer_path
        self.features_path = features_path
        self.model = None
        self.tokenizer = None
        self.image_features = None

        self._init_tokenizer()
        self._init_model()
        self._init_features()

    def _init_tokenizer(self):
        if self.tokenizer_path and Path(self.tokenizer_path).exists():
            try:
                from src.tokenizers import load_tokenizer
                self.tokenizer = load_tokenizer(self.tokenizer_path)
            except Exception:
                self.tokenizer = None

    def _init_model(self):
        if self.checkpoint_path and Path(self.checkpoint_path).exists():
            try:
                import torch
                self.model = torch.load(self.checkpoint_path, map_location="cpu")
            except Exception:
                self.model = None

    def _init_features(self):
        if self.features_path and Path(self.features_path).exists():
            try:
                import torch
                self.image_features = torch.load(self.features_path, map_location="cpu")
            except Exception:
                self.image_features = None

    def search_images(self, query: str, top_k: int = 8) -> List[Tuple[Image.Image, str]]:
        if not query or not query.strip():
            return []
        if self.image_features is None:
            gr.Info("Chưa nạp file đặc trưng CLIP từ Mảng C (--features).")
            return []
        return []

    def generate_caption(self, image: Optional[Image.Image], decode_method: str = "beam3") -> Tuple[str, str]:
        if image is None:
            return "Vui lòng tải lên một bức ảnh.", "N/A"
        if self.model is None or self.tokenizer is None:
            msg = "Chưa nạp trọng số mô hình từ Mảng B (--checkpoint). Giao diện sẵn sàng tiếp nhận khi hoàn tất huấn luyện."
            meta = f"Chiến lược: {decode_method} | Trạng thái: Chờ checkpoint"
            return msg, meta
        return "Mô hình đang suy luận...", f"Chiến lược: {decode_method}"

def build_demo(backend: DemoBackend) -> gr.Blocks:
    with gr.Blocks(title="CLIP Vietnamese Image Captioning & Retrieval") as demo:
        gr.Markdown(
            """
            # Hệ thống Chú thích Ảnh và Tìm kiếm Ảnh bằng Tiếng Việt
            Khung giao diện (Scaffold) sẵn sàng tích hợp:
            - **Mảng B**: Trọng số mô hình sinh chú thích (`--checkpoint`)
            - **Mảng C**: Đặc trưng trích xuất CLIP hai chiều (`--features`)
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
    parser = argparse.ArgumentParser(description="Gradio Demo Scaffold")
    parser.add_argument("--checkpoint", type=str, default=None, help="Đường dẫn file trọng số mô hình sinh chú thích")
    parser.add_argument("--tokenizer", type=str, default="artifacts/tok_syllable.json", help="Đường dẫn tokenizer")
    parser.add_argument("--features", type=str, default=None, help="Đường dẫn file đặc trưng CLIP")
    parser.add_argument("--port", type=int, default=7860, help="Cổng chạy demo")
    parser.add_argument("--share", action="store_true", help="Tạo public link qua Gradio share")
    args = parser.parse_args()

    backend = DemoBackend(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        features_path=args.features
    )
    demo = build_demo(backend)
    demo.launch(server_port=args.port, share=args.share, theme=gr.themes.Soft(primary_hue="blue", secondary_hue="slate"))

if __name__ == "__main__":
    main()
