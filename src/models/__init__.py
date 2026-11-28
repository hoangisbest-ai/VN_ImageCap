from src.models.base import CaptionModel


def build_model(cfg_model: dict, feat_dim: int, vocab_size: int) -> CaptionModel:
    """G5: tạo decoder theo cfg.model["type"]."""
    kind = cfg_model["type"]
    if kind == "lstm":
        from src.models.lstm_attention import LSTMAttention

        return LSTMAttention(cfg_model, feat_dim, vocab_size)
    if kind == "transformer":
        # Mảng C thêm src/models/transformer_decoder.py
        from src.models.transformer_decoder import TransformerDecoder

        return TransformerDecoder(cfg_model, feat_dim, vocab_size)
    raise ValueError(f"model.type không hỗ trợ: {kind}")
