"""Transformer decoder tự viết (G5, mảng C — HUONG_DAN_C ngày 1).

PLAN cấm dùng `nn.TransformerDecoder`: attention, mask và positional encoding
đều viết tay ở đây.

Kiến trúc theo đặc tả:
  - bộ nhớ ảnh: LayerNorm(Linear(D, 512)) + positional embedding học được (tối đa 197 vị trí)
  - token: embedding × √d_model + positional encoding sin/cos cố định
  - 3 lớp pre-LN: masked self-attention → cross-attention → FFN 2048 (ReLU)
  - LayerNorm cuối; lớp output dùng chung trọng số với embedding token
"""
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from src.models.base import CaptionModel


def sinusoid_table(n_pos: int, dim: int) -> torch.Tensor:
    """Positional encoding sin/cos cố định của Attention Is All You Need."""
    pos = torch.arange(n_pos, dtype=torch.float32).unsqueeze(1)
    step = torch.arange(0, dim, 2, dtype=torch.float32)
    div = torch.exp(-math.log(10000.0) * step / dim)
    table = torch.zeros(n_pos, dim)
    table[:, 0::2] = torch.sin(pos * div)
    table[:, 1::2] = torch.cos(pos * div)
    return table


class MultiHeadAttention(nn.Module):
    """softmax(QKᵀ / √d_k + mask) · V với `heads` đầu chạy song song."""

    def __init__(self, d_model: int, heads: int, dropout: float):
        super().__init__()
        if d_model % heads:
            raise ValueError(f"d_model {d_model} phải chia hết cho heads {heads}")
        self.heads, self.d_k = heads, d_model // heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        return x.view(b, n, self.heads, self.d_k).transpose(1, 2)  # [B, h, n, d_k]

    def forward(
        self, query: torch.Tensor, memory: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """query [B, n, d], memory [B, m, d], mask bool broadcast về [B, h, n, m] (True = được nhìn).

        Trả (đầu ra [B, n, d], trọng số attention [B, h, n, m]).
        """
        b, n, _ = query.shape
        q, k, v = self._split(self.w_q(query)), self._split(self.w_k(memory)), self._split(self.w_v(memory))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_k)
        if mask is not None:
            # finfo.min thay cho -inf: an toàn với AMP fp16
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = scores.softmax(dim=-1)
        out = (self.drop(weights) @ v).transpose(1, 2).reshape(b, n, self.heads * self.d_k)
        return self.w_o(out), weights


class DecoderLayer(nn.Module):
    """Một lớp pre-LN: self-attn → cross-attn → FFN, mỗi khối một residual."""

    def __init__(self, d_model: int, heads: int, ffn: int, dropout: float):
        super().__init__()
        self.ln_self = nn.LayerNorm(d_model)
        self.ln_cross = nn.LayerNorm(d_model)
        self.ln_ffn = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, heads, dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn), nn.ReLU(), nn.Dropout(dropout), nn.Linear(ffn, d_model)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mem, self_mask):
        h = self.ln_self(x)
        attn_out, _ = self.self_attn(h, h, self_mask)
        x = x + self.drop(attn_out)

        h = self.ln_cross(x)
        attn_out, cross_w = self.cross_attn(h, mem, None)  # mọi token ảnh đều nhìn được
        x = x + self.drop(attn_out)

        x = x + self.drop(self.ffn(self.ln_ffn(x)))
        return x, cross_w


class TransformerDecoder(CaptionModel):
    MAX_IMG_POS = 197  # clip_b16 dài nhất: 197 token ảnh
    MAX_TOK_POS = 512

    def __init__(self, cfg: dict, feat_dim: int, vocab_size: int, pad_id: int = 0):
        super().__init__()
        d = cfg.get("d_model", 512)
        heads = cfg.get("heads", 8)
        ffn = cfg.get("ffn", 2048)
        n_layers = cfg.get("layers", 3)
        dropout = cfg.get("dropout", 0.1)
        self.d_model, self.pad_id = d, pad_id

        self.proj = nn.Sequential(nn.Linear(feat_dim, d), nn.LayerNorm(d))
        self.img_pos = nn.Parameter(torch.empty(self.MAX_IMG_POS, d))
        nn.init.normal_(self.img_pos, std=0.02)

        self.embed = nn.Embedding(vocab_size, d, padding_idx=pad_id)
        # std = d^-0.5 là bắt buộc khi nhân √d_model và dùng chung trọng số với lớp output:
        # để mặc định N(0,1) của nn.Embedding thì logits đầu có std ~ √d (CE ban đầu ~480
        # thay vì ln(V) ~ 7.6) và model gần như không học được.
        nn.init.normal_(self.embed.weight, std=d**-0.5)
        with torch.no_grad():
            self.embed.weight[pad_id].zero_()
        self.register_buffer("tok_pos", sinusoid_table(self.MAX_TOK_POS, d), persistent=False)

        self.layers = nn.ModuleList([DecoderLayer(d, heads, ffn, dropout) for _ in range(n_layers)])
        self.ln_out = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(d, vocab_size, bias=False)
        self.out.weight = self.embed.weight  # dùng chung trọng số với embedding

    def _memory(self, feats: torch.Tensor) -> torch.Tensor:
        t = feats.size(1)
        if t > self.MAX_IMG_POS:
            raise ValueError(f"{t} token ảnh vượt quá MAX_IMG_POS = {self.MAX_IMG_POS}")
        return self.proj(feats) + self.img_pos[:t]

    def _run(self, tokens: torch.Tensor, mem: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Chạy cả chuỗi; trả (logits [B, L, V], cross-attention lớp cuối [B, h, L, T])."""
        b, length = tokens.shape
        x = self.drop(self.embed(tokens) * math.sqrt(self.d_model) + self.tok_pos[:length])

        # Nhìn được = nhân quả (j <= i) VÀ khóa không phải pad.
        # Vị trí 0 luôn là <bos> nên không hàng nào bị khóa sạch -> softmax không ra NaN.
        causal = torch.ones(length, length, dtype=torch.bool, device=tokens.device).tril()
        not_pad = (tokens != self.pad_id).view(b, 1, 1, length)
        mask = causal.view(1, 1, length, length) & not_pad

        cross_w = None
        for layer in self.layers:
            x, cross_w = layer(x, mem, mask)
        return self.out(self.ln_out(x)), cross_w

    def forward(self, feats: torch.Tensor, tokens: torch.Tensor) -> Dict[str, torch.Tensor]:
        logits, _ = self._run(tokens[:, :-1], self._memory(feats))
        return {"logits": logits, "aux_loss": logits.new_zeros(())}

    def init_state(self, feats: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {"mem": self._memory(feats)}

    def step(self, prefix: torch.Tensor, state: Dict[str, torch.Tensor]):
        """Chạy lại toàn bộ prefix (không cache KV) rồi lấy vị trí cuối."""
        logits, cross_w = self._run(prefix, state["mem"])
        attn = cross_w[:, :, -1, :].mean(dim=1)  # trung bình theo head -> [B, T]
        return F.log_softmax(logits[:, -1].float(), dim=-1), state, attn
