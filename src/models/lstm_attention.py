"""LSTM + attention cộng (Show, Attend and Tell), theo HUONG_DAN_B ngày 2."""
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from src.models.base import CaptionModel


class LSTMAttention(CaptionModel):
    def __init__(self, cfg: dict, feat_dim: int, vocab_size: int, pad_id: int = 0):
        super().__init__()
        d = cfg.get("d_model", 512)
        emb = cfg.get("emb", 512)
        hid = cfg.get("hidden", 512)
        att = cfg.get("attn", 512)
        self.pad_id = pad_id
        self.lambda_attn = cfg.get("lambda_attn", 1.0)

        self.proj = nn.Sequential(nn.Linear(feat_dim, d), nn.LayerNorm(d))
        self.init_h = nn.Linear(d, hid)
        self.init_c = nn.Linear(d, hid)
        # e = wᵀ tanh(W_e·enc + W_h·h)
        self.att_enc = nn.Linear(d, att)
        self.att_h = nn.Linear(hid, att)
        self.att_w = nn.Linear(att, 1)
        self.beta = nn.Linear(hid, d)
        self.embed = nn.Embedding(vocab_size, emb, padding_idx=pad_id)
        self.cell = nn.LSTMCell(emb + d, hid)
        self.dropout = nn.Dropout(cfg.get("dropout", 0.5))
        self.out = nn.Linear(hid, vocab_size)

    def init_state(self, feats: torch.Tensor) -> Dict[str, torch.Tensor]:
        enc = self.proj(feats)
        mean = enc.mean(dim=1)
        return {"enc": enc, "h": torch.tanh(self.init_h(mean)), "c": torch.tanh(self.init_c(mean))}

    def _step(self, y, enc, enc_att, h, c) -> Tuple[torch.Tensor, ...]:
        e = self.att_w(torch.tanh(enc_att + self.att_h(h).unsqueeze(1))).squeeze(-1)  # [B, T]
        alpha = e.softmax(dim=-1)
        z = (alpha.unsqueeze(-1) * enc).sum(dim=1)
        z = torch.sigmoid(self.beta(h)) * z
        h, c = self.cell(torch.cat([self.embed(y), z], dim=-1), (h, c))
        return self.out(self.dropout(h)), h, c, alpha

    def forward(self, feats: torch.Tensor, tokens: torch.Tensor) -> Dict[str, torch.Tensor]:
        state = self.init_state(feats)
        enc, h, c = state["enc"], state["h"], state["c"]
        enc_att = self.att_enc(enc)
        logits, alphas = [], []
        for t in range(tokens.size(1) - 1):
            lg, h, c, a = self._step(tokens[:, t], enc, enc_att, h, c)
            logits.append(lg)
            alphas.append(a)
        logits = torch.stack(logits, dim=1)  # [B, L-1, V]
        alphas = torch.stack(alphas, dim=1)  # [B, L-1, T]
        # Doubly stochastic: chỉ cộng các bước có nhãn thật (không phải pad)
        mask = (tokens[:, 1:] != self.pad_id).unsqueeze(-1).to(alphas.dtype)
        aux = ((1.0 - (alphas * mask).sum(dim=1)) ** 2).sum(dim=1).mean()
        return {"logits": logits, "aux_loss": self.lambda_attn * aux}

    def step(self, prefix: torch.Tensor, state: Dict[str, torch.Tensor]):
        enc = state["enc"]
        lg, h, c, a = self._step(prefix[:, -1], enc, self.att_enc(enc), state["h"], state["c"])
        return F.log_softmax(lg.float(), dim=-1), {"enc": enc, "h": h, "c": c}, a
