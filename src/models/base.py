"""Interface G5 cho mọi decoder (mảng C định nghĩa; B và C cài đặt).

Bản tối thiểu do mảng B viết đúng theo PLAN.md (G5) để LSTM có lớp cha.
Mảng C giữ quyền sửa file này.
"""
from typing import Dict, Optional, Tuple

import torch
from torch import nn


class CaptionModel(nn.Module):
    """Decoder sinh caption từ đặc trưng ảnh.

    Mọi decoder chiếu đặc trưng ảnh bằng Linear(D, 512) rồi LayerNorm.
    """

    def forward(self, feats: torch.Tensor, tokens: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Teacher forcing.

        feats:  float [B, T, D]
        tokens: long  [B, L], gồm bos ... eos, pad bằng 0
        Trả {"logits": [B, L-1, V], "aux_loss": scalar}; logits[:, t] dự đoán tokens[:, t+1].
        """
        raise NotImplementedError

    def init_state(self, feats: torch.Tensor) -> Dict[str, torch.Tensor]:
        """feats [B, T, D] -> state. Mọi tensor có chiều batch đứng đầu (beam search dùng index_select)."""
        raise NotImplementedError

    def step(
        self, prefix: torch.Tensor, state: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Optional[torch.Tensor]]:
        """prefix long [B, t], bắt đầu bằng bos.

        Trả (log_probs [B, V], state mới, attn [B, T] hoặc None).
        """
        raise NotImplementedError
