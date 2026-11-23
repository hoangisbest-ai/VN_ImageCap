from pathlib import Path
from typing import Dict, List

from src.tokenizers.base import BaseTokenizer
from src.tokenizers.normalize import normalize

class SyllableTokenizer(BaseTokenizer):
    def __init__(self, vocab: Dict[str, int] = None, kind: str = "syllable", min_freq: int = 5):
        super().__init__(vocab=vocab, kind=kind, min_freq=min_freq)

    def encode(self, text: str) -> List[int]:
        # Tự chuẩn hóa NFC, không thêm bos/eos (chuẩn G3)
        words = normalize(text).split()
        return [self.vocab.get(w, self.unk_id) for w in words]

    def decode(self, ids: List[int]) -> str:
        tokens = []
        for i in ids:
            if i == self.eos_id:
                break
            if i in (self.pad_id, self.bos_id):
                continue
            tokens.append(self.id2token.get(i, self.UNK))
        return " ".join(tokens)

