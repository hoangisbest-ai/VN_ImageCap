import re
import unicodedata
from typing import Dict, List
from src.tokenizers.base import BaseTokenizer
from src.tokenizers.normalize import normalize_tone

try:
    from pyvi import ViTokenizer
except ImportError:
    ViTokenizer = None

try:
    import underthesea
except ImportError:
    underthesea = None

class WordTokenizer(BaseTokenizer):
    def __init__(self, vocab: Dict[str, int] = None, kind: str = "word", min_freq: int = 5):
        super().__init__(vocab=vocab, kind=kind, min_freq=min_freq)

    @staticmethod
    def tokenize_text(text: str) -> List[str]:
        if not text:
            return []
        text = unicodedata.normalize("NFC", text)
        if ViTokenizer is not None:
            seg = ViTokenizer.tokenize(text)
        elif underthesea is not None:
            seg = underthesea.word_tokenize(text, format="text")
        else:
            seg = text
        seg = normalize_tone(seg.lower())
        tokens = seg.split()
        # Loại bỏ các token chỉ gồm dấu câu, giữ lại từ ghép có dấu '_'
        valid_tokens = [t for t in tokens if re.search(r"[\w]", t)]
        return valid_tokens

    def encode(self, text: str) -> List[int]:
        tokens = self.tokenize_text(text)
        return [self.vocab.get(t, self.unk_id) for t in tokens]

    def decode(self, ids: List[int]) -> str:
        tokens = []
        for i in ids:
            if i == self.eos_id:
                break
            if i in (self.pad_id, self.bos_id):
                continue
            tokens.append(self.id2token.get(i, self.UNK))
        return " ".join(tokens)

