import json
from pathlib import Path
from typing import Dict, List

class BaseTokenizer:
    PAD = "<pad>"
    BOS = "<bos>"
    EOS = "<eos>"
    UNK = "<unk>"

    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    unk_id: int = 3

    def __init__(self, vocab: Dict[str, int] = None, kind: str = "base", min_freq: int = 1):
        self.kind = kind
        self.min_freq = min_freq
        if vocab is not None:
            self.vocab = vocab
            self.id2token = {v: k for k, v in vocab.items()}
        else:
            self.vocab = {self.PAD: 0, self.BOS: 1, self.EOS: 2, self.UNK: 3}
            self.id2token = {0: self.PAD, 1: self.BOS, 2: self.EOS, 3: self.UNK}

    def __len__(self) -> int:
        return len(self.vocab)

    def encode(self, text: str) -> List[int]:
        tokens = text.lower().split()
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

    def save(self, path: Path | str):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "kind": self.kind,
            "min_freq": self.min_freq,
            "vocab_size": len(self.vocab),
            "vocab": self.vocab,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: Path | str):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if cls is BaseTokenizer:
            kind = data.get("kind", "base")
            if kind in ("syllable", "syllable_rq3"):
                from src.tokenizers.syllable import SyllableTokenizer
                return SyllableTokenizer.load(path)
            elif kind == "word":
                from src.tokenizers.word import WordTokenizer
                return WordTokenizer.load(path)
            elif kind == "bpe":
                from src.tokenizers.bpe import BPETokenizer
                return BPETokenizer.load(path)
        tok = cls(vocab=data["vocab"], kind=data.get("kind", "base"), min_freq=data.get("min_freq", 1))
        return tok

def load_tokenizer(path: Path | str) -> BaseTokenizer:
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    kind = meta.get("kind", "syllable")
    if kind in ("syllable", "syllable_rq3"):
        from src.tokenizers.syllable import SyllableTokenizer
        return SyllableTokenizer.load(path)
    elif kind == "word":
        from src.tokenizers.word import WordTokenizer
        return WordTokenizer.load(path)
    elif kind == "bpe":
        from src.tokenizers.bpe import BPETokenizer
        return BPETokenizer.load(path)
    return BaseTokenizer.load(path)

