import json
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Union
import sentencepiece as spm

from src.tokenizers.base import BaseTokenizer
from src.tokenizers.normalize import normalize

class BPETokenizer(BaseTokenizer):
    def __init__(
        self,
        model_path: Optional[Union[Path, str]] = None,
        vocab: Optional[Dict[str, int]] = None,
        kind: str = "bpe",
        min_freq: int = 1,
    ):
        super().__init__(vocab=vocab, kind=kind, min_freq=min_freq)
        self.sp = spm.SentencePieceProcessor()
        self.model_path = None
        if model_path is not None and Path(model_path).exists():
            self.model_path = Path(model_path)
            self.sp.load(str(self.model_path))
            if vocab is None:
                self.vocab = {self.sp.id_to_piece(i): i for i in range(len(self.sp))}
                self.id2token = {i: p for p, i in self.vocab.items()}

    def encode(self, text: str) -> List[int]:
        norm_text = normalize(text)
        return self.sp.encode_as_ids(norm_text)

    def decode(self, ids: List[int]) -> str:
        clean_ids = [i for i in ids if i not in (self.pad_id, self.bos_id, self.eos_id)]
        raw_text = self.sp.decode_ids(clean_ids)
        return " ".join(raw_text.replace("\u2581", " ").split())

    @classmethod
    def train(
        cls,
        sentences: Iterable[str],
        model_prefix: Union[Path, str] = "artifacts/tok_bpe",
        vocab_size: int = 3000,
    ) -> "BPETokenizer":
        model_prefix = Path(model_prefix)
        model_prefix.parent.mkdir(parents=True, exist_ok=True)

        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as f:
            for s in sentences:
                norm_s = normalize(s)
                if norm_s:
                    f.write(norm_s + "\n")
            temp_path = f.name

        spm.SentencePieceTrainer.train(
            input=temp_path,
            model_prefix=str(model_prefix),
            vocab_size=vocab_size,
            model_type="bpe",
            character_coverage=1.0,
            pad_id=0,
            bos_id=1,
            eos_id=2,
            unk_id=3,
            pad_piece="<pad>",
            bos_piece="<bos>",
            eos_piece="<eos>",
            unk_piece="<unk>",
        )

        Path(temp_path).unlink(missing_ok=True)

        model_file = Path(f"{model_prefix}.model")
        tok = cls(model_path=model_file, kind="bpe")

        json_path = Path(f"{model_prefix}.json")
        payload = {
            "kind": "bpe",
            "vocab_size": len(tok.vocab),
            "model_file": model_file.name,
            "vocab": tok.vocab,
            "special_tokens": {"pad": "<pad>", "bos": "<bos>", "eos": "<eos>", "unk": "<unk>"},
        }
        with open(json_path, "w", encoding="utf-8") as jf:
            json.dump(payload, jf, ensure_ascii=False, indent=2)

        return tok

    @classmethod
    def load(cls, path: Union[Path, str]) -> "BPETokenizer":
        path = Path(path)
        if path.suffix == ".model":
            return cls(model_path=path)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        model_file = path.parent / data.get("model_file", f"{path.stem}.model")
        return cls(model_path=model_file, vocab=data.get("vocab"), kind=data.get("kind", "bpe"))
