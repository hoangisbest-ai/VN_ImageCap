import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.tokenizers.base import BaseTokenizer, load_tokenizer
from src.tokenizers.normalize import normalize
from src.tokenizers.syllable import SyllableTokenizer

def test_special_ids():
    tok = SyllableTokenizer()
    assert tok.pad_id == 0
    assert tok.bos_id == 1
    assert tok.eos_id == 2
    assert tok.unk_id == 3
    assert tok.vocab[BaseTokenizer.PAD] == 0
    assert tok.vocab[BaseTokenizer.BOS] == 1
    assert tok.vocab[BaseTokenizer.EOS] == 2
    assert tok.vocab[BaseTokenizer.UNK] == 3

def test_encode_decode_roundtrip():
    vocab = {
        BaseTokenizer.PAD: 0,
        BaseTokenizer.BOS: 1,
        BaseTokenizer.EOS: 2,
        BaseTokenizer.UNK: 3,
        "con": 4, "mèo": 5, "đang": 6, "ngủ": 7, "trên": 8, "bàn": 9
    }
    tok = SyllableTokenizer(vocab=vocab)
    text = "Con mèo, đang ngủ trên bàn!"
    encoded = tok.encode(text)

    # encode không thêm bos/eos (chuẩn G3)
    assert tok.bos_id not in encoded
    assert tok.eos_id not in encoded
    assert encoded == [4, 5, 6, 7, 8, 9]

    # decode khớp normalize
    decoded = tok.decode(encoded)
    assert decoded == normalize(text)

def test_unknown_words():
    vocab = {
        BaseTokenizer.PAD: 0,
        BaseTokenizer.BOS: 1,
        BaseTokenizer.EOS: 2,
        BaseTokenizer.UNK: 3,
        "con": 4, "chó": 5
    }
    tok = SyllableTokenizer(vocab=vocab)
    text = "con sư tử"
    encoded = tok.encode(text)
    assert encoded == [4, tok.unk_id, tok.unk_id]

def test_save_and_load(tmp_path):
    vocab = {
        BaseTokenizer.PAD: 0, BaseTokenizer.BOS: 1,
        BaseTokenizer.EOS: 2, BaseTokenizer.UNK: 3,
        "xe": 4, "máy": 5
    }
    tok = SyllableTokenizer(vocab=vocab)
    save_path = Path("artifacts/test_tok.json")
    tok.save(save_path)

    loaded = load_tokenizer(save_path)
    assert isinstance(loaded, SyllableTokenizer)
    assert len(loaded) == len(tok)
    assert loaded.encode("xe máy") == [4, 5]

    if save_path.exists():
        save_path.unlink()

if __name__ == "__main__":
    test_special_ids()
    test_encode_decode_roundtrip()
    test_unknown_words()
    test_save_and_load(Path("artifacts"))
    print("[V] test_tokenizers.py PASSED!")

