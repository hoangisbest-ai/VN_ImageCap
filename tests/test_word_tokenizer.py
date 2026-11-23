import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.tokenizers.base import BaseTokenizer, load_tokenizer
from src.tokenizers.normalize import normalize
from src.tokenizers.word import WordTokenizer

def test_special_ids():
    tok = WordTokenizer()
    assert tok.pad_id == 0
    assert tok.bos_id == 1
    assert tok.eos_id == 2
    assert tok.unk_id == 3
    assert tok.vocab[BaseTokenizer.PAD] == 0
    assert tok.vocab[BaseTokenizer.BOS] == 1
    assert tok.vocab[BaseTokenizer.EOS] == 2
    assert tok.vocab[BaseTokenizer.UNK] == 3

def test_compound_words():
    text = "Người đàn ông đang đạp xe trên đường phố."
    words = WordTokenizer.tokenize_text(text)
    # pyvi nhóm các từ ghép với ký tự gạch dưới '_'
    assert any("_" in w for w in words)
    assert "đàn_ông" in words or "đường_phố" in words

def test_roundtrip_consistency():
    sentences = [
        "Một người đàn ông đang đạp xe trên đường phố.",
        "Cô gái trẻ đang ngồi đọc sách trong công viên.",
        "Những đứa trẻ đang chơi bóng đá dưới trời mưa.",
        "Hai chú mèo trắng đang ngủ say trên chiếc ghế sofa màu đỏ.",
        "Một đĩa thức ăn ngon lành được bày biện trên bàn tiệc.",
    ]

    # Xây dựng từ vựng đầy đủ từ các câu mẫu
    all_tokens = []
    for s in sentences:
        all_tokens.extend(WordTokenizer.tokenize_text(s))

    vocab = {
        WordTokenizer.PAD: 0,
        WordTokenizer.BOS: 1,
        WordTokenizer.EOS: 2,
        WordTokenizer.UNK: 3,
    }
    for w in set(all_tokens):
        if w not in vocab:
            vocab[w] = len(vocab)

    tok = WordTokenizer(vocab=vocab)

    match_count = 0
    for s in sentences:
        enc = tok.encode(s)
        dec = tok.decode(enc)
        # Chuẩn hóa cả 2 chuỗi (normalize đổi '_' thành khoảng trắng)
        if normalize(dec) == normalize(s):
            match_count += 1

    ratio = match_count / len(sentences)
    assert ratio >= 0.99, f"Tỷ lệ khớp phải >= 99%, thực tế: {ratio:.2%}"

def test_save_and_load(tmp_path):
    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3, "người": 4, "đàn_ông": 5}
    tok = WordTokenizer(vocab=vocab, min_freq=5)
    save_path = tmp_path / "tok_word.json"
    tok.save(save_path)

    loaded = load_tokenizer(save_path)
    assert isinstance(loaded, WordTokenizer)
    assert loaded.kind == "word"
    assert loaded.min_freq == 5
    assert loaded.encode("Người đàn ông") == [4, 5]

if __name__ == "__main__":
    test_special_ids()
    test_compound_words()
    test_roundtrip_consistency()
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        test_save_and_load(Path(td))
    print("[V] test_word_tokenizer.py PASSED!")

