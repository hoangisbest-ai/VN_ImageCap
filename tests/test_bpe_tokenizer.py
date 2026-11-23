import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.tokenizers.base import BaseTokenizer, load_tokenizer
from src.tokenizers.bpe import BPETokenizer
from src.tokenizers.normalize import normalize

def test_bpe_training_and_special_ids():
    sentences = [
        "Một người đàn ông đang đạp xe trên đường phố.",
        "Cô gái trẻ đang ngồi đọc sách trong công viên xanh mát.",
        "Những đứa trẻ đang vui vẻ chơi bóng đá dưới cơn mưa rào.",
        "Hai chú mèo trắng đang ngủ say sưa trên chiếc ghế sofa màu đỏ.",
        "Một đĩa thức ăn ngon lành và bắt mắt được bày biện trên bàn tiệc.",
        "Bầu trời mùa thu trong xanh với những đám mây trắng lơ lửng.",
    ]

    with tempfile.TemporaryDirectory() as td:
        model_prefix = Path(td) / "test_bpe"
        tok = BPETokenizer.train(sentences, model_prefix=model_prefix, vocab_size=60)

        assert tok.pad_id == 0
        assert tok.bos_id == 1
        assert tok.eos_id == 2
        assert tok.unk_id == 3
        assert tok.vocab["<pad>"] == 0
        assert tok.vocab["<bos>"] == 1
        assert tok.vocab["<eos>"] == 2
        assert tok.vocab["<unk>"] == 3

        # Test encode & decode
        test_sent = "người đàn ông đang đạp xe"
        ids = tok.encode(test_sent)
        assert len(ids) > 0
        decoded = tok.decode(ids)
        assert normalize(decoded) == normalize(test_sent)

        # Test load_tokenizer từ json
        json_file = Path(td) / "test_bpe.json"
        loaded = load_tokenizer(json_file)
        assert isinstance(loaded, BPETokenizer)
        assert loaded.kind == "bpe"
        assert loaded.encode(test_sent) == ids

if __name__ == "__main__":
    test_bpe_training_and_special_ids()
    print("[V] test_bpe_tokenizer.py PASSED!")

