import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.tokenizers.normalize import normalize, normalize_tone

def test_normalize_case_insensitivity():
    text_lower = "một con mèo đang nằm ngủ"
    text_upper = "MỘT CON MÈO ĐANG NẰM NGỦ"
    text_mixed = "Một Con Mèo Đang Nằm Ngủ"
    assert normalize(text_lower) == normalize(text_upper) == normalize(text_mixed)

def test_normalize_punctuation():
    text_raw = "Một con mèo, đang nằm ngủ trên bàn... Đúng không?!"
    text_clean = "một con mèo đang nằm ngủ trên bàn đúng không"
    assert normalize(text_raw) == text_clean

def test_normalize_underscore():
    text_compound = "căn_nhà cao_tầng ở thành_phố"
    text_separated = "căn nhà cao tầng ở thành phố"
    assert normalize(text_compound) == text_separated

def test_normalize_nfd_to_nfc():
    text_nfc = "Người phụ nữ đang đội nón lá đi chợ"
    text_nfd = unicodedata.normalize("NFD", text_nfc)
    assert text_nfc != text_nfd
    assert normalize(text_nfc) == normalize(text_nfd)

def test_normalize_tone_unification():
    text_old = "toà nhà hoà bình ngoài bến xe buýt"
    text_new = "tòa nhà hòa bình ngoài bến xe buýt"
    assert normalize(text_old) == normalize(text_new)

def test_normalize_whitespace():
    text = "   Một    căn   nhà \t\n đẹp.   "
    expected = "một căn nhà đẹp"
    assert normalize(text) == expected

if __name__ == "__main__":
    test_normalize_case_insensitivity()
    test_normalize_punctuation()
    test_normalize_underscore()
    test_normalize_nfd_to_nfc()
    test_normalize_tone_unification()
    test_normalize_whitespace()
    print("[V] test_normalize.py PASSED!")
