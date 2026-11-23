import re
import unicodedata
from typing import Dict

TONE_CONVERSION_MAP: Dict[str, str] = {
    "oà": "òa", "oá": "óa", "oả": "ỏa", "oã": "õa", "oạ": "ọa",
    "oè": "òe", "oé": "óe", "oẻ": "ỏe", "oẽ": "õe", "oẹ": "ọe",
    "uỳ": "ùy", "uý": "úy", "uỷ": "ủy", "uỹ": "ũy", "uỵ": "ụy",
    "òai": "oài", "óai": "oái", "ỏai": "oải", "õai": "oãi", "ọai": "oại",
    "òay": "oày", "óay": "oáy", "ỏay": "oảy", "õay": "oãy", "ọay": "oạy",
    "òan": "oàn", "óan": "oán", "ỏan": "oản", "õan": "oãn", "ọan": "oạn",
    "òang": "oàng", "óang": "oáng", "ỏang": "oảng", "õang": "oãng", "ọang": "oạng",
    "òac": "oác", "óac": "oác", "ỏac": "oác", "õac": "oác", "ọac": "oạc",
    "òat": "oát", "óat": "oát", "ỏat": "oát", "õat": "oát", "ọat": "oạt",
    "úyt": "uýt", "ùyt": "uỳt", "ủyt": "uỷt", "ũyt": "uỹt", "ụyt": "uỵt",
    "úyn": "uýn", "ùyn": "uỳn", "ủyn": "uỷn", "ũyn": "uỹn", "ụyn": "uỵn",
}

def normalize_tone(text: str) -> str:
    for old, new in TONE_CONVERSION_MAP.items():
        if old in text:
            text = text.replace(old, new)
    return text

def normalize(text: str, unify_tone: bool = True) -> str:
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text).lower().replace("_", " ")
    if unify_tone:
        text = normalize_tone(text)
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())
