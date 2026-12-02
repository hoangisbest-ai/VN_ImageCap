"""Phần tính toán của scripts/retrieval_analysis.py (không cần trọng số CLIP)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.retrieval_analysis import flags, ranks_of, recall_by_length


def test_ranks_of_finds_correct_image():
    # câu 0 đúng ảnh 1 (điểm cao nhất -> hạng 1); câu 1 đúng ảnh 0 (điểm thấp nhất -> hạng 3)
    sim = np.array([[0.1, 0.9, 0.5], [0.2, 0.8, 0.5]], dtype=np.float32)
    assert ranks_of(sim, np.array([1, 0])).tolist() == [1, 3]


def test_ranks_of_handles_perfect_and_worst():
    sim = np.eye(4, dtype=np.float32)
    assert ranks_of(sim, np.arange(4)).tolist() == [1, 1, 1, 1]


def test_recall_by_length_buckets():
    captions = [
        "một con mèo",                                             # 3 âm tiết -> nhóm 1
        " ".join(["từ"] * 15),                                     # 15 -> nhóm 2
        " ".join(["từ"] * 25),                                     # 25 -> nhóm 3
        " ".join(["từ"] * 12),                                     # 12 -> nhóm 2
    ]
    rows = recall_by_length(captions, np.array([1, 5, 1, 1]))
    assert [r[1] for r in rows] == [1, 2, 1]          # số câu mỗi nhóm
    assert rows[0][2] == 100.0                         # nhóm 1: 1/1 đúng
    assert rows[1][2] == 50.0                          # nhóm 2: 1/2 đúng
    assert rows[2][2] == 100.0


def test_recall_by_length_empty_bucket():
    rows = recall_by_length(["một con mèo"], np.array([1]))
    assert rows[1] == ("11-20 âm tiết", 0, None)


def test_flags_detect_categories():
    f = flags("hai cô gái mặc áo dài màu đỏ")
    assert f["đếm"] and f["màu"] and f["từ VN"]
    assert f["dài"] == 8


def test_flags_match_whole_syllables_only():
    """'chợ' không được khớp 'chợt', 'ba' không khớp 'bàn'."""
    f = flags("anh ta chợt nhìn chiếc bàn")
    assert not f["từ VN"]
    assert not f["đếm"]
