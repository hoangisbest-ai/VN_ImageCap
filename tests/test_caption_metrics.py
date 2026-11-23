import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.eval.caption_metrics import caption_metrics

def test_caption_metrics_perfect_match():
    refs = {
        "img1": ["con mèo đang ngủ trên chiếc ghế màu xanh", "chú mèo nằm ngủ trên ghế"],
        "img2": ["hai đứa trẻ đang đá bóng trên bãi cỏ", "trẻ con chơi đá bóng ngoài sân"],
        "img3": ["người phụ nữ đang nấu ăn trong gian bếp", "cô gái làm bếp trong nhà"]
    }
    # Giả thuyết trùng hoàn toàn 1 câu tham chiếu
    preds_perfect = {
        "img1": "con mèo đang ngủ trên chiếc ghế màu xanh",
        "img2": "hai đứa trẻ đang đá bóng trên bãi cỏ",
        "img3": "người phụ nữ đang nấu ăn trong gian bếp"
    }
    scores_perfect = caption_metrics(preds_perfect, refs)
    assert abs(scores_perfect["BLEU-4"] - 100.0) < 1e-4
    assert abs(scores_perfect["ROUGE-L"] - 100.0) < 1e-4
    assert scores_perfect["CIDEr"] > 0.0

    # Giả thuyết ngẫu nhiên / lệch nghĩa
    preds_random = {
        "img1": "chiếc xe tải màu đỏ chạy trên đường cao tốc",
        "img2": "máy bay đang cất cánh lên bầu trời",
        "img3": "con thuyền buồm trôi trên dòng sông"
    }
    scores_random = caption_metrics(preds_random, refs)
    assert scores_perfect["CIDEr"] > scores_random["CIDEr"]

def test_invariance_to_case_and_punctuation():
    refs = {
        "img1": ["con mèo đang ngủ trên ghế"],
        "img2": ["hai đứa trẻ đá bóng"],
        "img3": ["người phụ nữ nấu ăn"]
    }
    preds_clean = {
        "img1": "con mèo đang ngủ trên ghế",
        "img2": "hai đứa trẻ đá bóng",
        "img3": "người phụ nữ nấu ăn"
    }
    preds_noisy = {
        "img1": "Con Mèo, Đang Ngủ Trên Ghế!!!",
        "img2": "HAI ĐỨA TRẺ ĐÁ BÓNG...",
        "img3": "Người phụ nữ, nấu ăn?"
    }
    scores_clean = caption_metrics(preds_clean, refs)
    scores_noisy = caption_metrics(preds_noisy, refs)

    for metric in ["BLEU-1", "BLEU-4", "CIDEr", "ROUGE-L"]:
        assert abs(scores_clean[metric] - scores_noisy[metric]) < 1e-5

if __name__ == "__main__":
    test_caption_metrics_perfect_match()
    test_invariance_to_case_and_punctuation()
    print("[V] test_caption_metrics.py PASSED!")
