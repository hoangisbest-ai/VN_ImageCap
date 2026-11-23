from typing import Dict, List, Union

from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.rouge.rouge import Rouge

from src.tokenizers.normalize import normalize

def caption_metrics(
    preds: Dict[str, Union[str, List[str]]],
    refs: Dict[str, List[str]],
) -> Dict[str, float]:
    gts = {}
    res = {}

    for img_id, pred in preds.items():
        if img_id not in refs:
            continue
        pred_text = pred[0] if isinstance(pred, list) else pred
        # Chấm theo âm tiết sau khi chuẩn hóa G8
        res[img_id] = [normalize(pred_text)]
        gts[img_id] = [normalize(r) for r in refs[img_id] if normalize(r)]

    if not res:
        return {"BLEU-1": 0.0, "BLEU-2": 0.0, "BLEU-3": 0.0, "BLEU-4": 0.0, "CIDEr": 0.0, "ROUGE-L": 0.0}

    bleu_scores, _ = Bleu(4).compute_score(gts, res)
    cider_score, _ = Cider().compute_score(gts, res)
    rouge_score, _ = Rouge().compute_score(gts, res)

    # Thang điểm 0 - 100
    return {
        "BLEU-1": float(bleu_scores[0] * 100.0),
        "BLEU-2": float(bleu_scores[1] * 100.0),
        "BLEU-3": float(bleu_scores[2] * 100.0),
        "BLEU-4": float(bleu_scores[3] * 100.0),
        "CIDEr": float(cider_score * 100.0),
        "ROUGE-L": float(rouge_score * 100.0),
    }

