from typing import Dict, Union
import numpy as np

def retrieval_metrics(
    sim: Union[np.ndarray, "torch.Tensor"],
    txt2img: Union[np.ndarray, "torch.Tensor", list],
) -> Dict[str, float]:
    if hasattr(sim, "detach"):
        sim = sim.detach().cpu().numpy()
    if hasattr(txt2img, "detach"):
        txt2img = txt2img.detach().cpu().numpy()

    sim = np.asarray(sim, dtype=np.float32)
    txt2img = np.asarray(txt2img, dtype=np.int64)

    num_captions, num_images = sim.shape

    # 1. Câu -> Ảnh (Text-to-Image)
    t2i_ranks = []
    for i in range(num_captions):
        target = txt2img[i]
        sorted_indices = np.argsort(-sim[i])
        rank = np.where(sorted_indices == target)[0][0] + 1
        t2i_ranks.append(rank)

    t2i_ranks = np.array(t2i_ranks)
    t2i_r1 = float(np.mean(t2i_ranks <= 1) * 100.0)
    t2i_r5 = float(np.mean(t2i_ranks <= 5) * 100.0)
    t2i_r10 = float(np.mean(t2i_ranks <= 10) * 100.0)

    # 2. Ảnh -> Câu (Image-to-Text)
    i2t_ranks = []
    for j in range(num_images):
        matching = np.where(txt2img == j)[0]
        if len(matching) == 0:
            continue
        sorted_indices = np.argsort(-sim[:, j])
        # Vị trí tốt nhất trong các câu đúng của ảnh
        best_rank = min(np.where(sorted_indices == cap_idx)[0][0] + 1 for cap_idx in matching)
        i2t_ranks.append(best_rank)

    i2t_ranks = np.array(i2t_ranks)
    i2t_r1 = float(np.mean(i2t_ranks <= 1) * 100.0) if len(i2t_ranks) > 0 else 0.0
    i2t_r5 = float(np.mean(i2t_ranks <= 5) * 100.0) if len(i2t_ranks) > 0 else 0.0
    i2t_r10 = float(np.mean(i2t_ranks <= 10) * 100.0) if len(i2t_ranks) > 0 else 0.0

    mean_score = float((t2i_r1 + t2i_r5 + t2i_r10 + i2t_r1 + i2t_r5 + i2t_r10) / 6.0)

    return {
        "t2i_r1": t2i_r1,
        "t2i_r5": t2i_r5,
        "t2i_r10": t2i_r10,
        "i2t_r1": i2t_r1,
        "i2t_r5": i2t_r5,
        "i2t_r10": i2t_r10,
        "mean": mean_score,
        "R@1_t2i": t2i_r1,
        "R@5_t2i": t2i_r5,
        "R@10_t2i": t2i_r10,
        "R@1_i2t": i2t_r1,
        "R@5_i2t": i2t_r5,
        "R@10_i2t": i2t_r10,
    }

