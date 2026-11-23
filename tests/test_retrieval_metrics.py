import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest
import torch
from src.eval.retrieval_metrics import retrieval_metrics

def test_perfect_retrieval():
    # 5 ảnh, mỗi ảnh 2 câu (10 câu tổng cộng)
    num_images = 5
    captions_per_img = 2
    txt2img = np.repeat(np.arange(num_images), captions_per_img)

    sim = np.zeros((len(txt2img), num_images), dtype=np.float32)
    for i, img_idx in enumerate(txt2img):
        sim[i, img_idx] = 10.0

    scores = retrieval_metrics(sim, txt2img)
    assert scores["t2i_r1"] == 100.0
    assert scores["t2i_r5"] == 100.0
    assert scores["t2i_r10"] == 100.0
    assert scores["i2t_r1"] == 100.0
    assert scores["i2t_r5"] == 100.0
    assert scores["i2t_r10"] == 100.0
    assert scores["mean"] == 100.0

def test_multiple_captions_one_correct():
    txt2img = np.array([0, 0, 1, 1])
    sim = np.array([
        [0.1, 0.7], # câu 0 sai (đoán ảnh 1)
        [0.9, 0.1], # câu 1 đúng (đoán ảnh 0)
        [0.8, 0.2], # câu 2 sai (đoán ảnh 0)
        [0.1, 0.9], # câu 3 đúng (đoán ảnh 1)
    ], dtype=np.float32)

    scores = retrieval_metrics(sim, txt2img)
    assert scores["t2i_r1"] == 50.0
    assert scores["i2t_r1"] == 100.0

def test_random_large_matrix():
    np.random.seed(42)
    num_images = 100
    num_captions = 500
    txt2img = np.random.randint(0, num_images, size=num_captions)
    sim = np.random.randn(num_captions, num_images).astype(np.float32)

    scores = retrieval_metrics(sim, txt2img)
    # R@1 kỳ vọng xấp xỉ 100 / num_images = 1.0% (cho phép dao động 0% - 4%)
    assert 0.0 <= scores["t2i_r1"] <= 4.0

def test_torch_tensor_input():
    txt2img = torch.tensor([0, 1, 2])
    sim = torch.eye(3)
    scores = retrieval_metrics(sim, txt2img)
    assert scores["mean"] == 100.0

if __name__ == "__main__":
    test_perfect_retrieval()
    test_multiple_captions_one_correct()
    test_random_large_matrix()
    test_torch_tensor_input()
    print("[V] test_retrieval_metrics.py PASSED!")
