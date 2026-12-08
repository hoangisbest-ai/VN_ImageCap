"""R2: kiểm tra logic khóa lớp và gom câu mà không cần tải trọng số CLIP thật."""
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.train_retrieval import group_captions, split_text_parameters

N_LAYERS, FREEZE = 12, 6


class FakeTextTower(nn.Module):
    """Đặt tên tham số giống XLM-R trong open_clip: text.transformer.encoder.layer.<i>..."""

    def __init__(self):
        super().__init__()
        self.transformer = nn.Module()
        self.transformer.embeddings = nn.Module()
        self.transformer.embeddings.word_embeddings = nn.Embedding(10, 4)
        self.transformer.encoder = nn.Module()
        self.transformer.encoder.layer = nn.ModuleList(nn.Linear(4, 4) for _ in range(N_LAYERS))
        self.proj = nn.Linear(4, 4)


class FakeClip(nn.Module):
    def __init__(self):
        super().__init__()
        self.text = FakeTextTower()
        self.visual = nn.Linear(4, 4)
        self.logit_scale = nn.Parameter(torch.tensor(0.0))


def test_freezes_image_branch_and_early_layers():
    model = FakeClip()
    groups = split_text_parameters(model, FREEZE)
    state = dict(model.named_parameters())

    # LiT: toàn bộ nhánh ảnh phải khóa
    assert not state["visual.weight"].requires_grad
    # Embedding và 6 lớp đầu khóa
    assert not state["text.transformer.embeddings.word_embeddings.weight"].requires_grad
    for i in range(FREEZE):
        assert not state[f"text.transformer.encoder.layer.{i}.weight"].requires_grad
    # 6 lớp cuối và lớp chiếu mở
    for i in range(FREEZE, N_LAYERS):
        assert state[f"text.transformer.encoder.layer.{i}.weight"].requires_grad
    assert state["text.proj.weight"].requires_grad

    assert len(groups["encoder"]) == (N_LAYERS - FREEZE) * 2  # weight + bias mỗi lớp
    assert len(groups["projection"]) == 2


def test_two_lr_groups_are_disjoint():
    model = FakeClip()
    groups = split_text_parameters(model, FREEZE)
    ids_enc = {id(p) for p in groups["encoder"]}
    ids_proj = {id(p) for p in groups["projection"]}
    assert not (ids_enc & ids_proj)
    assert all(p.requires_grad for p in groups["encoder"] + groups["projection"])


def test_freezing_everything_is_rejected():
    model = FakeClip()
    with pytest.raises(RuntimeError):
        split_text_parameters(model, N_LAYERS + 1)


def test_rejects_model_without_text_branch():
    with pytest.raises(RuntimeError):
        split_text_parameters(nn.Linear(4, 4), FREEZE)


def test_load_r2_rejects_wrong_checkpoint(tmp_path, monkeypatch):
    """Hàm nạp R2 dùng cho đánh giá/demo phải từ chối checkpoint không phải của R2."""
    import src.models.retrieval as retrieval

    monkeypatch.setattr(retrieval, "load_clip", lambda device, pretrained=True: (FakeClip(), None))
    bad = tmp_path / "bad.pt"
    torch.save({"model": {}}, bad)  # checkpoint của caption, không có text_state
    with pytest.raises(ValueError, match="text_state"):
        retrieval.load_r2(bad, torch.device("cpu"))


def test_load_r2_accepts_text_only_state(tmp_path, monkeypatch):
    """text_state chỉ có nhánh văn bản: missing_keys toàn visual.* là đúng, không được báo lỗi."""
    import src.models.retrieval as retrieval

    reference = FakeClip()
    monkeypatch.setattr(retrieval, "load_clip", lambda device, pretrained=True: (FakeClip(), None))
    text_state = {k: v for k, v in reference.state_dict().items()
                  if k.startswith("text") or k == "logit_scale"}
    good = tmp_path / "best.pt"
    torch.save({"text_state": text_state}, good)

    model, _ = retrieval.load_r2(good, torch.device("cpu"))
    assert torch.allclose(model.text.proj.weight, reference.text.proj.weight)


def test_group_captions_buckets_by_image():
    caps = ["a1", "b1", "a2", "c1"]
    per_image = group_captions(caps, [0, 1, 0, 2], n_images=3)
    assert per_image == [["a1", "a2"], ["b1"], ["c1"]]


def test_group_captions_keeps_empty_slots():
    """Ảnh không có câu nào vẫn phải giữ chỗ để chỉ số không lệch."""
    assert group_captions(["x"], [2], n_images=3) == [[], [], ["x"]]
