import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.decoding.search import beam_search, greedy_decode
from src.models import build_model
from src.train import greedy_fallback

CFG = {"type": "lstm", "d_model": 32, "emb": 16, "hidden": 24, "attn": 20, "dropout": 0.5, "lambda_attn": 1.0}
V, D, T = 50, 40, 7
BOS, EOS = 1, 2


def _lstm(batch=3, seed=0):
    torch.manual_seed(seed)
    model = build_model(CFG, feat_dim=D, vocab_size=V).eval()
    return model, torch.randn(batch, T, D)


# ----- Decoder tí hon để bẫy greedy -----------------------------------------
# Từ vựng: 0 <pad>, 1 <bos>, 2 <eos>, 3 A, 4 B.
# Greedy chọn A (0.6 > 0.4) rồi kẹt ở nhánh tệ; đi B tuy xác suất đầu thấp hơn
# nhưng tổng lại cao hơn: 0.4 × 1.0 = 0.40 > 0.6 × 0.55 = 0.33.
TOY_V = 5
TOY_NEXT = {
    1: {3: 0.6, 4: 0.4},    # sau <bos>
    3: {2: 0.55, 3: 0.45},  # sau A: dừng, hoặc lặp lại A
    4: {2: 1.0},            # sau B: chỉ có thể dừng
    2: {2: 1.0},            # sau <eos>: đứng yên
}


class ToyModel:
    """Decoder cố định theo hợp đồng G5, không phụ thuộc feats."""

    def init_state(self, feats):
        return {"enc": feats}

    def step(self, prefix, state):
        prev = prefix[:, -1]
        probs = torch.full((prefix.size(0), TOY_V), 1e-12)
        for i, p in enumerate(prev.tolist()):
            # Tia rác (<pad>…) vẫn có thể lọt vào beam, cho nó dừng ngay
            for tok, pr in TOY_NEXT.get(int(p), {2: 1.0}).items():
                probs[i, tok] = pr
        attn = torch.full((prefix.size(0), state["enc"].size(1)), 1.0 / state["enc"].size(1))
        return probs.log(), {"enc": state["enc"]}, attn


def _toy_feats(batch=2):
    return torch.zeros(batch, T, 1)


def toy_logprob(seq):
    """Tổng log-prob của chuỗi (kể cả <eos> cuối) theo bảng TOY_NEXT."""
    prev, total = BOS, 0.0
    for tok in list(seq) + [EOS]:
        total += math.log(TOY_NEXT.get(prev, {EOS: 1.0}).get(tok, 1e-12))
        prev = tok
    return total


# ----- greedy ----------------------------------------------------------------
def test_greedy_matches_train_fallback():
    """Bản thật phải thay được greedy_fallback trong train.py mà không đổi kết quả."""
    model, feats = _lstm()
    assert greedy_decode(model, feats, 32, BOS, EOS) == greedy_fallback(model, feats, 32, BOS, EOS)


def test_greedy_strips_bos_and_eos():
    model, feats = _lstm()
    for seq in greedy_decode(model, feats, 32, BOS, EOS):
        assert EOS not in seq
        assert len(seq) <= 31  # max_len gồm cả <bos>


def test_greedy_attn_shapes_and_sums():
    """plot_attention.py cần đúng một hàng α cho mỗi token sinh ra."""
    model, feats = _lstm()
    seqs, attns = greedy_decode(model, feats, 32, BOS, EOS, return_attn=True)
    assert len(attns) == len(seqs)
    for seq, att in zip(seqs, attns):
        assert att.shape == (len(seq), T)
        if len(seq):
            assert torch.allclose(att.sum(-1), torch.ones(len(seq)), atol=1e-5)


# ----- beam ------------------------------------------------------------------
def test_beam1_equals_greedy():
    model, feats = _lstm()
    assert beam_search(model, feats, 1, 32, BOS, EOS) == greedy_decode(model, feats, 32, BOS, EOS)


def test_beam_escapes_greedy_trap():
    model, feats = ToyModel(), _toy_feats()
    assert greedy_decode(model, feats, 8, BOS, EOS) == [[3], [3]]       # A rồi dừng
    assert beam_search(model, feats, 3, 8, BOS, EOS) == [[4], [4]]      # B rồi dừng, tổng cao hơn


def test_beam_never_scores_below_greedy():
    """Với alpha = 0, beam phải tìm được chuỗi có log-prob >= greedy."""
    model, feats = ToyModel(), _toy_feats(1)
    greedy_seq = greedy_decode(model, feats, 8, BOS, EOS)[0]
    for k in (2, 3, 4):
        assert toy_logprob(beam_search(model, feats, k, 8, BOS, EOS)[0]) >= toy_logprob(greedy_seq)


def test_beam_batch_is_independent():
    """Lỗi trộn chỉ số giữa các tia/mẫu sẽ lộ ra ở đây."""
    model, feats = _lstm(batch=4, seed=3)
    batched = beam_search(model, feats, 3, 20, BOS, EOS)
    alone = [beam_search(model, feats[i : i + 1], 3, 20, BOS, EOS)[0] for i in range(4)]
    assert batched == alone


def test_length_penalty_favours_longer():
    """alpha > 0 chia cho len**alpha nên câu dài bớt bị thiệt."""
    model, feats = ToyModel(), _toy_feats(1)
    short = beam_search(model, feats, 4, 6, BOS, EOS, alpha=0.0)[0]
    long_ = beam_search(model, feats, 4, 6, BOS, EOS, alpha=1.0)[0]
    assert len(long_) > len(short)


def test_beam_respects_max_len_and_eos():
    """HUONG_DAN_C mục 5: không có token nào sau <eos>, độ dài không vượt max_len."""
    model, feats = _lstm(batch=3, seed=1)
    for max_len in (4, 12, 32):
        for seq in beam_search(model, feats, 3, max_len, BOS, EOS):
            assert EOS not in seq
            assert len(seq) <= max_len - 1


def test_beam_rejects_zero():
    model, feats = _lstm(batch=1)
    try:
        beam_search(model, feats, 0, 10, BOS, EOS)
    except ValueError:
        return
    raise AssertionError("beam_size = 0 phải báo ValueError")
