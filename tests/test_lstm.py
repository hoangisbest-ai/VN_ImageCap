import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.models import build_model

CFG = {"type": "lstm", "d_model": 32, "emb": 16, "hidden": 24, "attn": 20, "dropout": 0.5, "lambda_attn": 1.0}
V, D, T = 50, 40, 7


def _setup():
    torch.manual_seed(0)
    model = build_model(CFG, feat_dim=D, vocab_size=V).eval()
    feats = torch.randn(3, T, D)
    tokens = torch.tensor([
        [1, 5, 6, 7, 8, 2, 0],
        [1, 9, 2, 0, 0, 0, 0],
        [1, 10, 11, 12, 13, 14, 2],
    ])
    return model, feats, tokens


def test_forward_shape_and_aux():
    model, feats, tokens = _setup()
    out = model(feats, tokens)
    assert out["logits"].shape == (3, tokens.size(1) - 1, V)
    assert out["aux_loss"].dim() == 0
    assert out["aux_loss"].item() >= 0


def test_step_matches_forward_and_alpha_sums_to_one():
    model, feats, tokens = _setup()
    with torch.no_grad():
        ref = F.log_softmax(model(feats, tokens)["logits"], dim=-1)
        state = model.init_state(feats)
        for t in range(tokens.size(1) - 1):
            logp, state, alpha = model.step(tokens[:, : t + 1], state)
            assert torch.allclose(logp, ref[:, t], atol=1e-4)
            assert alpha.shape == (3, T)
            assert torch.allclose(alpha.sum(-1), torch.ones(3), atol=1e-5)


def test_trailing_pad_changes_nothing():
    model, feats, tokens = _setup()
    padded = torch.cat([tokens, torch.zeros(3, 3, dtype=torch.long)], dim=1)
    with torch.no_grad():
        a = model(feats, tokens)
        b = model(feats, padded)
    assert torch.allclose(a["logits"], b["logits"][:, : tokens.size(1) - 1], atol=1e-6)
    assert torch.allclose(a["aux_loss"], b["aux_loss"], atol=1e-6)
