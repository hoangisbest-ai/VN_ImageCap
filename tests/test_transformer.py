"""Kiểm thử bắt buộc cho Transformer decoder (HUONG_DAN_C mục 5): eval mode, fp32."""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.models import build_model
from src.models.transformer_decoder import MultiHeadAttention

CFG = {"type": "transformer", "d_model": 32, "layers": 2, "heads": 4, "ffn": 64, "dropout": 0.1}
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


def test_build_model_dispatches_transformer():
    model, _, _ = _setup()
    assert type(model).__name__ == "TransformerDecoder"


def test_forward_shape_and_zero_aux():
    model, feats, tokens = _setup()
    out = model(feats, tokens)
    assert out["logits"].shape == (3, tokens.size(1) - 1, V)
    assert out["aux_loss"].dim() == 0
    assert out["aux_loss"].item() == 0.0


def test_causality():
    """Đổi token ở vị trí j không được làm đổi logits ở các vị trí trước j."""
    model, feats, tokens = _setup()
    j = 3
    changed = tokens.clone()
    changed[:, j] = 42
    with torch.no_grad():
        a = model(feats, tokens)["logits"]
        b = model(feats, changed)["logits"]
    assert torch.allclose(a[:, :j], b[:, :j], atol=1e-6)
    assert not torch.allclose(a[:, j], b[:, j], atol=1e-6)  # vị trí j thì phải đổi


def test_trailing_pad_changes_nothing():
    """Nối pad vào cuối không làm đổi logits ở các vị trí thật.

    Nới lên 1e-4 vì đổi độ dài chuỗi là đổi shape matmul, sai số float32 thuần
    (đo được 3.8e-6 trên logits biên độ ~37, tức ~1e-7 tương đối). Tính chất thật
    — pad không rò rỉ thông tin — được chốt bằng phép so khớp tuyệt đối bên dưới.
    """
    model, feats, tokens = _setup()
    padded = torch.cat([tokens, torch.zeros(3, 3, dtype=torch.long)], dim=1)
    with torch.no_grad():
        a = model(feats, tokens)["logits"]
        b = model(feats, padded)["logits"]
    assert torch.allclose(a, b[:, : tokens.size(1) - 1], atol=1e-4)


def test_pad_content_cannot_leak():
    """Đổi nội dung ô pad không đổi logits ở các vị trí thật, dù chỉ một bit.

    Chỉ so các vị trí thật: logits tại chính ô pad dĩ nhiên đổi (vị trí đó nhìn
    thấy embedding của chính nó), nhưng loss đã bỏ qua chúng.
    """
    model, feats, tokens = _setup()
    real = tokens.size(1) - 1
    padded = torch.cat([tokens, torch.zeros(3, 3, dtype=torch.long)], dim=1)
    noisy = padded.clone()
    noisy[:, tokens.size(1) :] = torch.tensor([33, 44, 11])
    with torch.no_grad():
        a = model(feats, padded)["logits"][:, :real]
        b = model(feats, noisy)["logits"][:, :real]
    assert torch.equal(a, b)


def test_step_matches_forward():
    """Gọi step lần lượt trên prefix phải cho logits khớp forward (sai số <= 1e-4)."""
    model, feats, tokens = _setup()
    with torch.no_grad():
        ref = F.log_softmax(model(feats, tokens)["logits"].float(), dim=-1)
        state = model.init_state(feats)
        for t in range(tokens.size(1) - 1):
            logp, state, attn = model.step(tokens[:, : t + 1], state)
            assert torch.allclose(logp, ref[:, t], atol=1e-4)
            assert attn.shape == (3, T)
            assert torch.allclose(attn.sum(-1), torch.ones(3), atol=1e-5)


def test_output_weights_tied_to_embedding():
    model, _, _ = _setup()
    assert model.out.weight is model.embed.weight


def test_attention_mask_blocks_future():
    """MultiHeadAttention: ô bị mask phải có trọng số đúng bằng 0."""
    torch.manual_seed(0)
    mha = MultiHeadAttention(32, 4, dropout=0.0).eval()
    x = torch.randn(2, 5, 32)
    causal = torch.ones(5, 5, dtype=torch.bool).tril().view(1, 1, 5, 5)
    with torch.no_grad():
        _, w = mha(x, x, causal)
    assert w.shape == (2, 4, 5, 5)
    assert torch.allclose(w.sum(-1), torch.ones(2, 4, 5), atol=1e-5)
    assert (w.masked_select(~causal.expand_as(w)) == 0).all()


@pytest.mark.parametrize("n_tokens,grid", [(49, 7), (50, 7), (196, 14), (197, 14)])
def test_cross_attention_feeds_plot_attention(n_tokens, grid):
    """Bản đồ cross-attention phải dựng được lưới vuông cho cả 3 encoder (ngày 13-14).

    resnet50 49, clip_b32 50 (1 CLS + 49), clip_b16 197 (1 CLS + 196).
    """
    from scripts.plot_attention import attention_grid
    from src.decoding.search import greedy_decode

    torch.manual_seed(0)
    model = build_model(CFG, feat_dim=D, vocab_size=V).eval()
    feats = torch.randn(1, n_tokens, D)
    seqs, attns = greedy_decode(model, feats, 8, 1, 2, return_attn=True)
    assert attns[0].shape == (len(seqs[0]), n_tokens)
    assert attention_grid(attns[0]).shape == (len(seqs[0]), grid, grid)


def test_decodes_with_beam_search():
    """Beam search của G6 phải chạy thẳng với state {"mem"} mà không sửa gì."""
    from src.decoding.search import beam_search, greedy_decode

    model, feats, _ = _setup()
    assert beam_search(model, feats, 1, 10, 1, 2) == greedy_decode(model, feats, 10, 1, 2)
    batched = beam_search(model, feats, 3, 10, 1, 2)
    alone = [beam_search(model, feats[i : i + 1], 3, 10, 1, 2)[0] for i in range(3)]
    assert batched == alone
