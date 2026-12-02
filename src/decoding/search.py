"""Giải mã caption: greedy và beam search (G6, mảng C).

Hai hàm chỉ nói chuyện với decoder qua hợp đồng G5 (`src/models/base.py`):

    init_state(feats)      -> state, mọi tensor có chiều batch đứng đầu
    step(prefix, state)    -> (log_probs [B, V], state mới, attn [B, T] hoặc None)

nên dùng được cho mọi decoder (LSTMAttention, TransformerDecoder) mà không sửa gì.
`src/train.py` và `src/evaluate.py` import trực tiếp từ đây; có file này thì
`greedy_fallback` trong train.py tự động không được dùng nữa.

Cả hai hàm chạy dưới `torch.no_grad()`: chỉ để suy luận, không truyền ngược qua được.
"""
from typing import Dict, List, Sequence, Tuple, Union

import torch

TokenSeq = List[int]


def _trim(row: Sequence[int], eos_id: int) -> TokenSeq:
    """Cắt chuỗi tại <eos> đầu tiên; <eos> và phần sau nó bị bỏ."""
    out: TokenSeq = []
    for tok in row:
        tok = int(tok)
        if tok == eos_id:
            break
        out.append(tok)
    return out


def _select(state: Dict[str, torch.Tensor], idx: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Sắp xếp lại state theo idx trên chiều batch (G5 bảo đảm batch ở chiều 0)."""
    return {k: (v.index_select(0, idx) if torch.is_tensor(v) else v) for k, v in state.items()}


def _penalize(score: float, length: int, alpha: float) -> float:
    """Phạt độ dài: tổng log-prob chia cho len**alpha.

    alpha = 0 giữ nguyên tổng log-prob (beam ngắn được ưu ái, mặc định của dự án);
    alpha > 0 chia cho độ dài nên câu dài đỡ bị phạt.
    """
    if alpha == 0.0:
        return score
    return score / (max(length, 1) ** alpha)


@torch.no_grad()
def greedy_decode(
    model,
    feats: torch.Tensor,
    max_len: int,
    bos_id: int,
    eos_id: int,
    return_attn: bool = False,
) -> Union[List[TokenSeq], Tuple[List[TokenSeq], List[torch.Tensor]]]:
    """Giải mã tham lam: mỗi bước lấy token có log-prob cao nhất.

    feats: [B, T, D]. Trả list B chuỗi token id, đã cắt tại <eos> và không gồm <bos>.

    return_attn=True trả thêm list B tensor α `[số_token, T]` (trên CPU): hàng t là
    attention đã dùng để sinh token t — dạng mà `scripts/plot_attention.py` cần.
    """
    device = feats.device
    bsz = feats.size(0)

    state = model.init_state(feats)
    prefix = torch.full((bsz, 1), bos_id, dtype=torch.long, device=device)
    done = torch.zeros(bsz, dtype=torch.bool, device=device)
    alphas: List[torch.Tensor] = []

    for _ in range(max(max_len - 1, 0)):
        logp, state, attn = model.step(prefix, state)
        if return_attn:
            if attn is None:
                raise ValueError("Decoder không trả attention nên không dùng được return_attn=True")
            alphas.append(attn.float().cpu())
        # Mẫu đã xong bị ép sinh tiếp <eos> để không làm bẩn phần đuôi
        nxt = logp.argmax(dim=-1).masked_fill(done, eos_id)
        prefix = torch.cat([prefix, nxt.unsqueeze(1)], dim=1)
        done |= nxt == eos_id
        if bool(done.all()):
            break

    seqs = [_trim(row, eos_id) for row in prefix[:, 1:].tolist()]
    if not return_attn:
        return seqs

    if not alphas:  # max_len < 2: không sinh được token nào
        return seqs, [torch.zeros(0, feats.size(1)) for _ in range(bsz)]
    att = torch.stack(alphas, dim=1)  # [B, số bước, T]
    return seqs, [att[i, : len(s)] for i, s in enumerate(seqs)]


@torch.no_grad()
def beam_search(
    model,
    feats: torch.Tensor,
    beam_size: int,
    max_len: int,
    bos_id: int,
    eos_id: int,
    alpha: float = 0.0,
) -> List[TokenSeq]:
    """Beam search chạy song song cả batch lẫn các tia.

    feats: [B, T, D]. Trả list B chuỗi token id tốt nhất, đã cắt <eos>, không gồm <bos>.

    Các tia của mọi mẫu được gộp thành một batch `[B*K, …]` xếp theo thứ tự
    (mẫu 0 × K tia, mẫu 1 × K tia, …), nên mỗi bước chỉ tốn đúng một lần gọi
    `model.step`. Tia nào sinh <eos> thì được chốt lại và loại khỏi các bước sau.
    """
    if beam_size < 1:
        raise ValueError(f"beam_size phải >= 1, nhận {beam_size}")
    if beam_size == 1:
        return greedy_decode(model, feats, max_len, bos_id, eos_id)

    device = feats.device
    bsz, k = feats.size(0), beam_size
    neg_inf = float("-inf")

    state = model.init_state(feats)
    state = _select(state, torch.arange(bsz, device=device).repeat_interleave(k))
    prefix = torch.full((bsz * k, 1), bos_id, dtype=torch.long, device=device)

    # Bước đầu chỉ mở từ tia 0; nếu cho cả K tia cùng mở sẽ ra K chuỗi giống hệt nhau
    scores = torch.full((bsz, k), neg_inf, device=device)
    scores[:, 0] = 0.0

    finished: List[List[Tuple[float, TokenSeq]]] = [[] for _ in range(bsz)]
    offset = (torch.arange(bsz, device=device) * k).unsqueeze(1)  # [B, 1]

    for _ in range(max(max_len - 1, 0)):
        logp, state, _ = model.step(prefix, state)  # [B*K, V]
        vocab = logp.size(-1)

        total = (scores.view(-1, 1) + logp).view(bsz, k * vocab)
        top_scores, top_idx = total.topk(k, dim=-1)  # [B, K]
        beam_idx = torch.div(top_idx, vocab, rounding_mode="floor")  # tia nguồn
        token_idx = top_idx % vocab  # token vừa chọn

        rows = (beam_idx + offset).view(-1)  # [B*K] chỉ số hàng trong batch gộp
        prefix = torch.cat([prefix.index_select(0, rows), token_idx.view(-1, 1)], dim=1)
        state = _select(state, rows)
        scores = top_scores

        ended = token_idx == eos_id  # [B, K]
        if bool(ended.any()):
            grid = prefix[:, 1:].view(bsz, k, prefix.size(1) - 1)
            for b, j in ended.nonzero(as_tuple=False).tolist():
                raw = float(scores[b, j])
                if raw == neg_inf:  # tia đã chết, không phải ứng viên thật
                    continue
                seq = _trim(grid[b, j].tolist(), eos_id)
                finished[b].append((_penalize(raw, len(seq), alpha), seq))
            scores = scores.masked_fill(ended, neg_inf)

        if all(len(f) >= k for f in finished):
            break
        if bool(torch.isinf(scores).all()):
            break

    # Hết max_len mà tia chưa sinh <eos> thì vẫn tính là ứng viên
    grid = prefix[:, 1:].view(bsz, k, prefix.size(1) - 1)
    out: List[TokenSeq] = []
    for b in range(bsz):
        cands = list(finished[b])
        for j in range(k):
            raw = float(scores[b, j])
            if raw != neg_inf:
                seq = _trim(grid[b, j].tolist(), eos_id)
                cands.append((_penalize(raw, len(seq), alpha), seq))
        out.append(max(cands, key=lambda c: c[0])[1] if cands else [])
    return out
