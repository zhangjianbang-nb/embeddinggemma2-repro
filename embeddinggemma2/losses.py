"""Training objectives from EmbeddingGemma 2, Section 2.3.

All embeddings are expected to be L2-normalised unless noted; the similarity
is therefore cosine similarity.  The implementation follows Equations (2)-(6)
of the paper:

* :func:`nce_loss` -- noise-contrastive estimation with positive, hard-negative,
  in-batch and same-tower negatives, plus a duplicate mask ``1_TN``.
* :func:`listwise_loss` -- Plackett-Luce loss over ordered positive lists.
* :func:`squared_hinge_loss` -- score calibration penalties.
* :func:`spread_out_loss` -- second-moment isotropy regulariser.
* :func:`distillation_loss` -- embedding matching to a (truncated) teacher.
* :class:`MRLWrapper` -- Matryoshka wrapper over 768/512/256/128 dimensions.

The paper does not publish the temperature or hinge margins; they are exposed
as arguments with sensible defaults and documented as reproduction choices.
"""

from __future__ import annotations

from typing import Callable, Dict, Iterable, Optional, Sequence

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _normalize(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, p=2, dim=-1)


def _masked_logits(sim: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    if mask is None:
        return sim
    return sim.masked_fill(~mask.bool(), float("-inf"))


def _equality_matrix(values: Sequence) -> torch.Tensor:
    """Vectorised equality matrix for hashable values (duplicate detection)."""

    codes: Dict[object, int] = {}
    encoded = torch.tensor([codes.setdefault(v, len(codes)) for v in values], dtype=torch.long)
    return encoded[:, None] == encoded[None, :]


def duplicate_mask(ids: Sequence) -> torch.Tensor:
    """Build ``1_TN`` for a batch: 0 where query or positive ids duplicate.

    ``ids`` is a sequence of hashable per-example identifiers (e.g. the raw
    query and passage strings).  The diagonal is always 0 so that the positive
    itself is not counted as a negative.
    """

    eq = _equality_matrix(ids)
    mask = ~eq
    mask.fill_diagonal_(False)
    return mask


def duplicate_mask_from_pairs(query_ids: Sequence, positive_ids: Sequence) -> torch.Tensor:
    """``1_TN`` where either the queries or the positives are duplicates."""

    eq_q = _equality_matrix(query_ids)
    eq_p = _equality_matrix(positive_ids)
    mask = ~(eq_q | eq_p)
    mask.fill_diagonal_(False)
    return mask


def truncate_and_normalize(x: torch.Tensor, dim: int) -> torch.Tensor:
    """MRL truncation followed by re-normalisation (required for sub-dimensions)."""

    if dim > x.shape[-1]:
        raise ValueError(f"cannot truncate {x.shape[-1]}-d embeddings to {dim}")
    return _normalize(x[..., :dim])


# ---------------------------------------------------------------------------
# Contrastive losses
# ---------------------------------------------------------------------------


def nce_loss(
    query: torch.Tensor,
    positive: torch.Tensor,
    hard_negatives: Optional[torch.Tensor] = None,
    hard_negative_mask: Optional[torch.Tensor] = None,
    tn_mask: Optional[torch.Tensor] = None,
    temperature: float = 0.05,
) -> torch.Tensor:
    """Equation (2): NCE with in-batch, hard and same-tower negatives.

    Args:
        query: ``[B, D]``.
        positive: ``[B, D]``.
        hard_negatives: ``[B, N, D]`` or ``None``.
        hard_negative_mask: ``[B, N]`` bool, True = valid hard negative.
        tn_mask: ``[B, B]`` bool duplicate mask (True = usable negative).
        temperature: softmax temperature ``tau``.
    """

    q = _normalize(query)
    p = _normalize(positive)
    b = q.shape[0]
    device = q.device
    if tn_mask is None:
        # The positive itself must never act as an in-batch / same-tower
        # negative, so exclude the diagonal by default.
        tn_mask = ~torch.eye(b, dtype=torch.bool, device=device)

    pos_logits = (q * p).sum(-1, keepdim=True) / temperature

    pieces = [pos_logits]
    if hard_negatives is not None:
        hn = _normalize(hard_negatives)
        hn_logits = torch.einsum("bd,bnd->bn", q, hn) / temperature
        hn_logits = _masked_logits(hn_logits, hard_negative_mask)
        pieces.append(hn_logits)

    ib_logits = q @ p.t() / temperature
    ib_logits = _masked_logits(ib_logits, tn_mask.to(device))
    pieces.append(ib_logits)

    stn_q = q @ q.t() / temperature
    stn_p = p @ p.t() / temperature
    stn_q = _masked_logits(stn_q, tn_mask.to(device))
    stn_p = _masked_logits(stn_p, tn_mask.to(device))
    pieces.extend([stn_q, stn_p])

    logits = torch.cat(pieces, dim=1)
    loss = -(pos_logits.squeeze(1) - torch.logsumexp(logits, dim=1))
    return loss.mean()


def listwise_loss(
    query: torch.Tensor,
    ranked_positives: torch.Tensor,
    hard_negatives: Optional[torch.Tensor] = None,
    hard_negative_mask: Optional[torch.Tensor] = None,
    tn_mask: Optional[torch.Tensor] = None,
    hn_tn_mask: Optional[torch.Tensor] = None,
    temperature: float = 0.05,
) -> torch.Tensor:
    """Equation (4): Plackett-Luce over ``P`` ordered positives per query.

    Args:
        query: ``[B, D]``.
        ranked_positives: ``[B, P, D]`` ordered best-to-worst.
        hard_negatives: ``[B, N, D]`` or ``None``.
        hard_negative_mask: ``[B, N]`` bool.
        tn_mask: ``[B, B]`` bool duplicate mask for in-batch positives.
        hn_tn_mask: optional ``[B, B, N]`` bool duplicate mask for hard negatives.
    """

    q = _normalize(query)
    p = _normalize(ranked_positives)
    b, n_pos, _ = p.shape
    device = q.device
    if tn_mask is None:
        tn_mask = ~torch.eye(b, dtype=torch.bool, device=device)

    sim_pos = torch.einsum("bd,bpd->bp", q, p) / temperature  # [B, P]

    extra = []
    if hard_negatives is not None:
        hn = _normalize(hard_negatives)
        hn_logits = torch.einsum("bd,bnd->bn", q, hn) / temperature
        extra.append(_masked_logits(hn_logits, hard_negative_mask))

    # Positives of the other batch examples are negatives.  The diagonal
    # (this example's own positives) is already covered by ``sim_pos`` and is
    # excluded by ``tn_mask``.
    ib_pos = torch.einsum("bd,jpd->bjp", q, p) / temperature
    ib_pos = ib_pos.masked_fill(~tn_mask.to(device)[:, :, None], float("-inf"))
    extra.append(ib_pos.reshape(b, -1))

    if hard_negatives is not None:
        hn_flat = torch.einsum("bd,jnd->bjn", q, hard_negatives) / temperature
        hn_flat = hn_flat.masked_fill(~tn_mask.to(device)[:, :, None], float("-inf"))
        if hn_tn_mask is not None:
            hn_flat = hn_flat.masked_fill(~hn_tn_mask.to(device), float("-inf"))
        extra.append(hn_flat.reshape(b, -1))

    extra_logits = torch.cat(extra, dim=1) if extra else None

    total = q.new_zeros(())
    for r in range(n_pos):
        # The denominator contains the current and all lower-ranked positives
        # (k >= r), plus hard and in-batch negatives.
        denom_parts = [sim_pos[:, r:]]
        if extra_logits is not None:
            denom_parts.append(extra_logits)
        denom = torch.logsumexp(torch.cat(denom_parts, dim=1), dim=1)
        total = total + (sim_pos[:, r] - denom).mean()
    return -total / n_pos


# ---------------------------------------------------------------------------
# Calibration and regularisation
# ---------------------------------------------------------------------------


def squared_hinge_loss(
    query: torch.Tensor,
    positive: torch.Tensor,
    hard_negatives: Optional[torch.Tensor] = None,
    hard_negative_mask: Optional[torch.Tensor] = None,
    positive_margin: float = 0.9,
    negative_margin: float = 0.1,
) -> torch.Tensor:
    """Squared-hinge penalties on positive and hard-negative similarities.

    Positives are pushed above ``positive_margin`` and hard negatives below
    ``negative_margin``.  The paper only says "small" penalties; the margins
    here are reproduction defaults.
    """

    q = _normalize(query)
    p = _normalize(positive)
    pos_sim = (q * p).sum(-1)
    loss = F.relu(positive_margin - pos_sim).pow(2).mean()

    if hard_negatives is not None:
        hn = _normalize(hard_negatives)
        hn_sim = torch.einsum("bd,bnd->bn", q, hn)
        penalty = F.relu(hn_sim - negative_margin).pow(2)
        if hard_negative_mask is not None:
            valid = hard_negative_mask.bool()
            penalty = penalty.masked_fill(~valid, 0.0)
            denom = valid.sum().clamp(min=1)
            loss = loss + penalty.sum() / denom
        else:
            loss = loss + penalty.mean()
    return loss


def spread_out_loss(query: torch.Tensor, positive: torch.Tensor) -> torch.Tensor:
    """Equation (5): second-moment spread-out regulariser."""

    q = _normalize(query)
    p = _normalize(positive)
    b = q.shape[0]
    if b < 2:
        return q.new_zeros(())

    q_gram = (q @ q.t()).pow(2)
    p_gram = (p @ p.t()).pow(2)
    off_diag = ~torch.eye(b, dtype=torch.bool, device=q.device)
    denom = b * (b - 1)
    return (q_gram.masked_select(off_diag).sum() + p_gram.masked_select(off_diag).sum()) / denom


# ---------------------------------------------------------------------------
# Distillation
# ---------------------------------------------------------------------------


def distillation_loss(
    student_query: torch.Tensor,
    student_positive: torch.Tensor,
    teacher_query: torch.Tensor,
    teacher_positive: torch.Tensor,
    student_hard_negatives: Optional[torch.Tensor] = None,
    teacher_hard_negatives: Optional[torch.Tensor] = None,
    hard_negative_mask: Optional[torch.Tensor] = None,
    dim: Optional[int] = None,
) -> torch.Tensor:
    """Equation (6): embedding matching against truncated teacher embeddings.

    ``L_D = L_D^q + L_D^p + L_D^hn``; each term is the mean squared error
    between the student embedding and the L2-normalised teacher embedding.
    """

    if dim is not None:
        student_query = student_query[..., :dim]
        student_positive = student_positive[..., :dim]
        teacher_query = teacher_query[..., :dim]
        teacher_positive = teacher_positive[..., :dim]
        if student_hard_negatives is not None:
            student_hard_negatives = student_hard_negatives[..., :dim]
        if teacher_hard_negatives is not None:
            teacher_hard_negatives = teacher_hard_negatives[..., :dim]

    target_q = _normalize(teacher_query)
    target_p = _normalize(teacher_positive)
    student_q = _normalize(student_query)
    student_p = _normalize(student_positive)
    loss = (student_q - target_q).pow(2).mean()
    loss = loss + (student_p - target_p).pow(2).mean()

    if student_hard_negatives is not None and teacher_hard_negatives is not None:
        target_hn = _normalize(teacher_hard_negatives)
        student_hn = _normalize(student_hard_negatives)
        mse = (student_hn - target_hn).pow(2).mean(dim=-1)  # [B, N]
        if hard_negative_mask is not None:
            valid = hard_negative_mask.bool()
            mse = mse.masked_fill(~valid, 0.0)
            loss = loss + mse.sum() / valid.sum().clamp(min=1)
        else:
            loss = loss + mse.mean()
    return loss


# ---------------------------------------------------------------------------
# Matryoshka wrapper
# ---------------------------------------------------------------------------


class MRLWrapper:
    """Apply a loss at several nested dimensions and average the results.

    The paper trains 768/512/256/128-d sub-embeddings with MRL.  Every
    sub-dimension is re-normalised after truncation, and the loss is computed
    independently before averaging (uniform weighting).
    """

    def __init__(self, dims: Iterable[int] = (768, 512, 256, 128)):
        self.dims = tuple(dims)

    def __call__(
        self,
        loss_fn: Callable[..., torch.Tensor],
        query: torch.Tensor,
        positive: torch.Tensor,
        hard_negatives: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        losses = []
        for dim in self.dims:
            q = truncate_and_normalize(query, dim)
            p = truncate_and_normalize(positive, dim)
            hn = truncate_and_normalize(hard_negatives, dim) if hard_negatives is not None else None
            losses.append(loss_fn(q, p, hard_negatives=hn, **kwargs))
        return torch.stack(losses).mean()


def combined_loss(
    query: torch.Tensor,
    positive: torch.Tensor,
    hard_negatives: Optional[torch.Tensor] = None,
    hard_negative_mask: Optional[torch.Tensor] = None,
    tn_mask: Optional[torch.Tensor] = None,
    ranked_positives: Optional[torch.Tensor] = None,
    teacher: Optional[Dict[str, torch.Tensor]] = None,
    dims: Sequence[int] = (768,),
    weights: Optional[Dict[str, float]] = None,
    temperature: float = 0.05,
    positive_margin: float = 0.9,
    negative_margin: float = 0.1,
) -> Dict[str, torch.Tensor]:
    """Compose the paper's losses with per-term weights.

    ``weights`` keys: ``nce``, ``listwise``, ``hinge``, ``spread``, ``distill``.
    The returned dict contains each term and ``total``.
    """

    weights = weights or {"nce": 1.0}
    mrl = MRLWrapper(dims)
    out: Dict[str, torch.Tensor] = {}

    if weights.get("nce", 0.0) > 0:
        out["nce"] = mrl(
            nce_loss,
            query,
            positive,
            hard_negatives=hard_negatives,
            hard_negative_mask=hard_negative_mask,
            tn_mask=tn_mask,
            temperature=temperature,
        ) * weights["nce"]

    if ranked_positives is not None and weights.get("listwise", 0.0) > 0:
        # The listwise loss has its own MRL handling because positives are 3-D.
        terms = []
        for dim in dims:
            q = truncate_and_normalize(query, dim)
            p = truncate_and_normalize(ranked_positives, dim)
            hn = truncate_and_normalize(hard_negatives, dim) if hard_negatives is not None else None
            terms.append(
                listwise_loss(
                    q,
                    p,
                    hard_negatives=hn,
                    hard_negative_mask=hard_negative_mask,
                    tn_mask=tn_mask,
                    temperature=temperature,
                )
            )
        out["listwise"] = torch.stack(terms).mean() * weights["listwise"]

    if weights.get("hinge", 0.0) > 0:
        out["hinge"] = squared_hinge_loss(
            query,
            positive,
            hard_negatives=hard_negatives,
            hard_negative_mask=hard_negative_mask,
            positive_margin=positive_margin,
            negative_margin=negative_margin,
        ) * weights["hinge"]

    if weights.get("spread", 0.0) > 0:
        terms = []
        for dim in dims:
            terms.append(
                spread_out_loss(
                    truncate_and_normalize(query, dim),
                    truncate_and_normalize(positive, dim),
                )
            )
        out["spread"] = torch.stack(terms).mean() * weights["spread"]

    if teacher is not None and weights.get("distill", 0.0) > 0:
        terms = []
        for dim in dims:
            terms.append(
                distillation_loss(
                    query,
                    positive,
                    teacher["query"],
                    teacher["positive"],
                    student_hard_negatives=hard_negatives,
                    teacher_hard_negatives=teacher.get("hard_negatives"),
                    hard_negative_mask=hard_negative_mask,
                    dim=dim,
                )
            )
        out["distill"] = torch.stack(terms).mean() * weights["distill"]

    total = sum(out.values())
    out["total"] = total
    return out


__all__ = [
    "MRLWrapper",
    "combined_loss",
    "distillation_loss",
    "duplicate_mask",
    "duplicate_mask_from_pairs",
    "listwise_loss",
    "nce_loss",
    "spread_out_loss",
    "squared_hinge_loss",
    "truncate_and_normalize",
]
