# Copyright 2026 The cloud_ai_research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# coding=utf-8
# Copyright 2026 The Cloud AI Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CAL-AQUA adapter modules and acceptance-protocol helpers.

Implements sorted-quantile local-band attention (SQLA), correlation-guided
readout conditioning (C-FRC), and the prototype-transport head, plus metric and
blending helpers. All adapter modules are zero-initialized gated residuals:
with closed gates they leave the backbone network unchanged.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import nn
from torch import Tensor
import torch.nn.functional as F
import torch.utils.checkpoint

# Element budget of the largest temporary in chunked computations.
CHUNK_ELEMENTS = 2**26


class AdaptationTimeoutError(Exception):
  """The adaptation ran past its time budget."""


def polya_dirichlet_order(
    v: Tensor,
    y: Tensor,
    num_context: int,
    categorical: Tensor,
    alpha0: float,
    num_classes: int,
) -> Tensor:
  """Order categorical cells by Polya-Dirichlet smoothed context targets.

  Replaces categorical cells by
  ``(sum_{j in ctx, x_j = x_i} t_j + alpha0 * mean(t)) / (n_cat + alpha0)``,
  where ``t`` is the standardized target (regression, ``num_classes=0``) or the
  indicator of the context majority class (classification). Only context labels
  are used.

  Args:
    v: Feature values of shape ``[..., C, R]``.
    y: Context targets of shape ``[..., Rc]``.
    num_context: Number of context rows.
    categorical: Boolean categorical-column mask of shape ``[..., C]``.
    alpha0: Polya-Dirichlet prior strength.
    num_classes: Number of classes (0 for regression).

  Returns:
    Tensor of shape ``[..., C, R]`` with categorical entries replaced by
    smoothed target scores.
  """
  if num_classes > 0:
    y = y.long()
    majority = F.one_hot(y, num_classes).sum(-2).argmax(-1, keepdim=True)
    t = (y == majority).float()
  else:
    t = y.float()
  prior = t.mean(-1, keepdim=True).unsqueeze(-1)  # [..., 1, 1]
  missing = v.isnan()
  ctx = v[..., :num_context].masked_fill(missing[..., :num_context], math.inf)
  sorted_ctx, perm = ctx.sort(dim=-1)  # [..., C, Rc]
  t_sorted = (
      t.unsqueeze(-2)
      .expand_as(ctx)
      .gather(-1, perm)
      .masked_fill(sorted_ctx.isinf(), 0.0)
  )
  csum = F.pad(t_sorted.cumsum(-1), (1, 0))  # [..., C, Rc + 1]
  query = v.masked_fill(missing, 0.0).contiguous()
  left = torch.searchsorted(sorted_ctx.contiguous(), query)
  right = torch.searchsorted(sorted_ctx.contiguous(), query, right=True)
  total = csum.gather(-1, right) - csum.gather(-1, left)
  score = (total + alpha0 * prior) / ((right - left).float() + alpha0)
  return torch.where(categorical.unsqueeze(-1) & ~missing, score, v)


def sorted_neighbourhood(
    x: Tensor,
    num_context: int,
    window: int,
    categorical: Tensor,
    y: Tensor,
    *,
    alpha0: float,
    num_classes: int,
) -> dict[str, Tensor]:
  """Compute rank-order neighbourhoods of every cell among column context cells.

  Args:
    x: Raw (preprocessed) feature values ``[..., R, C]``; the first
      ``num_context`` rows are context rows. May contain NaN.
    num_context: Number of context rows.
    window: Half-window ``W``; each cell gets ``2W`` context neighbours.
    categorical: Boolean ``[..., C]`` mask of categorical columns; they are
      ordered by Polya-Dirichlet target smoothing (``alpha0``) before ranking.
    y: Context targets ``[..., Rc]`` (class codes if ``num_classes > 0``).
    alpha0: Polya-Dirichlet prior strength.
    num_classes: Number of classes (0 for regression).

  Returns:
    Dictionary containing ``feat [..., C, R, 3]`` (mid-rank ECDF rank of the
    tie plateau, ISD spacing ratio, missing flag), ``index [..., C, R, 2W]``
    (context row of every neighbour), ``valid [..., C, R, 2W]``,
    ``dist [..., C, R, 2W]`` (signed ECDF-rank distance ``u_j - u_i`` in units
    of ``W / (n + 1)``), and ``missing [..., C, R]``.
  """
  v = x.float().transpose(-1, -2)  # [..., C, R]
  v = polya_dirichlet_order(v, y, num_context, categorical, alpha0, num_classes)
  missing = v.isnan()
  ctx = v[..., :num_context].masked_fill(missing[..., :num_context], math.inf)
  sorted_ctx, perm = ctx.sort(dim=-1)  # [..., C, Rc]
  sorted_ctx = sorted_ctx.contiguous()
  num_valid = (~missing[..., :num_context]).sum(-1, keepdim=True)
  query = v.masked_fill(missing, 0.0).contiguous()
  left = torch.searchsorted(sorted_ctx, query)
  right = torch.searchsorted(sorted_ctx, query, right=True)
  # Interval-valued tie plateaus: every cell of a tie interval gets mid-rank.
  pos = (left + right) // 2
  rank = ((left + right).float() * 0.5 + 0.5) / (num_valid + 1.0)

  # ISD: local gap relative to mean column spacing (scale/cardinality invariant)
  last = (num_valid - 1).clamp_min(0)
  half = max(window // 2, 1)
  hi = sorted_ctx.gather(-1, torch.minimum(pos + half, last))
  lo = sorted_ctx.gather(-1, torch.minimum((pos - half).clamp_min(0), last))
  gap = (hi - lo).nan_to_num(0.0, posinf=0.0, neginf=0.0)
  spread = (sorted_ctx.gather(-1, last) - sorted_ctx[..., :1]).nan_to_num(
      0.0, posinf=0.0, neginf=0.0
  )
  spacing = spread / (num_valid - 1).clamp_min(1)  # [..., C, 1]
  ratio = gap / (2 * half * spacing).clamp_min(1e-12)
  isd = torch.where(
      spacing > 0, ratio.clamp(1e-4, 1e4).log() / 4.0, torch.zeros_like(ratio)
  )
  feat = torch.stack([rank, isd, missing.float()], dim=-1)

  offsets = torch.arange(-window, window, device=x.device)
  idx = pos.unsqueeze(-1) + offsets  # [..., C, R, 2W]
  valid = (idx >= 0) & (idx < num_valid.unsqueeze(-1))
  idx = idx.clamp(0, num_context - 1)
  index = perm.gather(-1, idx.flatten(-2)).view_as(idx)
  u_nb = rank[..., :num_context].gather(-1, index.flatten(-2)).view_as(idx)
  dist = (u_nb - rank.unsqueeze(-1)) * (
      (num_valid.unsqueeze(-1) + 1.0) / window
  )
  return {
      "feat": feat,
      "index": index.int(),
      "valid": valid,
      "dist": dist,
      "missing": missing,
  }


class SortedQuantileLocalAttention(nn.Module):
  """Banded attention over rank-sorted column context with Student-t kernel.

  Gated residual module applying instance-adaptive symmetric Student-t rank
  attention over the 2W nearest context cells in each column.
  """

  def __init__(
      self,
      channels: int,
      window: int,
      num_heads: int = 4,
      head_channels: int = 8,
      rank: int = 16,
  ) -> None:
    """Initialize the sorted-quantile local-band attention module.

    Args:
      channels: Cell token channels.
      window: Half-window ``W`` of rank neighbours.
      num_heads: Attention heads.
      head_channels: Channels per head.
      rank: Bottleneck width of the rank-feature MLP.
    """
    del window
    super().__init__()
    self.num_heads = num_heads
    self.head_channels = head_channels
    inner = num_heads * head_channels
    self.rank_mlp = nn.Sequential(
        nn.Linear(3, rank), nn.GELU(), nn.Linear(rank, channels)
    )
    self.q_proj = nn.Linear(channels, inner)
    self.k_proj = nn.Linear(channels, inner)
    self.v_proj = nn.Linear(channels, inner)
    self.out_proj = nn.Linear(inner, channels)
    # log tau per head, relative to band scale W / (n + 1); zero init = tau 1.
    self.tau_proj = nn.Linear(channels, num_heads)
    nn.init.zeros_(self.tau_proj.weight)
    nn.init.zeros_(self.tau_proj.bias)
    self.gate = nn.Parameter(torch.zeros(channels))

  def forward(
      self, h: Tensor, nb: dict[str, Tensor], num_context: int
  ) -> Tensor:
    # h: [..., C, R, D]; exact chunking over columns bounds temporary gathers.
    num_cols, num_rows = h.size(-3), h.size(-2)
    per_col = (
        num_rows
        * nb["index"].size(-1)
        * self.num_heads
        * self.head_channels
        * max(1, h[..., 0, 0, 0].numel())
    )
    step = max(1, CHUNK_ELEMENTS // per_col)
    if step >= num_cols and torch.is_grad_enabled():
      return self._forward(h, nb, num_context)

    def part(c: int) -> Tensor:
      nb_chunk = {
          k: (
              v[..., c : c + step, :]
              if k == "missing"
              else v[..., c : c + step, :, :]
          )
          for k, v in nb.items()
      }
      return self._forward(h[..., c : c + step, :, :], nb_chunk, num_context)

    if torch.is_grad_enabled():
      return torch.cat([part(c) for c in range(0, num_cols, step)], dim=-3)
    # Inference: write residual updates in place (h is a fresh block output).
    for c in range(0, num_cols, step):
      h[..., c : c + step, :, :] = part(c)
    return h

  def _forward(
      self, h: Tensor, nb: dict[str, Tensor], num_context: int
  ) -> Tensor:
    num_heads, head_dim = self.num_heads, self.head_channels
    h_aug = h + self.rank_mlp(nb["feat"].to(h.dtype))
    q = self.q_proj(h_aug).unflatten(-1, (num_heads, head_dim))
    k = self.k_proj(h_aug[..., :num_context, :])  # [..., C, Rc, H*Dh]
    v = self.v_proj(h_aug[..., :num_context, :])
    index = nb["index"].long()  # [..., C, R, 2W]
    gather_idx = (
        index.flatten(-2)
        .unsqueeze(-1)
        .expand(*index.shape[:-2], -1, k.size(-1))
    )
    k = k.gather(-2, gather_idx).view(*index.shape, num_heads, head_dim)
    v = v.gather(-2, gather_idx).view(*index.shape, num_heads, head_dim)
    scores = torch.einsum("...rhd,...rwhd->...rhw", q, k).float()
    scores = scores / math.sqrt(head_dim)
    # Symmetric Student-t kernel on rank distances with adaptive bandwidth.
    inv_tau = (-self.tau_proj(h_aug).float().clamp(-6.0, 6.0)).exp()
    z = nb["dist"].unsqueeze(-2) * inv_tau.unsqueeze(-1)  # [..., C, R, H, 2W]
    scores = scores - z.square().log1p()
    scores = scores.masked_fill(~nb["valid"].unsqueeze(-2), -1e4)
    attn = scores.softmax(-1).to(v.dtype)  # [..., C, R, H, 2W]
    out = torch.einsum("...rhw,...rwhd->...rhd", attn, v).flatten(-2)
    out = self.out_proj(out).masked_fill(nb["missing"].unsqueeze(-1), 0.0)
    return h + self.gate.tanh().to(h.dtype) * out.to(h.dtype)


# ---------------------------------------------------------------------------
# 2. Correlation-guided factorised row compression
# ---------------------------------------------------------------------------
class CorrelationReadout(nn.Module):
  """Condition the K readout tokens on context column-correlation factors."""

  def __init__(self, channels: int, num_tokens: int, rank: int = 16) -> None:
    """Initialize the correlation-guided readout conditioning module.

    Args:
      channels: Readout token channels.
      num_tokens: Number of readout tokens ``K``.
      rank: Bottleneck width of the factor MLP.
    """
    super().__init__()
    self.basis = nn.Parameter(torch.randn(num_tokens, channels) * 0.02)
    self.mlp = nn.Sequential(
        nn.Linear(channels, rank), nn.GELU(), nn.Linear(rank, channels)
    )
    self.gate = nn.Parameter(torch.zeros(num_tokens, channels))

  def forward(
      self, readout: Tensor, cells: Tensor, x: Tensor, num_context: int
  ) -> Tensor:
    # readout: [K, D]; cells: [..., R, C, D]; x: [..., R, C]
    v = x[..., :num_context, :].float()
    mean = v.nanmean(-2, keepdim=True).nan_to_num(0.0)
    v = torch.where(v.isnan(), mean, v) - mean
    v = v / (v.pow(2).mean(-2, keepdim=True).sqrt() + 1e-6)
    corr = v.transpose(-1, -2) @ v  # [..., C, C]
    # fp16 autocast overflows for > 65k context rows.
    if not torch.isfinite(corr).all():
      with torch.autocast(v.device.type, enabled=False):
        corr = v.transpose(-1, -2) @ v
    corr = (corr / num_context).abs()
    corr = corr / corr.sum(-1, keepdim=True).clamp_min(1e-6)
    summary = cells[..., :num_context, :, :].mean(-3, dtype=torch.float32)
    smooth = corr @ summary  # [..., C, D]
    assign = (
        smooth @ self.basis.float().T / math.sqrt(smooth.size(-1))
    ).softmax(
        -1
    )  # [..., C, K]
    denom = assign.sum(-2).unsqueeze(-1).clamp_min(1e-6)
    factors = assign.transpose(-1, -2) @ smooth / denom
    factors = F.rms_norm(factors, (factors.size(-1),))
    delta = self.mlp(factors.to(self.basis.dtype))  # [..., K, D]
    return readout + self.gate.tanh() * delta


# ---------------------------------------------------------------------------
# 3. Universal prototype-transport head
# ---------------------------------------------------------------------------
class ProtoTransportHead(nn.Module):
  """Prototype logits (classification) / transport quantiles (regression)."""

  def __init__(
      self,
      channels: int,
      num_quantiles: int,
      hidden: int = 128,
      shift_hidden: int = 64,
      grid_size: int = 256,
  ) -> None:
    """Initialize the prototype-transport head.

    Args:
      channels: Row embedding channels of the in-context transformer.
      num_quantiles: Number of output quantiles (0 for classification).
      hidden: Query/key/prototype width.
      shift_hidden: Width of the pairwise residual-shift network.
      grid_size: Grid size used to invert the mixture CDF.
    """
    super().__init__()
    self.hidden = hidden
    self.grid_size = grid_size
    self.wq = nn.Linear(channels, hidden)
    self.wk = nn.Linear(channels, hidden)
    # Classification.
    self.wv = nn.Linear(channels, hidden)
    self.wp = nn.Linear(channels, hidden)
    self.u = nn.Linear(hidden, 1, bias=False)
    self.wk_proto = nn.Linear(hidden, hidden)
    self.prior_scale = nn.Parameter(torch.ones(()))
    # Regression.
    self.shift_q = nn.Linear(channels, shift_hidden)
    self.shift_c = nn.Linear(channels, shift_hidden)
    self.shift_out = nn.Sequential(
        nn.Linear(shift_hidden, shift_hidden),
        nn.GELU(),
        nn.Linear(shift_hidden, 1),
    )
    nn.init.zeros_(self.shift_out[-1].weight)
    nn.init.zeros_(self.shift_out[-1].bias)
    self.bandwidth = nn.Linear(channels, 1)
    self.gate = nn.Parameter(torch.zeros(()))
    if num_quantiles > 0:
      self.register_buffer(
          "levels",
          torch.linspace(0.001, 0.999, num_quantiles),
          persistent=False,
      )

  def classification(
      self, z_ctx: Tensor, z_q: Tensor, y: Tensor, num_classes: int
  ) -> Tensor:
    onehot = F.one_hot(y.long(), num_classes).float()  # [..., Rc, Cls]
    counts = onehot.sum(-2)  # [..., Cls]
    score = self.u(self.wp(z_ctx).tanh()).squeeze(-1).float()  # [..., Rc]
    score = (score - score.amax(-1, keepdim=True).detach()).exp().unsqueeze(
        -1
    ) * onehot
    weight = score / score.sum(-2, keepdim=True).clamp_min(1e-12)
    proto = weight.transpose(-1, -2) @ self.wv(z_ctx).float()  # [..., Cls, h]
    key = self.wk_proto(proto.to(self.wk_proto.weight.dtype)).float()
    logits = (
        self.wq(z_q).float() @ key.transpose(-1, -2) / math.sqrt(self.hidden)
    )
    prior = (counts / y.size(-1)).clamp_min(1e-12).log().unsqueeze(-2)
    logits = logits + self.prior_scale * prior
    present = (counts > 0).unsqueeze(-2)  # [..., 1, Cls]
    mean = (logits * present).sum(-1, keepdim=True) / present.sum(
        -1, keepdim=True
    ).clamp_min(1)
    logits = (logits - mean).masked_fill(~present, 0.0)
    return self.gate.tanh() * logits

  def regression(
      self, z_ctx: Tensor, z_q: Tensor, y: Tensor, base: Tensor
  ) -> Tensor:
    # Exact chunking over query rows bounds the [..., Rq, G, Rc] CDF eval.
    num_query, num_ctx = z_q.size(-2), z_ctx.size(-2)
    lead = max(1, z_q[..., 0, 0].numel())
    step = max(1, CHUNK_ELEMENTS // (lead * num_ctx * self.grid_size))
    if step >= num_query:
      return self._regression(z_ctx, z_q, y, base)
    return torch.cat(
        [
            self._regression(
                z_ctx,
                z_q[..., r : r + step, :],
                y,
                base[..., r : r + step, :],
            )
            for r in range(0, num_query, step)
        ],
        dim=-2,
    )

  def _regression(
      self, z_ctx: Tensor, z_q: Tensor, y: Tensor, base: Tensor
  ) -> Tensor:
    q = self.wq(z_q).float()
    k = self.wk(z_ctx).float()
    alpha = (q @ k.transpose(-1, -2) / math.sqrt(self.hidden)).softmax(-1)
    inter = self.shift_q(z_q).unsqueeze(-2) * self.shift_c(z_ctx).unsqueeze(-3)
    mu = y.float().unsqueeze(-2) + self.shift_out(inter).squeeze(-1).float()
    sigma = F.softplus(self.bandwidth(z_q).float()) + 1e-4  # [..., Rq, 1]
    lo = mu.amin(-1, keepdim=True) - 10 * sigma
    hi = mu.amax(-1, keepdim=True) + 10 * sigma
    t = torch.linspace(0, 1, self.grid_size, device=z_q.device)
    grid = lo + (hi - lo) * t  # [..., Rq, G]
    diff = (grid.unsqueeze(-1) - mu.unsqueeze(-2)) / sigma.unsqueeze(-1)
    cdf = torch.einsum("...qi,...qgi->...qg", alpha, diff.sigmoid())
    levels = self.levels.expand(*cdf.shape[:-1], -1).contiguous()
    idx = torch.searchsorted(cdf.contiguous(), levels).clamp(
        1, self.grid_size - 1
    )
    c0, c1 = cdf.gather(-1, idx - 1), cdf.gather(-1, idx)
    g0, g1 = grid.gather(-1, idx - 1), grid.gather(-1, idx)
    w = ((levels - c0) / (c1 - c0).clamp_min(1e-12)).clamp(0, 1)
    quantiles = g0 + w * (g1 - g0)  # [..., Rq, Q]
    return self.gate.tanh() * (quantiles - base.float())


def _checkpointed(fn, *args):
  """Run ``fn(*args)`` with activation checkpointing when grad is enabled.

  Used for frozen backbone layers during adapter training (exact gradients,
  recomputed in backward) and as a plain call under inference/no-grad.

  Args:
    fn: Callable to execute.
    *args: Positional arguments forwarded to ``fn``.

  Returns:
    Output of ``fn(*args)``.
  """
  if torch.is_grad_enabled():
    return torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False)
  return fn(*args)


def _metric(pred: Tensor, target: Tensor, kind: str) -> float:
  """TabArena error: 1 - ROC-AUC (binary), log-loss (multiclass), RMSE."""
  if kind == "binary":
    # pylint: disable=g-import-not-at-top
    from sklearn.metrics import roc_auc_score
    # pylint: enable=g-import-not-at-top

    positive = (target == 1).numpy()
    if positive.all() or not positive.any():
      return float("nan")
    return 1.0 - roc_auc_score(positive, pred[:, 1].numpy())
  if kind == "multiclass":
    p = pred / pred.sum(-1, keepdim=True).clamp_min(1e-12)
    return F.nll_loss(p.clamp_min(1e-12).log(), target).item()
  return (pred - target).pow(2).mean().sqrt().item()


def blend(p_base: Tensor, p_adapted: Tensor, lam: float, kind: str) -> Tensor:
  """Blend backbone and adapted predictions with weight ``lam``.

  Classification uses a normalized geometric mixture
  ``p ∝ p_base^(1 - lam) * p_adapted^lam`` (a convex blend of
  log-probabilities; per sample, ``-log p(y)`` is at most the weighted mean of
  the two log-losses by Holder's inequality). Regression uses a convex point
  blend.

  Args:
    p_base: Backbone predictions.
    p_adapted: Adapted network predictions.
    lam: Weight on the adapted predictions.
    kind: Task kind (``"binary"``, ``"multiclass"``, or ``"regression"``).

  Returns:
    Blended prediction tensor.
  """
  if kind == "regression":
    return (1 - lam) * p_base + lam * p_adapted
  log_p = (1 - lam) * p_base.clamp_min(1e-12).log() + lam * p_adapted.clamp_min(
      1e-12
  ).log()
  return log_p.softmax(-1)


def _summary(gains: list[float], se_penalty: float) -> dict[str, Any]:
  mean = float(np.mean(gains))
  return {
      "mean": mean,
      "ucb": (
          mean
          + se_penalty * float(np.std(gains, ddof=1)) / math.sqrt(len(gains))
      ),
      "wins": sum(g < 0 for g in gains),
      "folds": gains,
  }
