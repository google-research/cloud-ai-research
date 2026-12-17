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

"""CAL-AQUA adapters on a frozen Causilo 1.5 network and acceptance protocol.

The adapter modules live in ``cal_aqua.modules``; this module wires them into
Causilo 1.5:

* quantile-band attention (SQLA) after every column layer, on the
  ``[member, column, row, width]`` cells,
* correlation-guided conditioning (C-FRC) of the row latents before the first
  row layer,
* the prototype-transport head on the prediction block's context and query rows.

The prototype head reads the prediction rows through the head's own
normalization. Adapter training uses dynamic loss scaling: the float16 backward
through the frozen network otherwise distorts the adapter gradients.

The forward pass reproduces Causilo 1.5's direct execution (feature embedding in
float32, the other stages under float16 autocast on CUDA) from the network's
modules, so every query row attends to context rows only. Inputs are the
library's prepared member tables (``signed_views``) and member targets
(``targets_for``); outputs have the native layout (class logits or the 999
quantiles).
"""

from __future__ import annotations

import math
import time
from typing import Any, TYPE_CHECKING

from cal_aqua.modules import _checkpointed
from cal_aqua.modules import _metric
from cal_aqua.modules import _summary
from cal_aqua.modules import AdaptationTimeoutError
from cal_aqua.modules import blend
from cal_aqua.modules import CorrelationReadout
from cal_aqua.modules import ProtoTransportHead
from cal_aqua.modules import sorted_neighbourhood
from cal_aqua.modules import SortedQuantileLocalAttention
import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

if TYPE_CHECKING:
  from torch.nn import Parameter  # pylint: disable=g-import-not-at-top

#: Element budget of column / row chunks at inference.
_CHUNK_ELEMENTS = 2**27


class CalAquaCausiloNet(torch.nn.Module):
  """Frozen Causilo 1.5 network with the CAL-AQUA adapter modules."""

  def __init__(
      self,
      base: torch.nn.Module,
      task: str,
      window: int = 8,
      rank: int = 16,
  ) -> None:
    """Initialize the adapted Causilo network.

    Args:
      base: Pretrained Causilo 1.5 network (``causilo.v1_5.nn.model.Model``).
      task: ``"classification"`` or ``"regression"``.
      window: SQLA half-window.
      rank: Low-rank adapter bottleneck width.
    """
    # pylint: disable=g-import-not-at-top
    from causilo.v1_5.nn.model_config import NUM_QUANTILES
    from causilo.v1_5.nn.model_config import ROW_LATENTS
    # pylint: enable=g-import-not-at-top

    super().__init__()
    for p in base.parameters():
      p.requires_grad_(False)
    self.base = base
    self.task = task
    self.window = window
    self.components: tuple[str, ...] = ()
    self.ensemble: list[dict[str, Tensor]] | None = None
    config = base.config
    device = next(base.parameters()).device
    self.num_latents = ROW_LATENTS
    self.sqla = torch.nn.ModuleList(
        SortedQuantileLocalAttention(config.width, window, rank=rank)
        for _ in range(config.column_depth)
    ).to(device)
    self.cfrc = CorrelationReadout(config.width, ROW_LATENTS, rank=rank).to(
        device
    )
    num_q = NUM_QUANTILES if task == "regression" else 0
    self.head = ProtoTransportHead(config.prediction_width, num_q).to(device)
    self.init_state = self.adapter_state()

  def adapter_state(self) -> dict[str, Tensor]:
    return {
        k: v.detach().clone()
        for k, v in self.state_dict().items()
        if not k.startswith("base.")
    }

  def adapter_parameters(self) -> list[Parameter]:
    params: list[Parameter] = []
    for name in self.components:
      params.extend(getattr(self, name).parameters())
    return params

  def gate_penalty(self) -> Tensor:
    """Mean squared tanh-gate of active modules (shrinkage toward backbone)."""
    gates = []
    for comp_name in self.components:
      for param_name, param in getattr(self, comp_name).named_parameters():
        if param_name.endswith("gate"):
          gates.append(param)
    return sum(g.tanh().pow(2).mean() for g in gates)

  def forward(
      self,
      x: Tensor,
      y: Tensor,
      num_classes: int,
      comps: tuple[str, ...] | None = None,
  ) -> Tensor:
    """Run forward pass with active CAL-AQUA adapter components.

    Args:
      x: Prepared member feature table ``[members, rows, features]``.
      y: Member targets of the leading context rows ``[members, context rows]``.
      num_classes: Number of classes (0 for regression).
      comps: Adapter component names to activate; defaults to
        ``self.components``.

    Returns:
      Native outputs ``[members, query rows, classes or quantiles]``.
    """
    # pylint: disable=g-import-not-at-top
    from causilo.v1_5.nn.ecdf import fit_ecdf_context
    # pylint: enable=g-import-not-at-top

    comps = self.components if comps is None else comps
    model = self.base
    m, num_rows, num_cols = x.shape
    num_ctx = y.size(-1)
    num_latents, width = self.num_latents, model.config.width
    cuda = x.is_cuda
    grad = torch.is_grad_enabled()

    cells = x.float().transpose(1, 2).unsqueeze(-1)  # [m, C, R, 1]
    with torch.autocast(x.device.type, enabled=False):
      reference = fit_ecdf_context(cells, num_ctx)
      column_targets = y.float().unsqueeze(1).expand(-1, num_cols, -1)
      h = model.feature_embedding(cells, reference, column_targets)
    del cells, reference
    nb = None
    if "sqla" in comps:
      # Every encoded feature is ordered.
      categorical = torch.zeros(m, num_cols, dtype=torch.bool, device=x.device)
      nb = sorted_neighbourhood(
          x.float(),
          num_ctx,
          self.window,
          categorical,
          y.float(),
          alpha0=10.0,
          num_classes=0,
      )

    col_step = max(1, _CHUNK_ELEMENTS // max(1, m * num_rows * width))
    row_step = max(
        1, _CHUNK_ELEMENTS // max(1, m * (num_latents + num_cols) * width)
    )
    depth = len(model.columns.layers)
    latents = None
    with torch.autocast(x.device.type, dtype=torch.float16, enabled=cuda):
      for i in range(depth):
        column = model.columns.layers[i]
        row = model.row.layers[i]
        sqla = self.sqla[i]

        def column_step(
            h: Tensor,
            nb_part: dict[str, Tensor] | None,
            column=column,
            sqla=sqla,
        ) -> Tensor:
          h = column(h.float(), num_ctx)  # [m, C, R, W], columns independent
          return h if nb_part is None else sqla(h, nb_part, num_ctx)

        if grad:
          h = _checkpointed(column_step, h, nb)
        else:
          h = torch.cat(
              [
                  column_step(
                      h[:, c : c + col_step],
                      None
                      if nb is None
                      else {k: v[:, c : c + col_step] for k, v in nb.items()},
                  )
                  for c in range(0, num_cols, col_step)
              ],
              dim=1,
          )
        features = h.transpose(1, 2)  # [m, R, C, W]
        del h
        if latents is None:
          if "cfrc" in comps:
            tokens = self.cfrc(model.row.latents, features, x.float(), num_ctx)
            latents = (
                tokens.unsqueeze(1)
                .expand(m, num_rows, num_latents, width)
                .to(features.dtype)
            )
          else:
            latents = model.row.latents.to(features.dtype).expand(
                m, num_rows, num_latents, width
            )
        if grad:
          out = _checkpointed(
              lambda lt, ft, row=row: row(lt, ft, packed=True),
              latents,
              features,
          )
        else:  # rows independent
          out = torch.cat(
              [
                  row(
                      latents[:, r : r + row_step].contiguous(),
                      features[:, r : r + row_step].contiguous(),
                      packed=True,
                  )
                  for r in range(0, num_rows, row_step)
              ],
              dim=1,
          )
        del features
        if i < depth - 1:  # out: [m, R, L + C, W]
          latents, features = out.split((num_latents, num_cols), dim=-2)
          latents = latents.contiguous()
          # [m, C, R, W] (read next iteration)
          h = features.transpose(1, 2).contiguous()  # noqa: F841
          del out, features
      rows = model.row.pool_latents(out)  # [m, R, L, W] -> [m, R, P]
      del out
      rows = model.prediction.add_context_targets(rows, y)
      for layer in model.prediction.layers:
        if grad:
          rows = _checkpointed(
              lambda r, layer=layer: layer(r, context_rows=num_ctx), rows
          )
        else:
          rows = layer(rows, context_rows=num_ctx)
      out = model.prediction.head(rows[:, num_ctx:])  # float32
      if "head" in comps:
        # Prototype head reads rows through the head's own normalization.
        with torch.autocast(x.device.type, enabled=False):
          z = model.prediction.head.normalize(rows.float())
        z_ctx, z_q = z[:, :num_ctx], z[:, num_ctx:]
      if self.task == "classification":
        out = out[..., :num_classes]
        if "head" in comps:
          out = (
              out + self.head.classification(z_ctx, z_q, y, num_classes).float()
          )
        return out
      if "head" in comps:
        out = out + self.head.regression(z_ctx, z_q, y, out).float()
      return out


# ---------------------------------------------------------------------------
# Member outputs in the original label space
# ---------------------------------------------------------------------------
def combine_members(
    outputs: np.ndarray, dataset: Any, members: slice, kind: str
) -> np.ndarray:
  """Combine member outputs into original label space.

  Uses the library's own reconstruction: class permutations and logit averaging
  for classification; for regression, per-member quantile reduction followed by
  the (trimmed) member average of the library's mean prediction.

  Args:
    outputs: Raw per-member network outputs.
    dataset: Causilo dataset state holding ensemble metadata.
    members: Slice of ensemble members included in ``outputs``.
    kind: Task kind (``"binary"``, ``"multiclass"``, or ``"regression"``).

  Returns:
    Class probabilities (fitted class order) or regression means in original
    units.
  """
  # pylint: disable=g-import-not-at-top
  from causilo.v1_5.execution.outputs import classification_probabilities
  from causilo.v1_5.execution.outputs import regression_predictions
  from causilo.v1_5.execution.outputs import trimmed_member_quantiles
  from causilo.v1_5.execution.outputs import trimmed_regression_predictions
  from causilo.v1_5.execution.quantiles import regression_stats
  # pylint: enable=g-import-not-at-top

  if kind != "regression":
    orders = dataset.ensemble.class_permutations
    return classification_probabilities(
        outputs, None if orders is None else orders[members]
    )
  signs = dataset.ensemble.target_signs[members]
  raw = torch.from_numpy(outputs)
  if dataset.target_limits is None:
    means = regression_stats(raw, "mean", None).numpy()
    return regression_predictions(
        means,
        dataset.target_preprocessor,
        signs,
        output_type="mean",
        levels=None,
    )
  output_levels, member_levels, alignment = trimmed_member_quantiles(
      "mean", None
  )
  model_output = "raw" if output_levels is None else "quantiles"
  reduced = regression_stats(raw, model_output, member_levels).numpy()
  trim = (
      dataset.ensemble.trim_count
      if len(signs) > 2 * dataset.ensemble.trim_count
      else 0
  )
  return trimmed_regression_predictions(
      reduced,
      dataset.target_preprocessor,
      signs,
      output_type="mean",
      levels=output_levels,
      alignment=alignment,
      target_limits=dataset.target_limits,
      trim=trim,
  )


def predict_members(
    net: CalAquaCausiloNet,
    x_members: Tensor,
    y_members: Tensor,
    num_classes: int,
    kind: str,
    dataset: Any,
    members: slice,
    comps: tuple[str, ...],
    cycle: bool = False,
) -> np.ndarray:
  """Predict across ensemble members and combine in original label space.

  With ``cycle``, member ``j`` uses adapter ``j % len(net.ensemble)`` of the
  bagged fold adapters.

  Args:
    net: Adapted Causilo network.
    x_members: Prepared member features.
    y_members: Prepared context targets per member.
    num_classes: Number of classes (0 for regression).
    kind: Task kind.
    dataset: Causilo dataset state.
    members: Slice of ensemble members.
    comps: Active adapter components.
    cycle: Whether to cycle across bagged fold adapters per member.

  Returns:
    Combined predictions in original label space.
  """
  outs = []
  with torch.inference_mode():
    for j in range(x_members.size(0)):
      if cycle and comps and net.ensemble is not None:
        net.load_state_dict(net.ensemble[j % len(net.ensemble)], strict=False)
      pred = net(x_members[j : j + 1], y_members[j : j + 1], num_classes, comps)
      outs.append(pred.float().cpu().numpy())
  return combine_members(np.concatenate(outs, axis=0), dataset, members, kind)


def _episode_loss(out: Tensor, y_query: Tensor, kind: str) -> Tensor:
  if kind != "regression":
    return F.cross_entropy(out.flatten(0, -2).float(), y_query.flatten().long())
  target = y_query.float().unsqueeze(-1)
  pred = out.float()
  diff = target - pred
  levels = torch.linspace(0.0, 1.0, pred.size(-1) + 2, device=pred.device)[1:-1]
  pinball = torch.maximum(levels * diff, (levels - 1) * diff).mean()
  scale = target.std().clamp_min(1e-6)
  huber = F.huber_loss(pred.mean(-1, keepdim=True) / scale, target / scale)
  return pinball / scale + 0.5 * huber


# ---------------------------------------------------------------------------
# Cross-fitted adaptation with shrinkage selection (training split only)
# ---------------------------------------------------------------------------
def _crossfit_repeat(
    net: CalAquaCausiloNet,
    pool: dict[str, Any],
    *,
    variants: list[tuple[str, ...]],
    eval_epochs: list[int],
    kind: str,
    params: dict[str, Any],
    generator: torch.Generator,
    deadline: float | None,
) -> dict[str, Any]:
  """Run one K-fold cross-fitting repeat on a random partition of pool rows.

  Each training episode draws a random ensemble member, so the adapters see the
  library's member preprocessing (feature signs, class permutations).
  Out-of-fold predictions use the first ``val_estimators`` members, combined as
  the library combines them.

  Args:
    net: Adapted Causilo network.
    pool: Training pool dictionary (``x``, ``y``, ``target``, ``dataset``,
      ``num_classes``).
    variants: Adapter component tuples to evaluate.
    eval_epochs: Epoch checkpoints at which to evaluate and snapshot adapters.
    kind: Task kind.
    params: Adaptation hyperparameter dictionary.
    generator: Random number generator for partitions and episode sampling.
    deadline: Optional ``time.monotonic()`` deadline.

  Returns:
    Dictionary containing baseline fold predictions/metrics and per-variant,
    per-epoch out-of-fold predictions and adapter state dicts.

  Raises:
    AdaptationTimeoutError: If ``time.monotonic()`` exceeds ``deadline``.
  """
  x_pool, y_pool = pool["x"], pool["y"]
  target, dataset = pool["target"], pool["dataset"]
  num_classes, device = pool["num_classes"], x_pool.device
  num_members, n = x_pool.shape[0], x_pool.shape[1]
  num_folds = params["folds"]
  members = slice(0, min(num_members, params["val_estimators"]))
  fold_of = torch.randperm(n, generator=generator, device=device) % num_folds
  folds = [
      (
          (fold_of != k).nonzero().squeeze(-1),
          (fold_of == k).nonzero().squeeze(-1),
      )
      for k in range(num_folds)
  ]

  def evaluate(k: int, comps: tuple[str, ...]) -> np.ndarray:
    tr, va = folds[k]
    x = torch.cat([x_pool[members, tr], x_pool[members, va]], dim=1)
    return predict_members(
        net,
        x,
        y_pool[members][:, tr],
        num_classes,
        kind,
        dataset,
        members,
        comps,
    )

  def fold_target(k: int) -> Tensor:
    return target[folds[k][1].cpu()]

  base = [evaluate(k, ()) for k in range(num_folds)]
  out: dict[str, Any] = {
      "base": [
          (torch.from_numpy(p), fold_target(k)) for k, p in enumerate(base)
      ],
      "preds": {},
      "states": {},
  }
  out["base_metric"] = [_metric(p, t, kind) for p, t in out["base"]]
  for variant in variants:
    net.components = variant
    preds = {e: [] for e in eval_epochs}
    states = {e: [] for e in eval_epochs}
    for k in range(num_folds):
      tr, _ = folds[k]
      net.load_state_dict(net.init_state, strict=False)
      adapter = net.adapter_parameters()
      opt = torch.optim.AdamW(
          adapter, lr=params["lr"], weight_decay=params["weight_decay"]
      )
      # Dynamic loss scaling: without it the float16 backward through the
      # frozen network distorts the adapter gradients.
      scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
      n_tr = tr.numel()
      cell_cap = max(
          256, params["max_episode_cells"] // max(1, x_pool.size(-1))
      )
      n_ep = min(n_tr, params["max_episode"], cell_cap)
      n_ctx = int(params["context_frac"] * n_ep)
      for epoch in range(1, max(eval_epochs) + 1):
        for _ in range(params["iters_per_epoch"]):
          perm = torch.randperm(n_tr, generator=generator, device=device)
          rows = tr[perm[:n_ep]]
          j = int(
              torch.randint(
                  num_members, (1,), generator=generator, device=device
              )
          )
          x = x_pool[j : j + 1, rows]
          y = y_pool[j : j + 1, rows]
          pred = net(x, y[:, :n_ctx], num_classes, variant)
          loss = (
              _episode_loss(pred, y[:, n_ctx:], kind)
              + params["gate_l2"] * net.gate_penalty()
          )
          opt.zero_grad(set_to_none=True)
          if not torch.isfinite(loss):  # float16 overflow; keep finite state
            continue
          scaler.scale(loss).backward()
          scaler.unscale_(opt)
          torch.nn.utils.clip_grad_norm_(adapter, 1.0)
          scaler.step(opt)  # skipped when scaled gradients overflowed
          scaler.update()
        if deadline is not None and time.monotonic() > deadline:
          raise AdaptationTimeoutError
        if epoch in preds:
          preds[epoch].append(torch.from_numpy(evaluate(k, variant)))
          states[epoch].append(net.adapter_state())
    out["preds"][variant], out["states"][variant] = preds, states
  return out


def _rel_gains(
    rep: dict[str, Any],
    variant: tuple[str, ...],
    epoch: int,
    lam: float,
    kind: str,
) -> list[float]:
  """Compute per-fold relative error change for a candidate blend."""
  gains = []
  for k, (p_base, target) in enumerate(rep["base"]):
    p_adapted = rep["preds"][variant][epoch][k]
    if not torch.isfinite(p_adapted).all():  # never select a diverged adapter
      gains.append(1.0)
      continue
    if kind in {"binary", "multiclass"}:
      p = blend(p_base.double(), p_adapted.double(), lam, kind)
    else:
      p = (1 - lam) * p_base + lam * p_adapted
    m = _metric(p.float() if kind != "regression" else p, target, kind)
    b = rep["base_metric"][k]
    gains.append(
        0.0 if math.isnan(m) or math.isnan(b) else (m - b) / max(b, 1e-12)
    )
  return gains


def crossfit_select(
    net: CalAquaCausiloNet,
    pool: dict[str, Any],
    *,
    kind: str,
    params: dict[str, Any],
    generator: torch.Generator,
    deadline: float | None = None,
) -> dict[str, Any]:
  """Select on repeat A, confirm on repeat B, and bag fold adapters if accepted.

  Past ``deadline`` the adaptation is rejected (rule ``reject-time``), and so is
  an adaptation that does not fit in device memory (rule ``reject-memory``).

  Args:
    net: Adapted Causilo network (updated in place with accepted ensemble).
    pool: Training pool dictionary.
    kind: Task kind.
    params: Adaptation hyperparameter dictionary.
    generator: Random number generator.
    deadline: Optional ``time.monotonic()`` deadline.

  Returns:
    Selection summary dictionary including ``variant``, ``epoch``, ``mix``,
    ``rule``, and ``accepted``.
  """
  try:
    return _crossfit_select(
        net,
        pool,
        kind=kind,
        params=params,
        generator=generator,
        deadline=deadline,
    )
  except (AdaptationTimeoutError, torch.OutOfMemoryError) as error:
    rule = (
        "reject-time"
        if isinstance(error, AdaptationTimeoutError)
        else "reject-memory"
    )
    del error
    net.load_state_dict(net.init_state, strict=False)
    net.components, net.ensemble = (), None
    torch.cuda.empty_cache()
    return {
        "variant": (),
        "epoch": 0,
        "mix": 0.0,
        "a": None,
        "b": None,
        "rule": rule,
        "accepted": False,
    }


def _crossfit_select(
    net, pool, *, kind, params, generator, deadline
) -> dict[str, Any]:
  """Run repeat A selection and repeat B confirmation for cross-fitting."""
  variants = [tuple(v.split(",")) for v in params["variants"].split(";")]
  epochs = [int(e) for e in params["epoch_grid"].split(",")]
  mixes = [float(m) for m in params["mix_grid"].split(",")]
  se, min_wins = params["se_penalty"], params["min_fold_wins"]
  common = {
      "kind": kind,
      "params": params,
      "generator": generator,
      "deadline": deadline,
  }

  rep_a = _crossfit_repeat(
      net, pool, variants=variants, eval_epochs=epochs, **common
  )
  best = None
  for variant in variants:
    for epoch in epochs:
      for lam in mixes:
        sa = _summary(_rel_gains(rep_a, variant, epoch, lam, kind), se)
        if best is None or sa["ucb"] < best["a"]["ucb"]:
          best = {"variant": variant, "epoch": epoch, "mix": lam, "a": sa}
  assert best is not None
  pass_a = best["a"]["ucb"] < 0 and best["a"]["wins"] >= min_wins
  best["b"], best["rule"], accepted = None, "reject-A", False
  if pass_a:
    rep_b = _crossfit_repeat(
        net,
        pool,
        variants=[best["variant"]],
        eval_epochs=[best["epoch"]],
        **common,
    )
    sb = _summary(
        _rel_gains(rep_b, best["variant"], best["epoch"], best["mix"], kind), se
    )
    best["b"] = sb
    pooled = _summary(best["a"]["folds"] + sb["folds"], se)
    best["pooled"] = pooled
    pooled_ok = pooled["ucb"] < 0 and pooled["mean"] <= -params["min_gain"]
    regular = sb["mean"] < 0 and sb["wins"] >= min_wins
    if kind == "regression":
      high_var = float(np.std(sb["folds"], ddof=1)) >= abs(sb["mean"])
      bypass = (
          high_var
          and pooled["wins"] >= params["bypass_pooled_wins"]
          and sb["wins"] >= params["bypass_b_wins"]
      )
    else:
      bypass = False
      if kind == "binary":
        pooled_ok = pooled_ok and pooled["mean"] <= -params["binary_min_gain"]
    accepted = (regular or bypass) and pooled_ok
    if not (regular or bypass):
      best["rule"] = "reject-B"
    elif not pooled_ok:
      best["rule"] = "reject-pooled"
    elif regular:
      best["rule"] = "regular"
    else:
      best["rule"] = "bypass"
  best["accepted"] = accepted
  net.load_state_dict(net.init_state, strict=False)
  if accepted:
    bag = (
        rep_a["states"][best["variant"]][best["epoch"]]
        + rep_b["states"][best["variant"]][best["epoch"]]
    )
    net.components = best["variant"]
    net.ensemble = bag
  else:
    net.components, net.ensemble, best["mix"] = (), None, 0.0
  return best
