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

"""AutoGluon model running Causilo 1.5 with the CAL-AQUA adaptation.

The Causilo 1.5 part is TabArena's own ``Causilo15Model`` (the library's task
defaults), so a rejected adaptation predicts exactly like the Causilo-1.5
entrant's refit model.
"""

from __future__ import annotations

import time
from typing import Any, TYPE_CHECKING

import numpy as np
from tabarena.models.causilo.model import Causilo15Model

#: Adaptation hyperparameters, fixed a priori for every dataset.
CAL_AQUA_DEFAULTS: dict[str, Any] = {
    "folds": 4,  # cross-fitting folds per repeat
    "epoch_grid": "4,8,12,16",
    "iters_per_epoch": 10,
    "lr": 3e-4,
    "weight_decay": 1e-2,
    "gate_l2": 1e-2,  # shrinkage of the tanh gates toward Causilo 1.5
    "context_frac": 0.8,  # context share of each training episode
    "val_estimators": 4,  # estimators of the out-of-fold predictions
    "mix_grid": "0.25,0.5,0.75,1.0",  # blend weights of the adapted model
    "se_penalty": 1.0,
    "min_fold_wins": 3,
    "min_gain": 1e-3,
    "variants": "sqla,cfrc;sqla,cfrc,head",
    "window": 8,  # half-window of the quantile band
    "rank": 16,
    # Polya-Dirichlet prior strength of the categorical ordering
    "alpha0": 10.0,
    # High-variance bypass (regression only): pooled wins of 8 ...
    "bypass_pooled_wins": 5,
    # ... and wins of 4 on repeat B
    "bypass_b_wins": 2,
    # Binary: pooled 1-AUC gain must exceed the AUC noise floor
    "binary_min_gain": 5e-3,
    # Below this, cross-fitting is too noisy: Causilo 1.5 alone
    "min_rows": 200,
    # Cross-fitting pool (training rows), subsampled above
    "max_pool": 4096,
    "max_episode": 2048,
    "max_episode_cells": 2**18,
}

if TYPE_CHECKING:
  import pandas as pd  # pylint: disable=g-import-not-at-top


class CalAquaCausilo15Model(Causilo15Model):
  """Causilo 1.5 with CAL-AQUA adapters selected by training cross-fitting.

  ``fit_deadline`` (a ``time.monotonic()`` value, set by the system) bounds the
  adaptation; past it, the model predicts with Causilo 1.5 alone, as it does
  when the adapted network does not fit in the device memory. Datasets with more
  than ten classes (error-correcting output codes) or below ``min_rows``
  training rows also use Causilo 1.5 alone.

  Only the accepted CPU adapter state dicts and hyperparameters are retained on
  the model; ``CalAquaCausiloNet`` is constructed lazily against the current
  ``self.model._engine`` during prediction so pickling preserves
  ``CausiloModelBase``'s ``pickles_pretrained_weights: False`` contract and
  ``_set_device`` never leaves a stale backbone or device-bound adapters.
  """

  ag_key = "CAL-AQUA-CAUSILO-1.5"
  ag_name = "CalAquaCausilo15"

  fit_deadline: float | None = None

  def _fit(self, X, y, **kwargs):  # pylint: disable=invalid-name
    # pylint: disable=g-import-not-at-top
    from cal_aqua.network import CalAquaCausiloNet
    from cal_aqua.network import crossfit_select
    import torch
    # pylint: enable=g-import-not-at-top

    super()._fit(X, y, **kwargs)
    self._mix: float = 0.0
    self._adapter_components: tuple[str, ...] = ()
    self._adapter_ensemble: list[dict[str, Any]] | None = None
    self._adapter_config: dict[str, int] | None = None
    self.adaptation: dict[str, Any] = {"rule": "skip", "accepted": False}
    params = dict(CAL_AQUA_DEFAULTS)
    engine = self.model._engine  # pylint: disable=protected-access
    state = engine.state
    dataset = getattr(state, "dataset", None)
    kind = (
        "regression" if self.problem_type == "regression" else self.problem_type
    )
    n = len(y)
    if (
        dataset is None
        # Sampled contexts (max_context) are not adapted.
        or not hasattr(state, "runner")
        or dataset.codec is not None  # more than ten classes
        or dataset.frequencies is not None
        or len(dataset.targets) != n
        or n < params["min_rows"]
    ):
      print(f"[CAL-AQUA] task={kind} n={n} {self.adaptation}", flush=True)
      return
    device = engine.device
    seed = self.random_seed if isinstance(self.random_seed, int) else 0
    task = "regression" if kind == "regression" else "classification"
    net = CalAquaCausiloNet(
        engine.model, task=task, window=params["window"], rank=params["rank"]
    )

    train = dataset.training_table()
    members = slice(None)
    x_all = torch.from_numpy(dataset.signed_views(train, members)).float()
    y_all = torch.from_numpy(dataset.targets_for(members)).float()
    if kind == "regression":
      target = torch.from_numpy(np.asarray(y, dtype=np.float64))
    else:
      target = torch.from_numpy(np.asarray(dataset.targets, dtype=np.int64))
    keep = torch.arange(n)
    if n > params["max_pool"]:  # cross-fitting pool cap (large datasets only)
      perm = torch.randperm(
          n, generator=torch.Generator().manual_seed(seed + 7)
      )
      keep = perm[: params["max_pool"]]
    pool = {
        "x": x_all[:, keep].to(device),
        "y": y_all[:, keep].to(device),
        "target": target[keep],
        "dataset": dataset,
        "num_classes": dataset.num_classes,
    }
    generator = torch.Generator(device).manual_seed(seed + 1)
    start = time.perf_counter()
    info = crossfit_select(
        net,
        pool,
        kind=kind,
        params=params,
        generator=generator,
        deadline=self.fit_deadline,
    )
    self._mix = info["mix"]
    if self._mix != 0.0 and net.components and net.ensemble:
      self._adapter_components = tuple(net.components)
      self._adapter_ensemble = [
          {
              k: v.detach().cpu().clone()
              for k, v in state.items()
              if not k.startswith("base.")
          }
          for state in net.ensemble
      ]
      self._adapter_config = {
          "window": params["window"],
          "rank": params["rank"],
      }
    del net
    self.adaptation = {
        "rule": info["rule"],
        "accepted": info["accepted"],
        "variant": "+".join(info["variant"]),
        "epoch": info["epoch"],
        "mix": info["mix"],
        "adapt_time_s": time.perf_counter() - start,
    }
    print(
        f"[CAL-AQUA] task={kind} n={n} pool={keep.numel()}"
        f" cols={x_all.size(-1)} {self.adaptation}",
        flush=True,
    )

  def _build_adapted_net(self, engine: Any):
    """Build an adapted network bound to ``engine``'s model and device."""
    # pylint: disable=g-import-not-at-top
    from cal_aqua.network import CalAquaCausiloNet
    import torch
    # pylint: enable=g-import-not-at-top

    task = (
        "regression" if self.problem_type == "regression" else "classification"
    )
    config = self._adapter_config or {}
    with torch.inference_mode(False):
      net = CalAquaCausiloNet(
          engine.model,
          task=task,
          window=config.get("window", CAL_AQUA_DEFAULTS["window"]),
          rank=config.get("rank", CAL_AQUA_DEFAULTS["rank"]),
      )
    net.components = self._adapter_components
    net.ensemble = self._adapter_ensemble
    return net

  def _predict_proba(self, X, **kwargs):  # pylint: disable=invalid-name
    p_base = super()._predict_proba(X, **kwargs)
    if (
        not self._adapter_ensemble
        or not self._adapter_components
        or self._mix == 0.0
    ):
      return p_base
    # pylint: disable=g-import-not-at-top
    from cal_aqua.modules import blend
    import torch
    # pylint: enable=g-import-not-at-top

    try:
      p_adapted = self._predict_adapted(self.preprocess(X, **kwargs))
    except torch.OutOfMemoryError:
      # Adapted network does not fit for this query: fall back to Causilo 1.5.
      torch.cuda.empty_cache()
      print(
          "[CAL-AQUA] adapted prediction out of device memory;"
          " using Causilo 1.5",
          flush=True,
      )
      return p_base
    # Rows whose adapted prediction overflowed keep the Causilo 1.5 prediction.
    if p_adapted.ndim == 1:
      finite = np.isfinite(p_adapted)
    else:
      finite = np.isfinite(p_adapted).all(axis=-1, keepdims=True)
    p_adapted = np.where(finite, p_adapted, p_base)
    if self.problem_type == "regression":
      return (1.0 - self._mix) * p_base + self._mix * p_adapted

    if p_base.ndim == 1:  # binary: probability of the positive class
      base_two = torch.from_numpy(np.stack([1.0 - p_base, p_base], axis=-1))
      adapt_two = torch.from_numpy(
          np.stack([1.0 - p_adapted, p_adapted], axis=-1)
      )
      blended = blend(
          base_two.double(), adapt_two.double(), self._mix, "binary"
      )
      return blended[:, 1].numpy().astype(p_base.dtype)
    out = blend(
        torch.from_numpy(p_base).double(),
        torch.from_numpy(p_adapted).double(),
        self._mix,
        "multiclass",
    )
    return out.numpy().astype(p_base.dtype)

  def _predict_adapted(self, X: pd.DataFrame) -> np.ndarray:  # pylint: disable=invalid-name
    """Compute adapted network predictions in AutoGluon's output form.

    Ensemble members cycle over the fold adapters. Each query row sees only the
    context, so processing query rows in chunks does not change predictions.

    Args:
      X: Preprocessed query feature DataFrame.

    Returns:
      Predicted regression values or class probabilities in unified AutoGluon
      format.
    """
    # pylint: disable=g-import-not-at-top
    import gc
    from cal_aqua.network import predict_members
    from causilo.v1_5.data.dataset import join_context
    import torch
    # pylint: enable=g-import-not-at-top

    engine = self.model._engine  # pylint: disable=protected-access
    dataset = engine.state.dataset
    device = engine.device
    kind = (
        "regression" if self.problem_type == "regression" else self.problem_type
    )
    net = self._build_adapted_net(engine)
    train = dataset.training_table()
    members = slice(None)
    y_all = torch.from_numpy(dataset.targets_for(members)).float().to(device)
    layout = dataset.encoder.query_layout(X)
    chunk = max(256, min(4096, 2**20 // max(1, X.shape[1])))
    parts = []
    for r in range(0, len(X), chunk):
      query = dataset.query_table(
          X, slice(r, min(len(X), r + chunk)), layout=layout
      )
      joined = join_context(train, query)
      x = torch.from_numpy(dataset.signed_views(joined, members)).float()
      x = x.to(device)
      parts.append(
          predict_members(
              net,
              x,
              y_all,
              dataset.num_classes,
              kind,
              dataset,
              members,
              net.components,
              cycle=True,
          )
      )
      del x
      gc.collect()
      torch.cuda.empty_cache()
    del net
    out = np.concatenate(parts, axis=0)
    if kind == "regression":
      return out
    ordered = np.zeros((len(X), self.num_classes), dtype=np.float32)
    ordered[:, np.asarray(self.model.classes_, dtype=int)] = out
    return self._convert_proba_to_unified_form(ordered)
