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

"""Unit tests for CalAquaCausilo15Model serialization and device switching.

Verifies that ``CalAquaCausilo15Model`` preserves ``Causilo15Model``'s
``pickles_pretrained_weights: False`` and ``_set_device`` contracts by keeping
only CPU adapter state dicts and lazily binding ``CalAquaCausiloNet`` to the
active ``self.model._engine`` on prediction.
"""

from __future__ import annotations

from collections.abc import Iterator
import contextlib
import gc
import importlib
import os
import pathlib
import pickle
import sys
import types
from typing import Any
import unittest
from unittest import mock
import weakref

try:
  import numpy as np  # pylint: disable=g-import-not-at-top
  import torch  # pylint: disable=g-import-not-at-top
except ImportError:
  np = None
  torch = None

_PACKAGE_ROOT = str(pathlib.Path(os.path.abspath(__file__)).parent.parent)
_WIDTH = 8
_COLUMN_DEPTH = 1
_ROW_LATENTS = 2
_PRED_WIDTH = 8
_NUM_QUANTILES = 5


if torch is not None:

  class _FakeColumnLayer(torch.nn.Module):

    def forward(self, h: torch.Tensor, num_ctx: int) -> torch.Tensor:
      del num_ctx
      return h

  class _FakeRowLayer(torch.nn.Module):

    def forward(
        self,
        latents: torch.Tensor,
        features: torch.Tensor,
        packed: bool = True,
    ) -> torch.Tensor:
      del packed
      return torch.cat([latents, features], dim=-2)

  class _FakeRowBlock(torch.nn.Module):

    def __init__(self, width: int, num_latents: int, depth: int) -> None:
      super().__init__()
      self.latents = torch.nn.Parameter(torch.zeros(num_latents, width))
      self.layers = torch.nn.ModuleList(
          _FakeRowLayer() for _ in range(depth)
      )

    def pool_latents(self, out: torch.Tensor) -> torch.Tensor:
      return out[:, :, : _ROW_LATENTS, :].mean(dim=-2)

  class _FakeHead(torch.nn.Module):

    def __init__(self, width: int, out_dim: int) -> None:
      super().__init__()
      self.proj = torch.nn.Linear(width, out_dim)

    def normalize(self, rows: torch.Tensor) -> torch.Tensor:
      return rows

    def forward(self, rows: torch.Tensor) -> torch.Tensor:
      return self.proj(rows).float()

  class _FakePredictionBlock(torch.nn.Module):

    def __init__(self, width: int, out_dim: int) -> None:
      super().__init__()
      self.layers = torch.nn.ModuleList()
      self.head = _FakeHead(width, out_dim)

    def add_context_targets(
        self, rows: torch.Tensor, y: torch.Tensor
    ) -> torch.Tensor:
      del y
      return rows

  class _FakeBackbone(torch.nn.Module):
    """Minimal frozen Causilo 1.5 backbone that refuses to be pickled."""

    def __init__(self, task: str, device: str = "cpu") -> None:
      super().__init__()
      self.task = task
      self.poisoned = False
      self.forward_calls = 0
      self.config = types.SimpleNamespace(
          width=_WIDTH,
          column_depth=_COLUMN_DEPTH,
          prediction_width=_PRED_WIDTH,
      )
      out_dim = _NUM_QUANTILES if task == "regression" else 10
      self.embed = torch.nn.Linear(1, _WIDTH)
      self.columns = types.SimpleNamespace(
          layers=torch.nn.ModuleList(
              _FakeColumnLayer() for _ in range(_COLUMN_DEPTH)
          )
      )
      self.row = _FakeRowBlock(_WIDTH, _ROW_LATENTS, _COLUMN_DEPTH)
      self.prediction = _FakePredictionBlock(_PRED_WIDTH, out_dim)
      # Use deterministic weights so reloading on unpickle/_set_device matches.
      gen = torch.Generator().manual_seed(0)
      with torch.no_grad():
        for param in self.parameters():
          param.copy_(torch.randn(param.shape, generator=gen) * 0.2)
      self.to(device)

    def feature_embedding(
        self,
        cells: torch.Tensor,
        reference: Any,
        column_targets: torch.Tensor,
    ) -> torch.Tensor:
      del reference, column_targets
      if self.poisoned:
        raise RuntimeError("stale backbone used after _set_device")
      self.forward_calls += 1
      return self.embed(cells)

    def __reduce__(self):
      raise AssertionError(
          "pretrained Causilo backbone weights must not be pickled"
      )


class _FakeEncoder:

  def query_layout(self, x: Any) -> dict[str, int]:
    return {"ncols": x.shape[1]}


class _FakeDataset:
  """Minimal Causilo dataset state compatible with model.py and network.py."""

  def __init__(
      self,
      train_x: Any,
      train_y: Any,
      *,
      num_classes: int,
      num_members: int = 2,
  ) -> None:
    self._train_x = np.asarray(train_x, dtype=np.float32)
    self._train_y = np.asarray(train_y)
    self.num_classes = num_classes
    self._num_members = num_members
    self.codec = None
    self.frequencies = None
    self.targets = self._train_y
    self.target_limits = None
    self.target_preprocessor = None
    self.encoder = _FakeEncoder()
    self.ensemble = types.SimpleNamespace(
        class_permutations=None,
        target_signs=np.ones(num_members, dtype=np.float32),
        trim_count=0,
    )

  def training_table(self) -> Any:
    return self._train_x

  def query_table(self, x: Any, rows: slice, layout: Any) -> Any:
    del layout
    return np.asarray(x, dtype=np.float32)[rows]

  def signed_views(self, table: Any, members: slice) -> Any:
    idxs = range(*members.indices(self._num_members))
    return np.stack([table for _ in idxs], axis=0)

  def targets_for(self, members: slice) -> Any:
    idxs = range(*members.indices(self._num_members))
    return np.stack([self._train_y for _ in idxs], axis=0)


class _FakeEngine:

  def __init__(
      self, dataset: _FakeDataset, task: str, device: str = "cpu"
  ) -> None:
    self.device = torch.device(device)
    self.model = _FakeBackbone(task=task, device=device)
    self.state = types.SimpleNamespace(dataset=dataset, runner=object())


class _FakeEstimator:
  """Minimal Causilo estimator mimicking export_estimator/import_estimator."""

  def __init__(
      self,
      dataset: _FakeDataset,
      task: str,
      classes: Any = None,
      device: str = "cpu",
  ) -> None:
    self._task = task
    self._device_str = device
    self.classes_ = classes
    self._engine = _FakeEngine(dataset, task=task, device=device)

  def __getstate__(self) -> dict[str, Any]:
    # Like causilo.serialization.export_estimator, omit the pretrained network.
    return {
        "_task": self._task,
        "_device_str": self._device_str,
        "classes_": self.classes_,
        "dataset": self._engine.state.dataset,
    }

  def __setstate__(self, state: dict[str, Any]) -> None:
    self._task = state["_task"]
    self._device_str = state["_device_str"]
    self.classes_ = state["classes_"]
    self._engine = _FakeEngine(
        state["dataset"], task=self._task, device=self._device_str
    )


class _FakeCausilo15Model:
  """Minimal stand-in for tabarena.models.causilo.model.Causilo15Model."""

  def __init__(self, problem_type: str, random_seed: int = 0) -> None:
    self.problem_type = problem_type
    self.random_seed = random_seed
    if problem_type == "regression":
      self.num_classes = 0
    elif problem_type == "binary":
      self.num_classes = 2
    else:
      self.num_classes = 3
    self.model: _FakeEstimator | None = None

  def preprocess(self, x: Any, **kwargs) -> Any:
    del kwargs
    return x

  def _convert_proba_to_unified_form(self, proba: Any) -> Any:
    if self.problem_type == "binary":
      return proba[:, 1]
    return proba

  def _fit(self, x: Any, y: Any, **kwargs) -> None:
    del kwargs
    task = (
        "regression" if self.problem_type == "regression" else "classification"
    )
    num_classes = 0 if task == "regression" else self.num_classes
    dataset = _FakeDataset(x, y, num_classes=num_classes)
    classes = None if task == "regression" else np.arange(num_classes)
    self.model = _FakeEstimator(dataset, task=task, classes=classes)

  def _predict_proba(self, x: Any, **kwargs) -> Any:
    del kwargs
    n = len(x)
    if self.problem_type == "regression":
      return np.full(n, 0.5, dtype=np.float32)
    if self.problem_type == "binary":
      return np.full(n, 0.4, dtype=np.float32)
    return np.full(
        (n, self.num_classes), 1.0 / self.num_classes, dtype=np.float32
    )

  def _set_device(self, device: str) -> None:
    # Mirrors CausiloModelBase._set_device: re-imports self.model into a new
    # estimator with a new engine and backbone on `device`.
    state = self.model.__getstate__()
    state["_device_str"] = str(device)
    estimator = _FakeEstimator.__new__(_FakeEstimator)
    estimator.__setstate__(state)
    self.model = estimator


def _install_fake_causilo_modules() -> dict[str, types.ModuleType]:
  """Build minimal fake `causilo` and `tabarena` modules for unit testing."""
  causilo_mod = types.ModuleType("causilo")
  causilo_v15 = types.ModuleType("causilo.v1_5")
  causilo_data = types.ModuleType("causilo.v1_5.data")
  causilo_dataset = types.ModuleType("causilo.v1_5.data.dataset")
  causilo_dataset.join_context = lambda train, query: np.concatenate(
      [train, query], axis=0
  )

  causilo_nn = types.ModuleType("causilo.v1_5.nn")
  causilo_model_config = types.ModuleType("causilo.v1_5.nn.model_config")
  causilo_model_config.NUM_QUANTILES = _NUM_QUANTILES
  causilo_model_config.ROW_LATENTS = _ROW_LATENTS
  causilo_ecdf = types.ModuleType("causilo.v1_5.nn.ecdf")
  causilo_ecdf.fit_ecdf_context = lambda cells, num_ctx: None

  causilo_exec = types.ModuleType("causilo.v1_5.execution")
  causilo_outputs = types.ModuleType("causilo.v1_5.execution.outputs")

  def _classification_probabilities(outputs: Any, orders: Any) -> Any:
    del orders
    t = torch.from_numpy(outputs).float()
    return torch.softmax(t, dim=-1).mean(dim=0).numpy()

  def _regression_predictions(
      means: Any,
      preprocessor: Any,
      signs: Any,
      output_type: str = "mean",
      levels: Any = None,
  ) -> Any:
    del preprocessor, signs, output_type, levels
    return means.mean(axis=0)

  causilo_outputs.classification_probabilities = _classification_probabilities
  causilo_outputs.regression_predictions = _regression_predictions
  causilo_outputs.trimmed_member_quantiles = lambda *args, **kwargs: (
      None,
      None,
      None,
  )
  causilo_outputs.trimmed_regression_predictions = (
      lambda reduced, *args, **kwargs: reduced.mean(axis=0)
  )

  causilo_quantiles = types.ModuleType("causilo.v1_5.execution.quantiles")
  causilo_quantiles.regression_stats = lambda raw, stat, levels: raw.mean(
      dim=-1
  )

  tabarena_mod = types.ModuleType("tabarena")
  tabarena_models = types.ModuleType("tabarena.models")
  tabarena_causilo = types.ModuleType("tabarena.models.causilo")
  tabarena_causilo_model = types.ModuleType("tabarena.models.causilo.model")
  tabarena_causilo_model.Causilo15Model = _FakeCausilo15Model

  return {
      "causilo": causilo_mod,
      "causilo.v1_5": causilo_v15,
      "causilo.v1_5.data": causilo_data,
      "causilo.v1_5.data.dataset": causilo_dataset,
      "causilo.v1_5.nn": causilo_nn,
      "causilo.v1_5.nn.model_config": causilo_model_config,
      "causilo.v1_5.nn.ecdf": causilo_ecdf,
      "causilo.v1_5.execution": causilo_exec,
      "causilo.v1_5.execution.outputs": causilo_outputs,
      "causilo.v1_5.execution.quantiles": causilo_quantiles,
      "tabarena": tabarena_mod,
      "tabarena.models": tabarena_models,
      "tabarena.models.causilo": tabarena_causilo,
      "tabarena.models.causilo.model": tabarena_causilo_model,
  }


@contextlib.contextmanager
def _fake_model_module() -> Iterator[types.ModuleType]:
  """Load `cal_aqua.model` against the fake Causilo/TabArena modules."""
  if _PACKAGE_ROOT not in sys.path:
    sys.path.insert(0, _PACKAGE_ROOT)
  fakes = _install_fake_causilo_modules()
  saved = {name: sys.modules.get(name) for name in (*fakes, "cal_aqua.model")}
  try:
    sys.modules.update(fakes)
    sys.modules.pop("cal_aqua.model", None)
    model_mod = importlib.import_module("cal_aqua.model")
    yield model_mod
  finally:
    for name, original in saved.items():
      if original is None:
        sys.modules.pop(name, None)
      else:
        sys.modules[name] = original


def _make_accepted_crossfit(comps: tuple[str, ...], mix: float = 0.75):
  """Return a deterministic crossfit_select stub that accepts two fold states."""

  def _stub(net, pool, *, kind, params, generator, deadline=None):
    del pool, kind, params, generator, deadline
    states = []
    for scale in (0.2, 0.35):
      with torch.no_grad():
        for name, param in net.named_parameters():
          if not name.startswith("base.") and name.endswith("gate"):
            param.fill_(scale)
      states.append(net.adapter_state())
    net.load_state_dict(net.init_state, strict=False)
    net.components = comps
    net.ensemble = states
    return {
        "variant": comps,
        "epoch": 4,
        "mix": mix,
        "rule": "regular",
        "accepted": True,
    }

  return _stub


def _make_rejected_crossfit():
  """Return a crossfit_select stub that rejects adaptation."""

  def _stub(net, pool, *, kind, params, generator, deadline=None):
    del pool, kind, params, generator, deadline
    net.components, net.ensemble = (), None
    return {
        "variant": (),
        "epoch": 0,
        "mix": 0.0,
        "rule": "reject-A",
        "accepted": False,
    }

  return _stub


@unittest.skipIf(torch is None or np is None, "requires torch and numpy")
class CalAquaCausilo15ModelTest(unittest.TestCase):
  """Tests for serialization, device switching, and fallback paths."""

  def _fit_model(
      self,
      model_mod: types.ModuleType,
      *,
      problem_type: str = "regression",
      n_rows: int = 210,
      crossfit_fn: Any = None,
  ):
    """Fit a CalAquaCausilo15Model with synthetic data and a stubbed selector."""
    rng = np.random.default_rng(0)
    x_train = rng.normal(size=(n_rows, 4)).astype(np.float32)
    if problem_type == "regression":
      y_train = (x_train[:, 0] + 0.5).astype(np.float32)
    elif problem_type == "binary":
      y_train = (x_train[:, 0] > 0).astype(np.int64)
    else:
      y_train = (np.arange(n_rows) % 3).astype(np.int64)
    x_test = rng.normal(size=(12, 4)).astype(np.float32)

    model = model_mod.CalAquaCausilo15Model(problem_type=problem_type)
    if crossfit_fn is None:
      crossfit_fn = _make_accepted_crossfit(("sqla", "cfrc", "head"))
    with mock.patch(
        "cal_aqua.network.crossfit_select", side_effect=crossfit_fn
    ):
      model._fit(x_train, y_train)  # pylint: disable=protected-access
    return model, x_test

  def test_pickle_omits_pretrained_weights_and_preserves_predictions(self):
    """Verify pickling drops pretrained weights and preserves predictions."""
    for problem_type in ("regression", "binary", "multiclass"):
      with self.subTest(problem_type=problem_type):
        with _fake_model_module() as model_mod:
          model, x_test = self._fit_model(model_mod, problem_type=problem_type)

          self.assertFalse(hasattr(model, "_net"))
          self.assertIsNotNone(model._adapter_ensemble)  # pylint: disable=protected-access
          for state in model._adapter_ensemble:  # pylint: disable=protected-access
            self.assertTrue(state)
            for key, tensor in state.items():
              self.assertFalse(key.startswith("base."))
              self.assertEqual(tensor.device.type, "cpu")
              self.assertFalse(tensor.requires_grad)

          base_preds = _FakeCausilo15Model._predict_proba(model, x_test)  # pylint: disable=protected-access
          expected = model._predict_proba(x_test)  # pylint: disable=protected-access
          self.assertFalse(np.allclose(expected, base_preds))

          # _FakeBackbone.__reduce__ raises if pretrained weights are reached.
          payload = pickle.dumps(model)
          restored = pickle.loads(payload)  # pylint: disable=g-unsafe-pickle-load
          actual = restored._predict_proba(x_test)  # pylint: disable=protected-access

          np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)

  def test_set_device_releases_old_backbone_and_rebinds_lazily(self):
    """Verify _set_device drops old backbone references and rebinds lazily."""
    with _fake_model_module() as model_mod:
      model, x_test = self._fit_model(model_mod, problem_type="regression")
      base_preds = _FakeCausilo15Model._predict_proba(model, x_test)  # pylint: disable=protected-access
      expected = model._predict_proba(x_test)  # pylint: disable=protected-access
      self.assertFalse(np.allclose(expected, base_preds))

      # Verify _set_device leaves no lingering reference to the old backbone.
      old_backbone_ref = weakref.ref(model.model._engine.model)  # pylint: disable=protected-access
      model._set_device("cpu")  # pylint: disable=protected-access
      gc.collect()
      self.assertIsNone(old_backbone_ref())

      # Poison a retained reference to the previous backbone, switch again, and
      # verify prediction uses only the newly rebound backbone.
      previous_backbone = model.model._engine.model  # pylint: disable=protected-access
      model._set_device("cpu")  # pylint: disable=protected-access
      previous_backbone.poisoned = True
      new_backbone = model.model._engine.model  # pylint: disable=protected-access
      self.assertIsNot(new_backbone, previous_backbone)

      actual = model._predict_proba(x_test)  # pylint: disable=protected-access
      self.assertGreater(new_backbone.forward_calls, 0)
      np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)

  def test_predict_inside_inference_mode_matches_default(self):
    """Verify lazy adapter construction works under torch.inference_mode."""
    with _fake_model_module() as model_mod:
      model, x_test = self._fit_model(model_mod, problem_type="binary")
      expected = model._predict_proba(x_test)  # pylint: disable=protected-access
      with torch.inference_mode():
        actual = model._predict_proba(x_test)  # pylint: disable=protected-access
      np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)

  def test_rejected_and_skipped_adaptations_fall_back_and_pickle(self):
    """Verify rejected/skipped adaptations store no adapters and pickle."""
    with _fake_model_module() as model_mod:
      for label, kwargs in (
          ("rejected", {"crossfit_fn": _make_rejected_crossfit()}),
          ("skipped_small_n", {"n_rows": 20}),
      ):
        with self.subTest(case=label):
          model, x_test = self._fit_model(model_mod, **kwargs)
          self.assertIsNone(model._adapter_ensemble)  # pylint: disable=protected-access
          self.assertEqual(model._mix, 0.0)  # pylint: disable=protected-access

          restored = pickle.loads(pickle.dumps(model))  # pylint: disable=g-unsafe-pickle-load
          preds = restored._predict_proba(x_test)  # pylint: disable=protected-access
          np.testing.assert_allclose(preds, np.full(len(x_test), 0.5))

  def test_oom_during_adapted_prediction_falls_back_to_base(self):
    """Verify torch.OutOfMemoryError falls back to Causilo 1.5 predictions."""
    with _fake_model_module() as model_mod:
      model, x_test = self._fit_model(model_mod, problem_type="regression")
      with mock.patch.object(
          model, "_predict_adapted", side_effect=torch.OutOfMemoryError("oom")
      ):
        preds = model._predict_proba(x_test)  # pylint: disable=protected-access
      np.testing.assert_allclose(preds, np.full(len(x_test), 0.5))


if __name__ == "__main__":
  unittest.main()
