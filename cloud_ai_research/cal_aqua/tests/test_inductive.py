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

"""Inductiveness tests for the adapted Causilo network.

The adapted Causilo network trains and predicts each query row from the context
and that row alone. Run with ``pytest tests`` (runs on the CPU in float32,
where the comparison is exact up to rounding; needs the Causilo 1.5
checkpoints).
"""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
torch = pytest.importorskip("torch")
causilo = pytest.importorskip("causilo")


@pytest.fixture(autouse=True)
def _single_thread():
  """Pin CPU to one thread so reduction rounding stays consistent."""
  threads = torch.get_num_threads()
  torch.set_num_threads(1)
  yield
  torch.set_num_threads(threads)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_adapted_predictions_are_inductive(task):
  """Verify adapter gradients flow and query rows do not interact."""
  # pylint: disable=g-import-not-at-top
  from cal_aqua.network import CalAquaCausiloNet
  from causilo import CausiloClassifier
  from causilo import CausiloRegressor
  from causilo.v1_5.data.dataset import join_context
  # pylint: enable=g-import-not-at-top

  rng = np.random.default_rng(0)
  features = pd.DataFrame(
      rng.normal(size=(364, 6)), columns=[f"f{i}" for i in range(6)]
  )
  features["c"] = pd.Categorical(rng.choice(list("xyz"), len(features)))
  if task == "classification":
    y = (features["f0"] + rng.normal(size=len(features)) > 0).astype(int)
    y = y.to_numpy()
    est = CausiloClassifier(device="cpu", random_state=0)
  else:
    y = (2 * features["f0"] + rng.normal(size=len(features))).to_numpy()
    est = CausiloRegressor(device="cpu", random_state=0)
  x_train, x_test = features.iloc[:300], features.iloc[300:]
  est.fit(x_train, y[:300])
  dataset = est._engine.state.dataset  # pylint: disable=protected-access
  net = CalAquaCausiloNet(
      est._engine.model, task=task  # pylint: disable=protected-access
  )
  comps = ("sqla", "cfrc", "head")
  # Open every gate at the scale kept by the gate penalty so each adapter acts.
  with torch.no_grad():
    for name, param in net.named_parameters():
      if not name.startswith("base.") and name.endswith("gate"):
        param.uniform_(0.05, 0.15)

  train = dataset.training_table()
  y_member = torch.from_numpy(dataset.targets_for(slice(0, 1))).float()

  # The adapters receive gradients through the frozen network.
  x_fit = torch.from_numpy(dataset.signed_views(train, slice(0, 1))).float()
  net.components = comps
  loss = (
      net(x_fit, y_member[:, :200], dataset.num_classes).float().square().mean()
  )
  loss.backward()
  # Every SQLA / C-FRC parameter and the head gate get a gradient (the head's
  # other task branch is unused).
  trained = [net.head.gate]
  for comp_name in ("sqla", "cfrc"):
    trained.extend(getattr(net, comp_name).parameters())
  assert all(p.grad is not None for p in trained)
  assert all(p.grad is None for p in net.base.parameters())

  def predict(rows: pd.DataFrame, active_comps=comps) -> np.ndarray:
    layout = dataset.encoder.query_layout(rows)
    query = dataset.query_table(rows, slice(0, len(rows)), layout=layout)
    joined = join_context(train, query)
    x = torch.from_numpy(dataset.signed_views(joined, slice(0, 1))).float()
    with torch.inference_mode():
      out = net(x, y_member, dataset.num_classes, active_comps)
      return out.float().cpu().numpy()[0]

  full, base = predict(x_test), predict(x_test, ())
  assert not np.allclose(
      full, base, rtol=1e-3, atol=1e-4
  ), "the adapters must change the prediction"

  # Kernels round differently for other batch shapes; Causilo 1.5 alone shows
  # that noise floor. A query-coupled prediction would move far beyond it.
  def deviation(rows_fn, active_comps) -> float:
    actual = rows_fn(active_comps)
    ref = (full if active_comps else base)[: len(actual)]
    return float(np.abs(actual - ref).max())

  decoys = x_test.iloc[:40].copy()
  decoys["f0"] += 10.0
  probes = {
      "alone": lambda c: np.concatenate(
          [predict(x_test.iloc[[i]], c) for i in range(8)]
      ),
      "reversed": lambda c: predict(x_test.iloc[::-1], c)[::-1],
      "decoys": lambda c: predict(pd.concat([x_test.iloc[:8], decoys]), c)[:8],
  }
  scale = float(np.abs(full).max())
  for name, rows_fn in probes.items():
    noise = deviation(rows_fn, ())
    assert deviation(rows_fn, comps) <= 10 * noise + 1e-5 * scale, name
