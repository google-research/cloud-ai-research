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

"""TabArena ExternalSystemModel wrapper for CAL-AQUA on Causilo 1.5."""

from __future__ import annotations

import time
from typing import Any, TYPE_CHECKING

import pandas as pd
from tabarena.benchmark.exec_models import ExternalSystemModel

if TYPE_CHECKING:
  # pylint: disable=g-import-not-at-top
  from autogluon.core.metrics import Scorer
  from tabarena.benchmark.task.metadata import ValidationMetadata
  # pylint: enable=g-import-not-at-top


class CalAquaSystemModel(ExternalSystemModel):
  """CAL-AQUA on a frozen Causilo 1.5, benchmarked as a TabArena system.

  The system owns its pipeline on the training data: AutoGluon's default feature
  generator and label encoding (the TabArena-v0.1 preprocessing), then Causilo
  1.5 (TabArena's ``Causilo15Model``, the library's task defaults) with gated
  adapter modules (quantile-band attention, correlation-guided row latents,
  prototype-transport head). The adapters are trained and selected by 4-fold
  cross-fitting on the training split (repeat A selects the variant, epoch and
  blend weight; an independent repeat B confirms it), and the prediction blends
  Causilo 1.5 with the adapted network. A rejected adaptation predicts with
  Causilo 1.5 alone. Every query row attends to training rows only.

  The adaptation stops at ``time_limit`` minus ``time_reserve_frac`` of it and
  then falls back to Causilo 1.5. The per-split ``random_state`` seeds Causilo
  1.5, the cross-fitting partitions and the adapter training.

  Codebase: https://github.com/nums-ai/causilo
  Weights: https://huggingface.co/nums-ai/causilo-1.5
  """

  warmup_modules = ("causilo", "causilo.v1_5.engine")
  warmup_torch_device = True

  def __init__(self, *, time_reserve_frac: float = 0.1, **kwargs):
    super().__init__(**kwargs)
    self.time_reserve_frac = time_reserve_frac
    self._feature_generator = None
    self._label_cleaner = None
    self._model = None
    self._adaptation = None

  def _fit_system(
      self,
      X: pd.DataFrame,  # pylint: disable=invalid-name
      y: pd.Series,
      *,
      target_name: str,
      problem_type: str,
      eval_metric: Scorer,
      validation_metadata: ValidationMetadata,
      num_cpus: int | None,
      num_gpus: int | None,
      memory_limit: float | None,
      time_limit: float | None,
      random_state: int | None,
  ):
    del target_name, validation_metadata, memory_limit
    # pylint: disable=g-import-not-at-top
    from autogluon.core.data.label_cleaner import LabelCleaner
    from autogluon.features import AutoMLPipelineFeatureGenerator
    from cal_aqua.model import CalAquaCausilo15Model
    import torch
    # pylint: enable=g-import-not-at-top

    start = time.monotonic()
    self._label_cleaner = LabelCleaner.construct(problem_type=problem_type, y=y)
    self._feature_generator = AutoMLPipelineFeatureGenerator(verbosity=0)
    X = self._feature_generator.fit_transform(X=X, y=y)
    y = self._label_cleaner.transform(y)

    self._model = CalAquaCausilo15Model(
        path="",
        name="CalAquaCausilo15",
        problem_type=problem_type,
        eval_metric=eval_metric,
        hyperparameters={},
    )
    if time_limit is not None:
      self._model.fit_deadline = (
          start + (1.0 - self.time_reserve_frac) * time_limit
      )
    fit_kwargs = {
        "num_gpus": (
            num_gpus if num_gpus is not None else int(torch.cuda.is_available())
        )
    }
    if num_cpus is not None:
      fit_kwargs["num_cpus"] = num_cpus
    self._model.fit(
        X=X,
        y=y,
        random_seed=random_state if random_state is not None else 0,
        **fit_kwargs,
    )
    self._adaptation = self._model.adaptation
    return self

  def _predict(self, X: pd.DataFrame) -> pd.Series:  # pylint: disable=invalid-name
    y_pred = self._model.predict(self._feature_generator.transform(X))
    return self._label_cleaner.inverse_transform(
        pd.Series(y_pred, index=X.index)
    )

  def _predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:  # pylint: disable=invalid-name
    # pylint: disable=g-import-not-at-top
    from autogluon.core.data.label_cleaner import LabelCleanerMulticlassToBinary
    # pylint: enable=g-import-not-at-top

    proba = self._model.predict_proba(self._feature_generator.transform(X))
    if self.problem_type == "binary":
      proba = LabelCleanerMulticlassToBinary.convert_binary_proba_to_multiclass_proba(
          proba
      )
    proba = pd.DataFrame(proba, index=X.index)
    return self._label_cleaner.inverse_transform_proba(proba, as_pandas=True)

  def get_metadata(self) -> dict[str, Any]:
    """Return adaptation outcome (rule, accepted, variant, epoch, mix, time)."""
    return {"cal_aqua": self._adaptation}

  def cleanup(self):
    # pylint: disable=g-import-not-at-top
    import gc
    import torch
    # pylint: enable=g-import-not-at-top

    self._model = None
    gc.collect()
    if torch.cuda.is_available():
      torch.cuda.empty_cache()
