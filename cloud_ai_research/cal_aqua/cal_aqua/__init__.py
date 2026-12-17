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

"""CAL-AQUA: cross-fitted quantile-band adapters on Causilo 1.5."""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["CalAquaSystemModel"]  # pylint: disable=undefined-all-variable


def __getattr__(name: str):  # pylint: disable=invalid-name
  # The TabArena system pulls in TabArena and AutoGluon; import lazily.
  if name == "CalAquaSystemModel":
    # pylint: disable=g-import-not-at-top
    from cal_aqua.system import CalAquaSystemModel

    return CalAquaSystemModel
  raise AttributeError(f"module 'cal_aqua' has no attribute {name!r}")
