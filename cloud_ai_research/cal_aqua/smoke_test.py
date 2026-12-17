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

"""Smoke test for the CAL-AQUA modules.

Most CAL-AQUA modules import `causilo`, `torch`, `tabarena`, and `autogluon`,
which are installed separately by users, so this test verifies that every
Python module parses cleanly and that the dependency-free package entrypoint
(`cal_aqua/__init__.py`) imports cleanly.
"""

import ast
import importlib.util
import os
import pathlib
import unittest

# Use abspath rather than resolve() so symlinked test layouts keep relative
# paths intact.
_HERE = pathlib.Path(os.path.abspath(__file__)).parent


def _collect_modules() -> list[pathlib.Path]:
  modules: list[pathlib.Path] = []
  for subdir in ("cal_aqua", "scripts", "tests"):
    modules.extend((_HERE / subdir).glob("*.py"))
  return sorted(modules)


_MODULES = _collect_modules()


class SmokeTest(unittest.TestCase):

  def test_all_modules_parse(self):
    self.assertGreaterEqual(len(_MODULES), 7)
    for path in _MODULES:
      with self.subTest(module=str(path.relative_to(_HERE))):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

  def test_package_init_imports(self):
    spec = importlib.util.spec_from_file_location(
        "cal_aqua_init_smoke", _HERE / "cal_aqua" / "__init__.py"
    )
    self.assertIsNotNone(spec)
    self.assertIsNotNone(spec.loader)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    self.assertIsInstance(module.__version__, str)
    self.assertTrue(module.__version__)
    self.assertIn("CalAquaSystemModel", module.__all__)
    with self.assertRaises(AttributeError):
      _ = module.nonexistent_attribute


if __name__ == "__main__":
  unittest.main()
