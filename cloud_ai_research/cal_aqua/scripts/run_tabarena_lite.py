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

"""Run CAL-AQUA on TabArena-Lite (split 0 of 51 datasets) and print leaderboard.

Each dataset runs in its own process on one GPU (``CUDA_VISIBLE_DEVICES``).
TabArena caches the result of every split under ``--out``, so re-running
resumes.

    python scripts/run_tabarena_lite.py run --gpus 0,1,2,3,4,5,6,7 --out
    runs/lite
    python scripts/run_tabarena_lite.py run --gpus 0 --datasets credit-g --out
    runs/lite
    python scripts/run_tabarena_lite.py eval --out runs/lite
"""

from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
import time

Path = pathlib.Path
NAME = "CAL-AQUA-Causilo-1.5"
TIME_LIMIT = 4 * 3600  # seconds per split


def experiments():
  """Build TabArena-v0.1 system experiments for CAL-AQUA."""
  # pylint: disable=g-import-not-at-top
  from cal_aqua.system import CalAquaSystemModel
  from tabarena.benchmark.experiment import TabArenaV0pt1ExperimentBundle
  from tabarena.utils.config_utils import SystemConfigGenerator
  # pylint: enable=g-import-not-at-top

  generator = SystemConfigGenerator(
      model_cls=CalAquaSystemModel, name=NAME, manual_configs=[{}]
  )
  return TabArenaV0pt1ExperimentBundle(
      models=[(generator, 0)], system_experiments=True
  ).build_experiments(time_limit=TIME_LIMIT)


def all_datasets() -> list[str]:
  """Return all TabArena dataset names sorted by descending instance count."""
  # pylint: disable=g-import-not-at-top
  from tabarena.contexts import TabArenaContext
  # pylint: enable=g-import-not-at-top

  metadata = TabArenaContext().task_metadata.sort_values(
      "num_instances", ascending=False
  )
  return [str(name) for name in metadata["name"]]


def worker(dataset: str, out: Path) -> None:
  """Run a single TabArena-Lite dataset job and save raw artifacts."""
  # pylint: disable=g-import-not-at-top
  from tabarena.contexts import TabArenaContext
  # pylint: enable=g-import-not-at-top

  context = TabArenaContext()
  jobs = context.build_jobs(
      experiments=experiments(), subset="lite", dataset_names=[dataset]
  )
  context.run_jobs(jobs=jobs, expname=str(out / "experiments"), register=False)


def run(gpus: list[str], datasets: list[str], out: Path) -> None:
  """Dispatch dataset worker processes across the specified GPUs."""
  logs = out / "logs"
  logs.mkdir(parents=True, exist_ok=True)
  pending, running = list(datasets), {}
  while pending or running:
    for gpu in gpus:
      if gpu not in running and pending:
        dataset = pending.pop(0)
        log = open(logs / f"{dataset}.log", "a")  # noqa: SIM115
        cmd = [
            sys.executable,
            __file__,
            "worker",
            "--dataset",
            dataset,
            "--out",
            str(out),
        ]
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
        running[gpu] = (
            dataset,
            subprocess.Popen(
                cmd, env=env, stdout=log, stderr=subprocess.STDOUT
            ),
        )
        print(f"[run] {dataset} on GPU {gpu}", flush=True)
    for gpu, (dataset, proc) in list(running.items()):
      if proc.poll() is not None:
        print(f"[run] {dataset} finished (exit {proc.returncode})", flush=True)
        del running[gpu]
    time.sleep(10)


def evaluate(out: Path) -> None:
  """Aggregate saved TabArena-Lite runs and print the top-15 leaderboard."""
  # pylint: disable=g-import-not-at-top
  from tabarena.contexts import TabArenaContext
  from tabarena.end_to_end import EndToEnd
  from tabarena.models import MethodMetadata
  # pylint: enable=g-import-not-at-top

  base = TabArenaContext()
  processed = EndToEnd.from_path_raw(
      path_raw=out / "experiments",
      method_metadata=MethodMetadata.system(
          method=NAME,
          compute="gpu",
          suite="local-lite",
          artifact_dir=out / "eval" / "artifacts",
      ),
      task_metadata=base.task_metadata_collection,
      backend="native",
  )
  methods = processed.to_method_metadata_lst(new_result_prefix="[new] ")
  context = TabArenaContext.from_new_methods(methods)
  leaderboard = context.compare(
      output_dir=out / "eval",
      only_valid_tasks=[f"[new] {NAME}_c1_default"],
      plot=False,
  )
  website = context.leaderboard_to_website_format(leaderboard=leaderboard)
  print(website.head(15).to_markdown(index=False))


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("command", choices=["run", "worker", "eval"])
  parser.add_argument("--out", type=Path, default=Path("runs/lite"))
  parser.add_argument("--gpus", default="0")
  parser.add_argument(
      "--datasets", default=None, help="comma-separated; default: all 51"
  )
  parser.add_argument("--dataset", default=None)
  args = parser.parse_args()
  if args.command == "worker":
    worker(args.dataset, args.out)
  elif args.command == "run":
    run(
        args.gpus.split(","),
        args.datasets.split(",") if args.datasets else all_datasets(),
        args.out,
    )
  else:
    evaluate(args.out)
