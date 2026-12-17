# CAL-AQUA

*This is not an officially supported Google product.*

Reference implementation of **CAL-AQUA**, which adapts a frozen tabular
foundation model ([Causilo 1.5](https://github.com/nums-ai/causilo)) to each
dataset using small zero-initialized, gated adapter modules trained and accepted
by cross-fitting on the training split only. When an adaptation is not
confirmed, the prediction falls back identically to Causilo 1.5.

> **Important:** This directory contains only the pure-Python CAL-AQUA reference
> code written by the authors (no TabArena forked files, no benchmark datasets,
> and no model checkpoints). CAL-AQUA depends on
> [Causilo](https://github.com/nums-ai/causilo),
> [TabArena](https://github.com/autogluon/tabarena), and AutoGluon by
> installation only; install them separately from upstream.

## Overview

Three zero-initialized, tanh-gated residual modules are grafted onto the frozen
Causilo 1.5 backbone so that closed gates leave the pretrained network
unchanged:

1.  **Sorted-quantile local-band attention (SQLA)** after every column layer:
    each cell attends to the `2W` training cells nearest to it in column rank
    order, using a learned per-cell Student-t bandwidth on rank distance
    (`cal_aqua/modules.py`).
2.  **Correlation-guided readout conditioning (C-FRC)**: row latents are shifted
    by a summary of the training rows' column-correlation structure before the
    first row layer (`cal_aqua/modules.py`).
3.  **Prototype-transport head** on the prediction block: class prototypes for
    classification, and a transport mixture over training targets for
    regression, added as a residual to the native head output
    (`cal_aqua/modules.py`).

Cross-fitting acceptance protocol (on a pool of at most 4096 training rows,
`cal_aqua/network.py`):

1.  **Repeat A**: 4-fold cross-fitting over two variants (`sqla+cfrc`,
    `sqla+cfrc+head`), epochs `{4, 8, 12, 16}`, and blend weights
    `{0.25, 0.5, 0.75, 1.0}`, selecting by mean relative out-of-fold gain plus
    one standard error.
2.  **Repeat B**: the selected configuration is re-fit on an independent 4-fold
    partition and must improve again, with the pooled 8-fold gain clearing a
    minimum effect size.
3.  **Deployment**: if accepted, test predictions blend Causilo 1.5 with the
    adapted network while ensemble members cycle over the 8 fold adapters;
    otherwise Causilo 1.5 predicts alone.

All hyperparameters are fixed a priori for every dataset. Every query row
attends to training rows only, so predictions are strictly inductive
(`tests/test_inductive.py`).

## What's Here

| Path | Description |
| --- | --- |
| `cal_aqua/__init__.py` | Package version and lazy export of `CalAquaSystemModel` |
| `cal_aqua/modules.py` | Adapter modules (SQLA, C-FRC, prototype-transport head) and metric / blending helpers |
| `cal_aqua/network.py` | Causilo 1.5 forward pass with grafted adapters and cross-fitting acceptance protocol |
| `cal_aqua/model.py` | AutoGluon model wrapping TabArena's `Causilo15Model` with CAL-AQUA adaptation |
| `cal_aqua/system.py` | TabArena `ExternalSystemModel` running AutoGluon preprocessing and `CalAquaCausilo15Model` |
| `scripts/run_tabarena_lite.py` | Multi-GPU TabArena-Lite runner and leaderboard evaluator |
| `tests/test_inductive.py` | Unit tests verifying adapter gradients and inductive query independence |
| `tests/test_model.py` | Unit tests verifying model serialization without pretrained weights and `_set_device` rebinding |
| `smoke_test.py` | Dependency-free syntax and package-entrypoint smoke test |

## Installation & Setup

Install directly from this repository (recommended):

```bash
pip install "cal-aqua[tabarena,test] @ git+https://github.com/google-research/cloud-ai-research.git#subdirectory=cloud_ai_research/cal_aqua"
```

Or clone the repository and install the core dependencies via
`requirements.txt`:

```bash
git clone https://github.com/google-research/cloud-ai-research.git
pip install -r cloud-ai-research/cloud_ai_research/cal_aqua/requirements.txt
pip install -e "cloud-ai-research/cloud_ai_research/cal_aqua[tabarena,test]"
```

The `tabarena` extra installs TabArena at the commit used to produce the results
below (the Causilo-1.5 entrant is newer than the PyPI release). A GPU is
strongly recommended.

## Usage

Use CAL-AQUA as a TabArena system:

```python
from cal_aqua.system import CalAquaSystemModel
from tabarena.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.utils.config_utils import SystemConfigGenerator

generator = SystemConfigGenerator(
    model_cls=CalAquaSystemModel,
    name="CAL-AQUA-Causilo-1.5",
    manual_configs=[{}],
)
experiments = TabArenaV0pt1ExperimentBundle(
    models=[(generator, 0)], system_experiments=True
).build_experiments(time_limit=4 * 3600)
```

Run the full TabArena-Lite benchmark (one dataset per GPU) and print the
leaderboard:

```bash
python scripts/run_tabarena_lite.py run --gpus 0,1,2,3,4,5,6,7 --out runs/lite
python scripts/run_tabarena_lite.py eval --out runs/lite
```

Run tests:

```bash
pytest smoke_test.py
pytest tests
```

## Results

TabArena-Lite (51 datasets, split 0), against all published TabArena methods
(top 5):

| Model | Elo | Elo 95% CI | Rank | Improvability (%) |
| :-- | --: | :-- | --: | --: |
| CAL-AQUA-Causilo-1.5 | 2166 | +246/-149 | 6.47 | 3.03 |
| Causilo 1.5 | 2145 | +214/-131 | 7.04 | 3.79 |
| TabPFN-3.5-Thinking (xhigh) | 2074 | +179/-117 | 9.26 | 4.37 |
| Kumo-Tabular | 2072 | +164/-108 | 9.30 | 4.45 |
| LimiX-2-1016 | 2063 | +165/-109 | 9.65 | 3.77 |

Against Causilo 1.5 per dataset: 18 wins, 29 ties, 4 losses. The adaptation was
accepted on 18 datasets (15 improved, 3 got worse) and rejected on the other 33,
where the prediction is Causilo 1.5's. Hardware: 8x NVIDIA V100 16 GB, one
dataset per GPU, 4 h time limit per split; on the three datasets with more than
1000 features the adapted network did not fit in 16 GB and Causilo 1.5 predicted
alone.

## License

The code in this directory is licensed under the Apache License, Version 2.0.
Causilo's code is Apache-2.0, while the Causilo 1.5 model weights that CAL-AQUA
adapts are governed by the non-commercial
[Nums AI Model License](https://huggingface.co/nums-ai/causilo-1.5/blob/4ca2275bae85014a19422e8c18fcf8f24c5c14e1/LICENSE);
using CAL-AQUA with those weights is subject to that license.

## Citation

```
@misc{calaqua2026,
  title={CAL-AQUA: Cross-Fitted Quantile-Band Adapters for Frozen Tabular Foundation Models},
  author={Jaehyun Nam},
  year={2026}
}
```

This is not an officially supported Google product.
