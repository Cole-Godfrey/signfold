# reproducing signfold

## local checks

run these commands from the repository root. [uv](https://docs.astral.sh/uv/) installs the versions in [uv.lock](../uv.lock). after setup, the checks use the files in the repository.

```sh
uv sync --locked --python 3.12 --extra dev
.venv/bin/signfold verify --strict
.venv/bin/python -m pytest -q
```

verification checks file hashes and compares three checkpoint outputs against saved values for 30 examples. it also recomputes metrics from the clinical and experimental prediction tables and checks the study packets against their answer keys. it does not retrain the model or recompute every prediction.

to run the checks and regenerate the [decision analysis](../results/v5_novelty_utility/decision_utility_evaluation.json) and [six figures](../results/figures/), use the same command as continuous integration.

```sh
.venv/bin/python scripts/reproduce_all.py
```

## where to look

| task | entry point |
| --- | --- |
| inspect the checkpoint and thresholds | `signfold info` and the [model manifest](../artifacts/models/manifest.json) |
| inspect prediction options and html output | `signfold predict --help`, [predictor](../src/signfold/predictor.py) and [report](../src/signfold/report.py) |
| trace a prediction | [input records](../src/signfold/_inference/sources.py), [feature extraction](../src/signfold/_inference/features.py) and [checkpoint loading](../src/signfold/_inference/checkpoints.py) |
| check how the model decides when to defer | [calibration](../src/signfold/conformal.py) |
| review the statistics | [metrics](../src/signfold/metrics.py) and [verification](../src/signfold/verify.py) |
| evaluate a study submission | `signfold study evaluate --help` and [study code](../src/signfold/blinded_study.py) |
| rebuild individual outputs | [decision analysis](evaluate_decision_utility.py) and [figures](generate_figures.py) |

live prediction can download protein records, structures and external models. the local checks above use saved features and work without those downloads.

## research archive

the numbered [colab scripts](colab/) record the original training and evaluation runs. their paths and intermediate files assume the original research environment. [legacy inference](../src/signfold/_inference/legacy.py) supports the v1 and v2 checkpoints.

- [v3](../results/v3_audit/) covers training and feature comparisons.
- [v4](../results/v4_audit/) evaluates the released checkpoint on held-out data.
- [v5](../results/v5_novelty_utility/) contains model comparisons, decision analyses and blinded studies.

these are audit versions. signfold v3.2 uses the v3.1 checkpoint with updated decision rules.

the optional `--full-audits` flag also runs the [comparison audit](audit_novelty_and_added_value.py). it needs the original v3 and v4 intermediate prediction tables and [external scores](fetch_competitor_baselines.py) in `data/external_baselines/`. a fresh clone includes the resulting audit and the [shareable tables](../docs/DATASETS.md).

[project overview](../README.md) · [results](../docs/BENCHMARKS.md)
