# signfold

signfold predicts whether a human missense variant increases or reduces protein function. it reports a score based on the variant’s position in the protein and a separate score that also uses information about the gene.

## what changed across datasets

the full model ranked variants better than the within-gene model on clinical records. on experimental data, the order reversed. both benchmarks excluded genes used for training.

| benchmark | genes | variants | full model | within-gene model |
| --- | ---: | ---: | ---: | ---: |
| [clinical records](results/v4_audit/v4_shipped_401_audit.json) | 401 | 1,475 | **0.708** | 0.682 |
| [uniprot experiments](results/v4_audit/v4_fresh_independent_audit.json) | 1,193 | 2,714 | 0.656 | **0.764** |

scores are pooled auroc, where 0.5 is chance and 1.0 is perfect separation. these retrospective benchmarks do not establish clinical utility.

## what does signfold add?

on [1,269 uniprot variants across 774 genes](docs/NOVELTY_AND_UTILITY.md#does-signfold-add-information), adding signfold to logofunc raised cross-validated auroc from 0.761 to 0.797. with all six predictors combined, the gain was smaller (0.799 to 0.804) and the 95% confidence interval included zero.

![adding signfold raised auroc for each predictor individually. only the combined model’s 95% confidence interval crossed zero.](results/figures/fig7_signfold_added_value.svg)

[benchmarks and limitations](docs/BENCHMARKS.md) · [model comparisons and blinded studies](docs/NOVELTY_AND_UTILITY.md) · [data sources](docs/DATASETS.md)

## verify the results

from a clone of this repository, run the following with [uv](https://docs.astral.sh/uv/).

```sh
uv run --locked --python 3.12 signfold verify --strict
```

this checks the bundled files, reruns the checkpoint on 30 examples, recomputes benchmark metrics and checks the blinded study files. no gpu is required.

[code and reproduction guide](scripts/README.md) · [example reports](https://cole-godfrey.github.io/signfold/) · [citation](CITATION.cff) · [license](LICENSE)
