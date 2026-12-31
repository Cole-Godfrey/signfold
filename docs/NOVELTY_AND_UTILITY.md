# model comparisons and blinded studies

## comparison with logofunc

the [comparison audit](../results/v5_novelty_utility/novelty_and_added_value_audit.json) restricts each comparison to variants scored by both methods. the clinical subset excludes records from the itan dataset because logofunc trained on related data. each interval describes the difference in pooled auroc after resampling whole genes.

| matched subset | variants | genes | signfold score | signfold | logofunc | 95% interval for difference |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| clinical | 781 | 153 | full | 0.7292 | 0.6131 | +0.0157 to +0.2103 |
| uniprot | 1,269 | 774 | within-gene | 0.7596 | 0.7630 | −0.0541 to +0.0452 |

the clinical difference was less certain with equal gene weights (p = 0.0533). on uniprot, fewer than half of the 2,714 variants had logofunc scores. the results above apply to the overlap.

## does signfold add information?

a separate analysis combined predictors using logistic regression. each of five folds held out entire genes. these figures measure combinations fitted on the benchmark cohorts, so they differ from the individual models’ scores above.

| cohort and baseline | auroc weighting | baseline | with signfold | p |
| --- | --- | ---: | ---: | ---: |
| 401 clinical genes, six predictors | pooled | 0.6050 | 0.6386 | 0.2613 |
| 401 clinical genes, six predictors | equal-gene | 0.6128 | 0.6934 | 0.0147 |
| 774 uniprot genes, logofunc | pooled | 0.7609 | 0.7970 | 0.0147 |
| 774 uniprot genes, six predictors | pooled | 0.7990 | 0.8040 | 0.4027 |

both groups of six include jennie, esm-2, proteinmpnn, thermompnn and alphafold confidence. the sixth predictor is saprot for clinical records and logofunc for uniprot.

[comparison plots](../results/figures/fig5_novelty_and_orthogonal_value.png) · [analysis code](../scripts/audit_novelty_and_added_value.py)

## what did the blinded evaluations measure?

all three completed studies used ai evaluators. each compared a control packet with one that also included signfold. the evaluators could defer, so the error counts below include the number of decisions they made.

| study | distinct cases | evaluations per arm | control errors / calls | with signfold, errors / calls |
| --- | ---: | ---: | ---: | ---: |
| [first pilot](../results/v5_novelty_utility/blinded_pilot_unblinded_results.json) | 40 | 80 | 9 / 37 | 13 / 42 |
| [second pilot](../results/v5_novelty_utility/blinded_pilot2_unblinded_results.json) | 40 | 80 | 4 / 40 | 0 / 26 |
| [three-model study](../results/v5_novelty_utility/mm80_unblinded_results.json) | 80 | 240 | 13 / 114 | 5 / 53 |

the first pilot used v3.1 and an even split of gain and loss cases. the later studies used v3.2 and 20% gain cases. both the cases and the information shown to evaluators changed between pilots.

in the three-model study, errors fell from 13 to 5 while deferrals rose from 126 to 187. when forced to choose, evaluators were correct on 81.25% of control decisions and 80.42% of decisions with signfold.

the [decision analysis](../results/v5_novelty_utility/decision_utility_evaluation.json) assigns hypothetical costs to errors. the [study scoring code](../src/signfold/blinded_study.py) uses rules to label assay choices. neither measure establishes patient benefit, actual lab savings or how researchers would respond.

[study plots](../results/figures/fig6_decision_utility_and_blinded_study.png) · [human study interface](https://cole-godfrey.github.io/signfold/blinded_study/) · [benchmarks and limitations](BENCHMARKS.md)
