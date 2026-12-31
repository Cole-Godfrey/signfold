# how well does signfold distinguish gain from loss of function?

the [clinical benchmark](../results/v4_audit/v4_shipped_401_audit.json) contains 218 gain-of-function variants among 1,475 variants in 401 genes. the [experimental benchmark](../results/v4_audit/v4_fresh_independent_audit.json) contains 279 among 2,714 variants in 1,193 genes. neither set includes genes from the training data.

## comparing the same scores across cohorts

the within-gene score ranks variants using features of the affected site. the site classifier uses a different training objective. the full score combines site evidence with a gene prior learned from clinical data. the three scores come from the same [checkpoint](../artifacts/models/manifest.json).

pooled auroc gives each variant equal weight. equal-gene auroc gives each gene equal total weight, so genes with many recorded variants have less influence. both metrics compare variants across genes.

| score | clinical, pooled | clinical, equal-gene | experimental, pooled | experimental, equal-gene |
| --- | ---: | ---: | ---: | ---: |
| signfold full | 0.7082 | 0.7087 | 0.6559 | 0.6475 |
| signfold without gnomad | 0.7021 | 0.6801 | 0.6642 | 0.6557 |
| signfold site | 0.7127 | 0.6595 | 0.7285 | 0.7309 |
| signfold within-gene | 0.6817 | 0.6374 | 0.7644 | 0.7668 |
| jennie | 0.6582 | 0.5763 | 0.6033 | 0.5765 |
| esm-2 | 0.5767 | 0.6290 | 0.6889 | 0.6972 |
| proteinmpnn | 0.5460 | 0.5835 | 0.6806 | 0.6760 |
| alphafold confidence, reversed | 0.5829 | 0.5997 | 0.6665 | 0.6533 |

on clinical data, the site classifier led by pooled auroc and the full score led when each gene counted equally. the full score’s difference from jennie was clearer with equal gene weights (p = 0.0033) than with pooled variants (p = 0.2460). the tests resampled whole genes.

on experimental data, the within-gene score exceeded the full score by 0.1085 pooled auroc (p = 0.0003). the gap persisted in the subset of 1,153 variants that excluded alanine scans and phosphomimetics (0.7608 vs 0.6269). the cohorts differ in how variants were selected and labeled, so this comparison cannot isolate a single cause.

[clinical comparisons](../results/figures/fig1_shipped_vs_cv5_401_genes.png) · [experimental comparisons](../results/figures/fig3_fresh_independent_validation.png)

## comparing variants in the same gene

only genes with examples of both outcomes contribute to this test. each cell is the mean of the individual genes’ aurocs. the column labeled “within-gene” refers to the model output.

| cohort | genes | full | site | within-gene | esm-2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| clinical | 69 | 0.6098 | 0.6172 | 0.6028 | 0.6092 |
| experimental | 86 | unreported | 0.6691 | 0.7408 | 0.7138 |

the clinical site score fell from 0.6341 for the five-model ensemble to 0.6172 for the released checkpoint (paired wilcoxon p = 0.0205). the [training audit](../results/v3_audit/v3_full_audit.json) and [feature comparison](../results/figures/fig4_ablation_and_within_gene_fresh.png) cover earlier model versions.

## when the model declines to answer

in v3.0, a prediction set containing only one class triggered a confident call. on the clinical benchmark, only 31.8% of the resulting gain-of-function calls were correct. coverage measures how often a set includes the true class. precision measures how often a call is correct.

v3.1 estimates precision by resampling whole genes. v3.2 also defers some calls when the site and gene evidence disagree. at a 90% precision target, both versions made only loss-of-function calls.

| cohort | v3.1 correct / called | v3.2 correct / called | v3.2 deferred |
| --- | ---: | ---: | ---: |
| 1,475 clinical variants | 558 / 610 | 309 / 330 | 1,145 |
| 2,714 experimental variants | 1,262 / 1,342 | 772 / 790 | 1,924 |

on 39 additional oncology variants from civic, v3.1 deferred all 39. precision is undefined when there are no calls.

[calibration plots](../results/figures/fig2_calibration_and_confident_error_postmortem.png) · [decision counts](../results/v5_novelty_utility/decision_utility_evaluation.json) · [eight case reports](../results/v4_audit/v4_live_clinical_verification.json)

## limits

- the benchmarks measure direction for variants with a known functional effect. determining whether a variant causes disease is a separate task.
- the experimental run used esm-2 in place of saprot after a file matching error. the two columns give identical scores there. the clinical run used saprot.
- performance varies by dataset. a simple alphafold confidence score outperformed signfold on the civic subset and the paired card11 screens. the [14 proteingym assays](../data/shareable/proteingym_fresh_dms_manifest_mit.parquet) cover 13 genes, only six of which were absent from training.

[model comparisons and studies](NOVELTY_AND_UTILITY.md) · [dataset catalog](DATASETS.md) · [reproduce the checks](../scripts/README.md)
