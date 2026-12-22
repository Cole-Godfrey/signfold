# signfold v3.1

signfold is a disentangled 3d biophysical missense variant predictor and gene-level benchmarking suite for separating gain-of-function (GOF) from loss-of-function (LOF) and neutral amino acid substitutions. it ships as a self-contained 7.2 mb zero-pickle python package (`artifacts/models/`), combining six wild-type 3d structural, thermodynamic, interface, and evolutionary modalities with an independent unseen-gene prior and asymmetric gene-clustered selective precision control.

every external benchmark number below comes from running the exact shipped `SignFoldPredictor` checkpoint (`artifacts/models/`, version `3.1`) directly on disk, alongside transparent reporting of single-seed variance against 5-fold cross-validation, probability calibration gaps, domain-shift failures, and non-significant comparisons.

## summary of verified findings and failures

1. **exact shipped model vs 5-fold cv ensemble on the same 401 unseen clinical genes (`results/v4_audit/v4_shipped_401_audit.json`):** on the `401` clinical genes absent from GLOF training (`1,475` variants, `218` GOF), the exact shipped `SignFold_Full` model scores `0.7082` pooled area under the receiver operating characteristic curve (AUROC) and `0.7087` equal-gene-weighted AUROC, versus `0.7133` and `0.6964` for the 5-fold cv average (`r = 0.9953`, `p = 0.79` pooled, `p = 0.12` equal-gene). on equal-gene AUROC across those 401 unseen genes, the shipped model significantly beats `Actual JENNIE` (`0.5763`, `p = 0.0033`), `ProteinMPNN` (`0.5835`, `p = 0.0020`), `SaProt 650M` (`0.5685`, `p = 0.0020`), and `AlphaMissense` (`0.4732`, `p = 0.0003`), while its lead over `ESM-2 650M` (`0.6290`, `p = 0.0560`) and its pooled variant-weighted AUROC lead over `Actual JENNIE` (`0.7082` vs `0.6582`, `p = 0.2460`) are not statistically significant. shipping a single seed also introduced a real within-gene drop relative to the 5-fold cv average across `69` non-GLOF bidirectional genes (`0.6172` vs `0.6341`, paired wilcoxon `p = 0.0205`), where the shipped site head still beats `Actual JENNIE` (`0.5359`, demeaned `p = 0.0007`) and `ProteinMPNN` (`0.5484`, demeaned `p = 0.0260`) but ties `ESM-2 650M` (`0.6092`, `p = 0.9220`).
2. **why 2 of 4 confident clinical calls failed in v3.0, and the v3.1 fix (`results/v4_audit/v4_live_clinical_verification.json`):** v3.0 labeled Mondrian conformal coverage singletons (`p_gof > q_lof = 0.2073` at error target `alpha = 0.10`) as `CONFIDENT_GOF`. under GLOF's 88.2% LOF to 11.8% GOF class imbalance, keeping 90% of true LOF variants inside the coverage set places `q_lof = 0.2073`, which flags variants whose own probability is 72% LOF (`KCNJ11 R301C` at `p_gof = 0.2748` and `CASR R185Q` at `p_gof = 0.2814`) as `CONFIDENT_GOF`. empirically, v3.0 Mondrian `CONFIDENT_GOF` calls had only `41.0%` positive predictive value (PPV, meaning precision among called variants) on GLOF out-of-fold (OOF) unseen genes (`1,891` genes), `31.8%` PPV on the 401 unseen clinical genes, and `21.6%` PPV on 1,193 fresh UniProtKB unseen genes. v3.1 replaces singleton precision labeling with `SelectiveRiskCalibrator` (`src/signfold/conformal.py`), enforcing both a variant-level posterior floor (`p_gof <= min(0.50, alpha)` for LOF, `p_gof >= 0.50` for GOF) and a whole-gene bootstrap 95% lower confidence bound (LCB) on empirical class precision `>= 1 - alpha`. at `alpha = 0.10` (target `>= 90%` precision), v3.1 achieves `96.9%` LOF PPV on GLOF OOF (`13,246` calls), `91.5%` on the 401 unseen clinical genes (`610` calls), and `94.0%` on 1,193 fresh UniProtKB genes (`1,342` calls), while honestly abstaining from `CONFIDENT_GOF` calls (`0` false-confident GOF errors) because the highest empirical unseen-gene GOF PPV on GLOF OOF is `78.8%` across 16 genes (`95%` gene LCB `54.9%`).
3. **fresh 3-domain independent validation of the exact final shipped model (`results/v4_audit/v4_fresh_independent_audit.json`):** evaluated with zero refitting on `1,193` brand-new unseen human genes from UniProtKB experimental site-directed mutagenesis (`ft_mutagen`, `2,714` variants, `279` GOF, zero overlap with all `2,923` genes in GLOF, HGMD, and PreMode, and zero feature leakage), `SignFold_WithinGene` (pure 3d biophysics without the clinical gene prior) scores `0.7644` AUROC (`0.7668` equal-gene), significantly beating every baseline at whole-gene `p = 0.0003`: `ESM-2 650M` (`0.6889`), `ProteinMPNN` (`0.6806`), `AlphaFold2 -pLDDT` (`0.6665`), `Actual JENNIE` (`0.6033`), and `ThermoMPNN -ddG` (`0.5831`). the exact same lead holds after stripping all alanine scans and phosphomimetics (`673` unseen genes, `1,153` variants: `0.7608` vs `0.7003` ESM-2 `p = 0.0147`, `0.6780` ProteinMPNN `p = 0.0003`, `0.6130` JENNIE `p = 0.0003`). crucially, however, **adding the clinical gene prior (`SignFold_Full`) actively hurts on non-clinical experimental mutagenesis** (`0.6559` all, `0.6269` non-artifact, `-0.1085` AUROC worse than `SignFold_WithinGene`, `p = 0.0003`), proving why clinical gene-prior scores must stay disentangled from site biophysics. across `14` untouched ProteinGym v1.3 human deep mutational scanning (DMS) assays (`50,540` fresh variants, including `6` completely unseen genes and explicit paired wet-lab `CARD11` GOF vs LOF screens), shipped `SignFold_Path` leads pathogenicity (`0.7296` mean AUROC vs `0.7109` ESM-2, `0.6882` ProteinMPNN, and `0.5389` JENNIE on matched subsets), and `SignFold_WithinGene` reaches `0.8425` on explicit paired `CARD11` GOF vs LOF (`0.8558` vs `0.5682` JENNIE on matched variants), while trailing `AlphaFold2 -pLDDT` (`0.9122` on `CARD11`, `0.9603` on `CIViC`) and failing on `CASP7` (`0.386`) and `MET` (`0.505`).

## 1. exact shipped model vs 5-fold cv on the 401 unseen genes

the v3.0 audit (`v3_full_audit.json`) evaluated the 5-fold cross-validation ensemble average (`CV5`), whereas `artifacts/models/portable_v3/` shipped a single model retrained on 100% of GLOF (`seed = 42`). [v4_shipped_401_audit.json](file:///Users/coleg/OpenResearch/results/v4_audit/v4_shipped_401_audit.json) benchmarks the exact shipped `SignFoldPredictor` directly on every external cohort using identical full-length tiled ESM-2 650M embeddings (`win = 512, stride = 384`).

### pooled 401 unseen clinical genes (`n = 1,475`, `218` GOF, `1,257` LOF)

p-values are two-sided whole-gene clustered bootstrap tests comparing `Shipped SignFold Full` against each model (`pos <= 1020` has `n = 1,424`, `201` GOF, removing `JENNIE`'s 1022-residue sequence truncation):

| model | equal-gene AUROC (p vs shipped) | equal-gene AUPRC (p vs shipped) | pooled AUROC / AUPRC | `pos <= 1020` equal-gene AUROC |
| --- | ---: | ---: | ---: | ---: |
| AlphaMissense | 0.4732 (`p = 0.0003`) | 0.1181 (`p = 0.0007`) | 0.5723 / 0.1603 | 0.4738 |
| SaProt 650M LLR (0-shot) | 0.5685 (`p = 0.0020`) | 0.2023 (`p = 0.0973`) | 0.5141 / 0.1698 | 0.5678 |
| Actual JENNIE (`glof_clf.pkl`) | 0.5763 (`p = 0.0033`) | 0.1954 (`p = 0.0213`) | 0.6582 / 0.2400 | 0.5762 |
| ProteinMPNN `ctx LLR` (0-shot) | 0.5835 (`p = 0.0020`) | 0.1538 (`p = 0.0080`) | 0.5460 / 0.1601 | 0.5857 |
| ESM-2 650M LLR (0-shot) | 0.6290 (`p = 0.0560`) | 0.2007 (`p = 0.1107`) | 0.5767 / 0.1861 | 0.6270 |
| Shipped SignFold Site (no gene prior) | 0.6595 | 0.2495 | **0.7127** / **0.4429** | 0.6595 |
| Shipped SignFold No-gnomAD | 0.6801 | 0.2598 | 0.7021 / 0.3829 | 0.6801 |
| CV5 Ensemble (v3.0 reported) | 0.6964 (`p = 0.1207`) | 0.2933 (`p = 0.8320`) | 0.7133 / 0.4573 | 0.6970 |
| **Shipped SignFold Full (v3.1)** | **0.7087** | **0.2906** | 0.7082 / 0.4267 | **0.7096** |

across sub-cohorts, the shipped model matches or slightly exceeds CV5 on unseen HGMD direction (`144` genes, `n = 485`: `0.7331` vs `0.7261` equal-gene AUROC), unseen somatic oncology `CKB+Cancer` (`152` genes, `n = 625`: `0.7396` vs `0.7341` pooled AUROC, beating `Official LoGoFunc` `0.5945` on equal-gene AUROC `p = 0.0460` and pooled AUPRC `p = 0.0040`, while tying `Actual JENNIE` `0.7385`, `p = 0.9247`), and unseen HGMD pathogenicity (`141` genes, `n = 2,533`: `0.7846` vs `0.7842` CV5, beating `AlphaMissense` `0.7484` at `p = 0.0053`, `SaProt` `0.7411` at `p = 0.0033`, `ESM-2` `0.7209` at `p = 0.0007`, and `Actual JENNIE` `0.5937` at `p = 0.0003`).

on `Heyne` electrophysiology channels (`11` genes, `n = 244`), shipped `SignFold Full` drops by `-0.0222` vs CV5 (`0.8487` vs `0.8709`, `p = 0.51`, and equal-gene `0.7123` vs `0.9071` for `Official LoGoFunc`, `p = 0.147`). on `69` non-GLOF bidirectional clinical genes (and `63` non-Itan genes), shipping a single seed drops mean per-gene within-gene AUROC significantly relative to CV5 (`0.6172` vs `0.6341`, wilcoxon `p = 0.0205`; `63` non-Itan: `0.6273` vs `0.6470`, `p = 0.0230`), while remaining significantly ahead of `Actual JENNIE` (`0.5359`, demeaned `p = 0.0007`) and `ProteinMPNN` (`0.5484`, demeaned `p = 0.0260`), and on `27` higher-powered genes (`>=3`/class) shipped `SignFold WithinGene` (`0.6412`) beats `Actual JENNIE` (`0.5015`, `p = 0.0013`) and `ProteinMPNN` (`0.5951`, `p = 0.0319`) while tying `ESM-2` (`0.6472`, `p = 0.8854`).

![exact shipped model vs 5-fold cv on 401 unseen genes, bidirectional genes, and pathogenicity](results/figures/fig1_shipped_vs_cv5_401_genes.png)

## 2. post-mortem of the two confident errors and calibration gap

in v3.0 live clinical verification (`results/v3_audit/v3_live_clinical_verification.json`), `4` variants received `CONFIDENT_GOF` and `2` of them were true LOF variants: `KCNJ11 R301C` (`p_gof_full = 0.2748`, `p_gof_site = 0.1216`) and `CASR R185Q` (`p_gof_full = 0.2814`, `p_gof_site = 0.0886`). quantitative audit of `v3_oof_glof.parquet` (`22,920` pathogenic variants across `1,891` genes) and the 401 unseen genes isolated three distinct mechanisms:

1. **conflating Mondrian coverage with call precision under 88:12 imbalance:** `MondrianConformalCalibrator` guarantees class-conditional recall `P(true class in set | Y = c) >= 1 - alpha`, not positive predictive value `P(Y = c | called CONFIDENT_c) >= 1 - alpha`. because 88.2% of pathogenic variants in GLOF are LOF, keeping 90% of true LOF variants inside the set puts `q_lof = 0.2073`. calling every variant with `p_gof_full > 0.2073` a `CONFIDENT_GOF` singleton labels variants whose own posterior is 72% LOF as confident GOF, yielding `41.0%` GOF PPV on GLOF OOF, `31.8%` on the 401 unseen clinical genes, and `21.6%` on 1,193 fresh UniProtKB genes.
2. **gene-prior pull on known bidirectional genes:** both `KCNJ11` (`p_gof_gene_prior = 0.749`) and `CASR` (`0.796`) have strong GOF gene priors. for `CASR R185Q`, site biophysics strongly favored LOF (`ddG = +1.95 kcal/mol`, buried `RSA = 0.00`, `p_gof_within_gene = 0.0676`, `p_gof_site = 0.0886`), yet the fusion prior pulled `p_gof_full` to `0.2814`, crossing `q_lof = 0.2073` even though `p_gof_full` still indicated 71.9% LOF probability.
3. **pathogenicity gate masking fold-preserving GOF mutations:** in GLOF OOF, `25.1%` of true GOF variants (`678 / 2,701`) and `18.5%` of LOF variants score `p_path < 0.35`, versus `91.1%` of neutral variants. on the 401 unseen clinical genes, `35.3%` of pathogenic GOF variants and `45.5%` of pathogenic LOF variants score `p_path < 0.35` (`25.2%` GOF and `31.0%` LOF remain `< 0.15`). the old hard `p_path < 0.35` gate therefore dismissed `GCK V455M` (`p_path = 0.285`, `p_gof_wg = 0.227` vs `0.052` for `F260S`) and `CASR A116T` (`p_path = 0.143`, `p_gof_wg = 0.264` vs `0.068` for `R185Q`) as `NEUTRAL`.

### calibration fix (`SelectiveRiskCalibrator`, v3.1)

`SelectiveRiskCalibrator` (`src/signfold/conformal.py`), fit strictly on GLOF unseen-gene OOF (`1,891` genes, zero peaking at external benchmarks), separates `selective_direction_call` from `mondrian_coverage_set` and `pathogenicity_call`. a `CONFIDENT_LOF` call at target precision `1 - alpha` requires both `p_gof <= min(0.50, alpha)` and a whole-gene bootstrap 95% lower confidence bound on empirical LOF precision `>= 1 - alpha` across `>= 10` genes. a `CONFIDENT_GOF` call requires `p_gof >= 0.50` and whole-gene 95% LCB of GOF precision `>= 1 - alpha` across `>= 10` genes. because the best empirical GOF PPV on unseen GLOF genes with `>= 10` genes is `78.8%` at `p >= 0.47` (`16` genes, `95%` gene LCB `54.9%`), v3.1 honestly sets `gof_calling_supported = False` at `alpha <= 0.20` and flags high-scoring variants (`p >= 0.47`) as `ELEVATED_GOF_CANDIDATE` under `direction_priority` instead of claiming 90% confidence.

| cohort | ECE (10-bin) | v3.0 Mondrian `CONFIDENT_GOF` PPV (`alpha=0.10`) | v3.1 Selective `CONFIDENT_LOF` PPV (`alpha=0.10`, target `>=90%`) | v3.1 `CONFIDENT_LOF` calls (recall) | v3.1 false `CONFIDENT_GOF` calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| GLOF OOF (`n = 22,920`, `1,891` genes) | 0.0296 | 41.0% | **96.9%** | 13,246 (63.5%) | 0 |
| Shipped on 401 unseen clinical (`n = 1,475`) | 0.0634 | 31.8% | **91.5%** | 610 (44.4%) | 0 |
| Shipped on 1,193 fresh UniProt (`n = 2,714`) | 0.0161 | 21.6% | **94.0%** | 1,342 (51.8%) | 0 |
| Shipped on 673 fresh non-Ala/Phos (`n = 1,153`) | 0.0220 | 23.8% | **91.5%** | 529 (48.4%) | 0 |
| Shipped on CIViC oncology (`n = 39`, `74%` GOF shift) | 0.3682 | 75.0% | n/a (`0` calls, safe abstention) | 0 (0.0%) | 0 |

on the 8 live clinical verification cases ([v4_live_clinical_verification.json](file:///Users/coleg/OpenResearch/results/v4_audit/v4_live_clinical_verification.json)), v3.1 cuts confident clinical errors from `2 / 4` (`50%`) to `0 / 1` (`GCK F260S [LOF] -> CONFIDENT_LOF`), defers both previous errors (`KCNJ11 R301C`, `CASR R185Q`), flags `BRAF V600E` (`p_gof_full = 0.510`) as `ELEVATED_GOF_CANDIDATE` without claiming 90% confidence, and separates pathogenicity triage (`GCK V455M` moves from `NEUTRAL` to `UNCERTAIN_PATHOGENICITY` + `DEFER_AMBIGUOUS`, while `CASR A116T` at `p_path = 0.143` remains an openly documented mild-GOF pathogenicity false negative while still exposing its `0.264` within-gene GOF score).

![reliability curves and v3.0 mondrian collapse vs v3.1 selective precision](results/figures/fig2_calibration_and_confident_error_postmortem.png)

## 3. fresh 3-domain independent validation (zero overlap with v1, v2, and v3)

[v4_fresh_independent_audit.json](file:///Users/coleg/OpenResearch/results/v4_audit/v4_fresh_independent_audit.json) evaluates the exact final shipped v3.1 model with zero refitting or threshold tuning across three completely new domains assembled after v3.0 was frozen. note one pipeline detail documented in the audit json: during batch extraction on the fresh suite, Foldseek 3Di descriptor filename matching missed UniProt accessions on symlinked PDBs, activating `SignFoldPredictor`'s built-in ESM-2 fallback for SaProt (so `SaProt_LLR` equals `ESM2_LLR` on the fresh suite, whereas the 401-gene audit and 8 live clinical runs used full Foldseek plus `SaProt_650M_AF2`).

### domain 1: UniProtKB experimental site-directed mutagenesis (`1,193` brand-new unseen human genes)

curated single-residue experimental `ft_mutagen` GOF vs LOF records strictly restricted to human proteins absent from all `2,923` genes in GLOF, HGMD, and PreMode (zero feature leakage because SignFold wild-type site queries strictly exclude `ft_mutagen`, `ft_variant`, and all disease fields). to control for mutagenesis assay chemistry, results are reported both on all `1,193` unseen genes (`n = 2,714`, `279` GOF, `10.3%` base rate) and after removing all `->A` alanine scans and `S/T/Y->D/E` phosphomimetics (`673` unseen genes, `n = 1,153`, `153` GOF, `13.3%` base rate). p-values are two-sided whole-gene clustered bootstrap tests comparing `Shipped SignFold WithinGene` against each baseline:

| model | all 1,193 unseen genes: AUROC / eqG AUROC (`p` vs WG) | all 1,193: AUPRC | non-Ala/PhosMim 673 genes: AUROC / eqG AUROC (`p` vs WG) | unseen bidirectional within-gene (`86` genes: mean / demeaned) |
| --- | ---: | ---: | ---: | ---: |
| ThermoMPNN `-ddG` | 0.5831 / 0.5454 (`p = 0.0003`) | 0.1205 | 0.5626 / 0.5169 (`p = 0.0003`) | 0.5810 / 0.5830 (`p = 0.0017`) |
| Actual JENNIE (`glof_clf.pkl`) | 0.6033 / 0.5765 (`p = 0.0003`) | 0.1781 | 0.6130 / 0.5976 (`p = 0.0003`) | 0.5832 / 0.5842 (`p = 0.0082`) |
| Shipped SignFold Full (clinical prior) | 0.6559 / 0.6475 (`p = 0.0003`) | 0.1888 | 0.6269 / 0.6272 (`p = 0.0027`) | n/a (gene-shifted) |
| AlphaFold2 `-pLDDT` | 0.6665 / 0.6533 (`p = 0.0003`) | 0.2047 | 0.6523 / 0.6438 (`p = 0.0087`) | 0.6422 / 0.6540 (`p = 0.0104`) |
| ProteinMPNN `ctx LLR` | 0.6806 / 0.6760 (`p = 0.0003`) | 0.1960 | 0.6780 / 0.6662 (`p = 0.0003`) | 0.6776 / 0.6917 (`p = 0.0968`) |
| ESM-2 650M LLR | 0.6889 / 0.6972 (`p = 0.0003`) | 0.2573 | 0.7003 / 0.6967 (`p = 0.0147`) | 0.7138 / **0.7488** (`p = 0.6261`) |
| Shipped SignFold Site | 0.7285 / 0.7309 | 0.2186 | 0.7210 / 0.7244 | 0.6691 / 0.6786 |
| **Shipped SignFold WithinGene** | **0.7644** / **0.7668** | **0.2593** | **0.7608** / **0.7656** | **0.7408** / 0.7304 |

**key failure and design lesson:** `SignFold Full` drops `-0.1085` AUROC (`0.7644 -> 0.6559`, `p = 0.0003`) and `-0.1340` on non-artifact genes (`0.7608 -> 0.6269`, `p = 0.0027`) on experimental mutagenesis, losing numerically to raw `ESM-2` and `ProteinMPNN`. the clinical GLOF plus gnomAD gene prior learns clinical disease gene prevalence, which transfers positively to clinical disease registries (401 unseen clinical genes) but hurts on non-clinical experimental mutagenesis across the general proteome. users evaluating non-clinical protein engineering or experimental mutagenesis should use `p_gof_within_gene`, while clinical variant triage should inspect both `p_gof_within_gene` and `p_gof_full`.

### domain 2 & 3: CIViC clinical oncology, explicit paired `CARD11`, and 14 untouched ProteinGym DMS assays

- **CIViC live clinical oncology functional evidence (`39` zero-overlap novel missense variants across `12` cancer genes, `29` GOF; all `59` variants across `17` genes):** `Shipped SignFold Full` scores `0.8276` AUROC (`0.8726` all) vs `Actual JENNIE` `0.7759` (`0.8488` all, `p = 1.00`), `ESM-2` `0.6828`, and `ProteinMPNN` `0.6724`, but **trails `AlphaFold2 -pLDDT` (`0.9603` novel, `0.9363` all)** because cancer GOF hotspots in CIViC cluster heavily in flexible activation loops while tumor-suppressor LOFs sit in rigid cores. severe GOF prior shift (`74.4%` GOF vs `11.8%` in GLOF) produces `ECE = 0.3682`, and v3.1 safely abstains (`0` calls).
- **explicit paired wet-lab `CARD11` GOF vs LOF (`Meitlis_2020_gof` + `Meitlis_2020_lof`, `n = 447`: `213` explicit GOF hits vs `234` explicit LOF hits):** `Shipped SignFold WithinGene` scores `0.8425` (`0.8558` vs `0.5682` `Actual JENNIE` and `0.7668` `ProteinMPNN` on `288` JENNIE-matched variants), beating `ThermoMPNN` (`0.8150`), `ProteinMPNN` (`0.7590`), and `ESM-2` (`0.7515`), while trailing `AlphaFold2 -pLDDT` (`0.9122`) on CARD11's disordered autoinhibitory linker.
- **14 untouched ProteinGym v1.3 human functional DMS assays (`50,540` fresh variants, strictly excluding all 8 earlier DMS assays):** on pathogenicity, `Shipped SignFold Path` leads both across all 14 assays (`0.7296` mean AUROC vs `0.7109` ESM-2, `0.6882` ProteinMPNN; JENNIE-matched `0.7718` vs `0.5389` JENNIE) and across the `6` completely unseen genes (`ADRB2`, `CASP3`, `CASP7`, `SERPINE1`, `SLC22A1`, `SLC6A4`: `0.7009` vs `0.6933` ESM-2, `0.6750` ProteinMPNN; JENNIE-matched `0.7528` vs `0.5523` JENNIE). on extreme-activity top-10% vs bottom-15% direction, `Shipped SignFold WithinGene` beats `Actual JENNIE` (`0.7768` vs `0.5641` across 14 assays) and `ProteinMPNN` (`0.7574`, winning 10/14 assays including `PPARG 0.980`, `OTC 0.964`, `SERPINE1 0.903`, `ADRB2 0.856`), but trails raw `ESM-2 LLR` (`0.7871` across 14 assays; `0.7771` vs `0.7250` across the 6 unseen genes), driven by failures on small-n `CASP7` (`n = 62`, `0.386`), `MET` (`0.505` vs `0.772` JENNIE), and `SLC6A4` (`0.788` vs `0.890` ESM-2).

![fresh 3-domain independent validation across 1,193 uniprot genes, civic, card11, and 14 proteingym dms assays](results/figures/fig3_fresh_independent_validation.png)

## 4. controlled 6-modality biophysical ablation ladder and paired within-gene tests

5-fold gene-disjoint cross-validation on GLOF (`n = 82,150` structure-aligned variants across `2,500` genes; `81` bidirectional genes; zero gene or gnomAD features in all six tiers, from [v3_full_audit.json](file:///Users/coleg/OpenResearch/results/v3_audit/v3_full_audit.json)):

| modality tier | features | site unseen-gene direction AUROC | site within-gene mean AUROC | conditional-logit within-gene AUROC |
| --- | ---: | ---: | ---: | ---: |
| 1. sequence only (ESM-2 LLR + AA chemistry) | 36 | 0.5974 | 0.5652 | 0.5357 |
| 2. + 3d geometry, RSA, GNM & contact graph | 78 | 0.6957 | 0.6432 | 0.5823 |
| 3. + ThermoMPNN `ddG` & masked-self ProteinMPNN | 99 | 0.6956 | 0.6438 | 0.5974 |
| 4. + SaProt 650M AF2 (3Di+AA structure-aware PLM) | 111 | 0.7186 | 0.6373 | 0.5907 |
| 5. + PeSTo 5-channel 3d quaternary interfaces | 140 | 0.7177 | 0.6533 | 0.6269 |
| 6. + UniProt 3d functional-site distances (full site) | 169 | **0.7456** | **0.6619** | **0.6309** |

![controlled 6-modality ablation ladder and paired within-gene forest plot](results/figures/fig4_ablation_and_within_gene_fresh.png)

## known limitations and when not to trust signfold

- **no guaranteed `CONFIDENT_GOF` calling on unseen genes:** at `alpha <= 0.20` (`>= 80%` to `95%` target precision), `SelectiveRiskCalibrator` abstains on `CONFIDENT_GOF` because rare-class precision on unseen genes peaks at `78.8%` (`95%` gene LCB `54.9%`). use `direction_priority = ELEVATED_GOF_CANDIDATE` (`p_gof_full >= 0.47`) strictly for experimental prioritization, not clinical diagnosis.
- **gene-prior domain shift:** `p_gof_full` incorporates clinical GLOF gene prevalence and gnomAD v4.1 population constraint. it helps on unseen clinical genes (`0.7087` vs `0.6595` site-only) but degrades performance on non-clinical experimental mutagenesis (`0.6559` vs `0.7644` within-gene) and lowers somatic oncology AUPRC (`0.4034` vs `0.5750` without gnomAD). use `p_gof_within_gene` for experimental mutagenesis or within-gene comparisons, and `p_gof_full_no_gnomad` for somatic oncology.
- **prior shift breaks probability calibration:** under extreme base-rate shift (`CIViC`, `74.4%` GOF vs `11.8%` training), raw probabilities are under-confident (`ECE = 0.3682`) and selective calling abstains.
- **mild fold-preserving GOF pathogenicity false negatives:** `25.1%` of GLOF GOF variants (`35.3%` on the 401 unseen clinical genes) score `p_path < 0.35`, and `25.2%` on the 401 genes remain `< 0.15` (including `CASR A116T` at `0.143`). always inspect `selective_direction_call` and `p_gof_within_gene` independently of `pathogenicity_call` when pathogenicity is already known from clinical genetics.
- **single-seed vs 5-fold ensemble variance:** shipping one full-GLOF seed keeps the bundle at `7.2 mb` and improves equal-gene unseen AUROC (`0.7087` vs `0.6964`), but drops within-gene AUROC by `-0.017` across 69 clinical bidirectional genes (`p = 0.0205`).
- **simple structural baselines can still win on specific domain niches:** `AlphaFold2 -pLDDT` outperforms all trained models on `CIViC` (`0.960`) and `CARD11` (`0.912`), and zero-shot `ESM-2 650M` outperforms `SignFold WithinGene` on `6` unseen ProteinGym DMS extreme-activity splits (`0.777` vs `0.725`, driven by `CASP7` and `SLC6A4`).

## installation and quickstart

verified in a clean isolated `uv` virtual environment on macOS (python 3.12, zero `libomp` conflict, 7.2 mb portable weights bundled directly in `artifacts/models/`):

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -v tests/test_signfold.py
.venv/bin/signfold info
```

run live end-to-end prediction and generate an interactive `3Dmol.js` biophysical HTML report (caches AlphaFold2 PDB, UniProt wild-type physical sites, ThermoMPNN, PeSTo, and ESM-2 650M in `~/.cache/signfold`; uses `foldseek` plus `SaProt_650M_AF2` automatically when `foldseek` is on `PATH`, falling back cleanly to ESM-2 profiles otherwise):

```bash
.venv/bin/signfold predict --gene BRAF --variant V600E --alpha 0.10 --html braf_v600e.html
```

## repository layout

- `src/signfold/`: installable python package (`biophysics.py`, `graph_features.py`, `models.py`, `conformal.py`, `metrics.py`, `predictor.py`, `report.py`, `cli.py`).
- `artifacts/models/`: bundled 7.2 mb zero-pickle signfold v3.1 production weights (`manifest.json` with `selective_calibrators`, `portable_v3/`, `gnomad_v4_lookup.parquet`).
- `scripts/colab/`: reproducible colab scripts (`v3_01` through `v3_04` for training and v3 audit; `v4_01_benchmark_shipped_on_401_and_clinical.py` and `v4_02_validate_on_fresh_independent_data.py` for shipped-model and fresh 3-domain validation).
- `scripts/generate_figures.py`: regenerates all four audit figures from the tracked JSON artifacts.
- `results/v4_audit/`: complete reproducible shipped-model audit (`v4_shipped_401_audit.json`), fresh 3-domain independent validation (`v4_fresh_independent_audit.json`), live clinical verification (`v4_live_clinical_verification.json`), and eight updated v3.1 interactive HTML reports (`results/v4_audit/reports/`).
- `results/v3_audit/`: earlier v3.0 5-fold cv audit retained for full historical transparency.
- `results/figures/`: four v3.1 audit figures generated directly from the JSON results.
- `tests/test_signfold.py`: 11 automated unit, SE(3)-invariance, gene-clustered statistical, Mondrian coverage, selective precision control, CLI, and checkpoint inference tests.
