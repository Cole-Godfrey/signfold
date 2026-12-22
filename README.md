# signfold v3.0

signfold is a disentangled 3d biophysical missense variant predictor and gene-level evaluation suite for separating gain-of-function (GOF) from loss-of-function (LOF) and neutral substitutions. it combines six wild-type structural, thermodynamic, interface, and evolutionary modalities with a full-proteome unseen-gene prior and mondrian conformal risk control, shipped as a self-contained 7.2 mb zero-pickle package.

## what is new relative to published methods

published GOF vs LOF predictors fall into two limiting regimes: sequence-embedding classifiers such as `JENNIE` (2026) learn strong gene-level priors from ESM-2 protein embeddings but collapse to chance (`0.50` auroc) when separating GOF from LOF inside the same bidirectional gene, while structure or multi-feature models such as `LoGoFunc` (*Genome Medicine*, 2023) and `PreMode` (*Nature Communications*, 2025) omit quaternary multi-channel 3d interfaceomes, do not disentangle site biophysics from gene identity, or rely on variant-level resampling that overstates significance across shared genes.

signfold v3.0 introduces three concrete advances verified by controlled ablations and gene-level statistical tests:

1. **six-modality wild-type 3d biophysics with zero disease-label leakage:** integrates AlphaFold2 3d geometry, Shrake-Rupley relative solvent accessibility (RSA), Gaussian Network Model (GNM) elastic-network hinge strain and perturbation response scanning (PRS), ThermoMPNN folding stability (`ddG`), strictly masked-self ProteinMPNN inverse folding, Foldseek 3Di plus `SaProt_650M_AF2` structure-aware log-likelihoods, **PeSTo 5-channel 3d quaternary interfaces** (protein, DNA/RNA, ion, ligand, and lipid binding probabilities across 2,875 human structures), **UniProt wild-type 3d functional-site Euclidean distances** (active, binding, disulfide, PTM, transmembrane, and DNA/zinc-finger annotations, strictly excluding all disease, variant, and mutagenesis fields), and full-length tiled ESM-2 650M (removing the 1022-residue truncation ceiling).
2. **disentangled site-mechanism and gene-prior architecture:** strictly isolates gene-invariant site mechanism experts (`SignFold3_WithinGene` and `SignFold3_Site`, trained via stratified conditional logistic regression, `PairLogitPairwise` CatBoostRanker, within-protein-invariant LightGBM, and site GBDTs with zero gene or population-constraint inputs) from an independent 2,809-gene multi-modal prior (`SignFold3_Full_NoGnomAD` using 3d/interface/PLM proteome features for somatic oncology, and `SignFold3_Full` adding unsupervised gnomAD v4.1 constraint for germline rare disease), combined via non-negative convex fusion.
3. **gene-level evaluation and portable zero-pickle deployment:** evaluates every external comparison using whole-gene clustered paired bootstrap (both variant-weighted and equal-gene-weighted auroc and auprc) and paired per-gene wilcoxon signed-rank tests. production weights ship directly in `artifacts/models/` (7.2 mb total: CatBoost `.cbm`, gzipped pure-JSON LightGBM evaluator avoiding macOS `libomp` collisions, `NumPy` linear transforms, and bundled 18,204-gene gnomAD v4.1 lookup).

## controlled 6-modality ablation ladder

5-fold gene-disjoint cross-validation on GLOF (`n = 82,150` structure-aligned variants across `2,500` genes; `81` bidirectional genes for conditional-logit within-gene auroc; zero gene-level or gnomAD features in all six tiers):

| modality tier | features | site unseen-gene direction auroc | site within-gene mean auroc | conditional-logit within-gene auroc | conditional-logit `>=5`/class auroc |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1. sequence only (ESM-2 LLR + AA chemistry) | 36 | 0.5974 | 0.5652 | 0.5357 | 0.5151 |
| 2. + 3d geometry, RSA, GNM & contact graph | 78 | 0.6957 | 0.6432 | 0.5823 | 0.5659 |
| 3. + ThermoMPNN `ddG` & masked-self ProteinMPNN | 99 | 0.6956 | 0.6438 | 0.5974 | 0.5866 |
| 4. + SaProt 650M AF2 (3Di+AA structure-aware PLM) | 111 | 0.7186 | 0.6373 | 0.5907 | 0.5787 |
| 5. + PeSTo 5-channel 3d quaternary interfaces | 140 | 0.7177 | 0.6533 | **0.6269** | **0.5976** |
| 6. + UniProt 3d functional-site distances (full site) | 169 | **0.7456** | **0.6619** | **0.6309** | **0.6038** |

adding the full 2,809-gene multi-modal prior raises 5-fold gene-disjoint GLOF direction auroc to `0.7935` without gnomAD (`auprc 0.3961`) and `0.8195` with gnomAD v4.1 (`auprc 0.3936`), compared with `0.7409` published for JENNIE. under strict paralog-family-disjoint splitting, signfold v3.0 reaches `0.7968` direction auroc (`0.7370` without gnomAD), `0.9300` pathogenicity auroc, and `0.6685` within-gene bidirectional auroc.

![signfold v3 ablation ladder and glof performance](results/figures/fig1_v3_ablation_and_glof.png)

## untouched multi-domain validation (strict gene-level testing)

all external models were evaluated strictly out of sample on variants absent from GLOF training (`v3_full_audit.json`). `Actual JENNIE` uses the official published `victormaricato/glof-lof-gof-classifier/glof_clf.pkl` with both wild-type and mutant ESM-2 650M embeddings (`2,560` dims). `Official LoGoFunc` uses published predictions from `PreMode` evaluated exclusively on non-Itan cohorts (`CKB`, `Cancer`, and `Heyne`) to prevent any overlap with LoGoFunc's training data.

### 1. pooled unseen-gene direction across 401 completely unseen human genes

combines all genes 100% absent from GLOF across Gerasimavicius HGMD, CKB, Cancer, Heyne, and Itan (`n = 1,475` variants: `218` GOF, `1,257` LOF across `401` unseen genes; `pos <= 1020` subset: `n = 1,424`, eliminating JENNIE sequence truncation). p-values are two-sided whole-gene clustered bootstrap tests comparing `SignFold3_Full` against each baseline:

| model | all pos: equal-gene auroc (p vs full) | all pos: equal-gene auprc (p vs full) | all pos: variant auroc / auprc | `pos <= 1020`: equal-gene auroc (p vs full) |
| --- | ---: | ---: | ---: | ---: |
| AlphaMissense | 0.4732 (`p = 0.0003`) | 0.1181 (`p = 0.0007`) | 0.5723 / 0.1603 | 0.4738 (`p = 0.0007`) |
| SaProt 650M LLR (0-shot) | 0.5685 (`p = 0.0107`) | 0.2023 (`p = 0.0907`) | 0.5141 / 0.1698 | 0.5678 (`p = 0.0093`) |
| Actual JENNIE (`glof_clf.pkl`) | 0.5763 (`p = 0.0087`) | 0.1954 (`p = 0.0160`) | 0.6582 / 0.2400 | 0.5762 (`p = 0.0087`) |
| ProteinMPNN `ctx LLR` (0-shot) | 0.5835 (`p = 0.0167`) | 0.1538 (`p = 0.0120`) | 0.5460 / 0.1601 | 0.5857 (`p = 0.0180`) |
| ESM-2 650M LLR (0-shot) | 0.6290 (`p = 0.1440`) | 0.2007 (`p = 0.1160`) | 0.5767 / 0.1861 | 0.6270 (`p = 0.1347`) |
| SignFold v3 Site (no gene prior) | 0.6557 | 0.2434 | **0.7156** / 0.4477 | 0.6557 |
| SignFold v3 No-gnomAD | 0.6795 | 0.2523 | 0.7050 / 0.3808 | 0.6795 |
| **SignFold v3 Full** | **0.6964** | **0.2933** | 0.7133 / **0.4573** | **0.6970** |

even without gnomAD (`SignFold3_Full_NoGnomAD`), signfold significantly outperforms Actual JENNIE (`eqG delta = +0.1032`, `95% CI [+0.0209, +0.1818]`, `p = 0.0180`) and ProteinMPNN (`+0.0961`, `p = 0.0387`) across all 401 unseen genes, and retains the exact same significance on `pos <= 1020` (`p = 0.0180` vs JENNIE, `p = 0.0453` vs ProteinMPNN).

### 2. strictly non-itan oncology (`CKB + Cancer`) and electrophysiology (`Heyne`) vs official `LoGoFunc`

| model | oncology unseen, 152 genes (n=625) auroc / auprc | oncology equal-gene auroc / auprc | Heyne channels, all 11 genes (n=244) auroc / auprc | Heyne unseen, 5 genes (n=186) auroc / auprc |
| --- | ---: | ---: | ---: | ---: |
| Official LoGoFunc | 0.5945 / 0.1875 | 0.5143 / 0.0947 | 0.7654 / 0.6460 | 0.7013 / 0.4429 |
| Actual JENNIE (`glof_clf.pkl`) | 0.7385 / 0.4900 | 0.5907 / 0.2316 | 0.5632 / 0.5053 | 0.4128 / 0.2764 |
| ProteinMPNN `ctx LLR` (0-shot) | 0.4531 / 0.1242 | 0.4494 / 0.0790 | 0.6258 / 0.3320 | 0.6513 / 0.2779 |
| SaProt 650M LLR (0-shot) | 0.5082 / 0.1660 | 0.4882 / 0.1235 | 0.5562 / 0.2970 | 0.5732 / 0.2508 |
| SignFold v3 No-gnomAD | **0.7435** / **0.5610** | 0.5929 / 0.2130 | 0.6855 / 0.5947 | 0.8201 / 0.7228 |
| **SignFold v3 Full** | 0.7341 / 0.4301 | **0.6483** / **0.2388** | **0.8709** / **0.7544** | **0.8788** / **0.8533** |

on untouched oncology genes, `SignFold3_Full` beats Official LoGoFunc significantly on equal-gene auprc (`delta = +0.1374`, `p = 0.0027`; variant auroc `+0.1404`, `p = 0.0727`) and beats ProteinMPNN (`eqG auprc p = 0.0213`). on Heyne ion channels, `SignFold3_Full` leads all models (`0.8709` overall, `0.8788` unseen) and significantly beats SaProt (`p = 0.0292`).

![untouched unseen-gene validation across 401 genes, oncology, and electrophysiology](results/figures/fig2_v3_untouched_unseen_genes.png)

### 3. within-gene bidirectional GOF vs LOF separation (paired per-gene wilcoxon tests)

mean per-gene auroc / within-gene demeaned auroc across strictly non-GLOF variants inside bidirectional genes (any gene-constant shortcut scores `0.5000`):

| model | GLOF CV (81 genes) | untouched non-Itan (63 genes) | untouched non-Itan `pos <= 1020` (60 genes) | all untouched non-GLOF (69 genes) | high-power `>=3`/class (27 genes) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Actual JENNIE (`glof_clf.pkl`) | 0.5000 / 0.5000 | 0.5233 / 0.5068 | 0.5248 / 0.5141 | 0.5359 / 0.5099 | 0.5015 / 0.5090 |
| AlphaMissense | 0.4721 / 0.4478 | 0.4401 / 0.4363 | 0.4356 / 0.4303 | 0.4334 / 0.4411 | 0.4316 / 0.4231 |
| ProteinMPNN `ctx LLR` (0-shot) | 0.6505 / 0.5868 | 0.5544 / 0.5561 | 0.5765 / 0.5606 | 0.5484 / 0.5578 | 0.5951 / 0.5773 |
| AF2 `-pLDDT` (0-shot) | 0.6487 / 0.5606 | 0.6092 / 0.5597 | 0.6073 / 0.5577 | 0.6205 / 0.5600 | 0.5931 / 0.5640 |
| SaProt 650M LLR (0-shot) | 0.5689 / 0.5644 | 0.5983 / 0.5800 | 0.6143 / 0.5802 | 0.5848 / 0.5765 | 0.6308 / 0.5819 |
| ESM-2 650M LLR (0-shot) | 0.5581 / 0.5555 | 0.6327 / 0.5812 | 0.6398 / 0.5791 | 0.6092 / 0.5749 | 0.6472 / 0.5853 |
| **SignFold v3 Within-Gene** | 0.6586 / **0.5992** | 0.6387 / **0.5941** | 0.6475 / **0.5938** | 0.6297 / **0.5947** | 0.6550 / **0.6074** |
| **SignFold v3 Site** | **0.6659** / 0.5817 | **0.6470** / 0.5923 | **0.6557** / 0.5904 | **0.6341** / 0.5915 | **0.6597** / 0.6021 |

key paired gene-level wilcoxon tests:

- **untouched non-Itan (`63` genes):** `SignFold3_Site` beats Actual JENNIE (`+0.1237`, `wilcoxon p = 0.0075`, demeaned `p = 0.0007`), ProteinMPNN (`+0.0926`, `p = 0.0170`; `SignFold3_WG`: `+0.0843`, `p = 0.0029`, demeaned `p = 0.0003`), AlphaMissense (`+0.1943`, `p = 0.0017`), and AF2 `-pLDDT` on demeaned auroc (`+0.0326`, `p = 0.0367`). all significance holds on `pos <= 1020` (`60` genes).
- **high-power untouched `>=3`/class (`27` genes):** `SignFold3_Site` (`0.6597`, weighted `0.6669`) and `SignFold3_WG` (`0.6550`, demeaned `0.6074`) beat Actual JENNIE (`p = 0.0008`), ProteinMPNN (`p = 0.0074`), AF2 `-pLDDT` (`p = 0.0303`), and AlphaMissense (`p = 0.0004`), while remaining ahead of SaProt (`+0.0289`) and ESM-2 (`+0.0124`).
- **GLOF CV (`81` genes):** where ESM-2 (`0.5581`) and SaProt (`0.5689`) drop sharply, `SignFold3_WG` (`0.6586`) significantly beats ESM-2 (`+0.1005`, `p = 0.0039`, demeaned `p = 0.0007`), SaProt (`+0.0896`, `p = 0.0060`, demeaned `p = 0.0107`), and ThermoMPNN (`demeaned p = 0.0067`). signfold v3.0 is the only model consistently at the top across both germline and external multi-domain bidirectional suites.

![within-gene bidirectional separation and paired gene-level significance](results/figures/fig3_v3_within_gene_bidirectional.png)

### 4. unseen-gene pathogenicity (`HGMD`, 141 genes) and wet-lab ProteinGym v1.3 DMS (8 assays)

across `141` completely unseen HGMD genes (`n = 2,533` variants; `pos <= 1020`: `n = 2,467`), `SignFold3_Path` scores `0.7842` auroc (`0.4178` auprc), significantly beating every baseline at the whole-gene cluster level: AlphaMissense (`0.7484`, `+0.0359`, `p = 0.0048`; `pos <= 1020`: `+0.0401`, `p = 0.0024`), SaProt 650M (`0.7411`, `p = 0.0016`), ESM-2 650M (`0.7209`, `p = 0.0002`), ProteinMPNN (`0.6542`, `p = 0.0002`), and Actual JENNIE (`0.5937`, `p = 0.0002`).

across all 8 aligned human wet-lab ProteinGym v1.3 deep mutational scanning assays (binary pathogenicity auroc / extreme-activity top-10% vs bottom-15% direction auroc):

| gene (unseen in GLOF?) | n | JENNIE path / dir | ProteinMPNN path / dir | SaProt 650M path / dir | ESM-2 650M path / dir | SignFold v3 path / WG dir |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `CYP2C9` (yes) | 1,400 | 0.715 / 0.568 | 0.878 / 0.911 | 0.907 / 0.954 | **0.925** / 0.963 | 0.924 / **0.968** |
| `SCN5A` (yes) | 224 | 0.500 / 0.500 | 0.546 / 0.500 | 0.544 / **0.592** | 0.567 / 0.520 | **0.575** / 0.561 |
| `VKORC1` (yes) | 697 | 0.510 / 0.464 | 0.595 / 0.623 | 0.710 / 0.782 | 0.744 / **0.820** | **0.763** / 0.717 |
| `GCK` (no) | 1,400 | 0.681 / 0.724 | 0.742 / 0.760 | 0.852 / 0.871 | 0.855 / **0.871** | **0.871** / 0.835 |
| `KCNE1` (no) | 975 | 0.657 / 0.505 | 0.583 / 0.623 | 0.881 / **0.981** | 0.830 / 0.916 | **0.881** / 0.822 |
| `MAPK1` (no) | 1,400 | 0.514 / **0.498** | 0.500 / 0.433 | 0.552 / 0.455 | 0.572 / 0.490 | **0.636** / 0.378 |
| `PTEN` (no) | 1,400 | 0.686 / 0.571 | 0.817 / 0.896 | 0.891 / 0.958 | 0.873 / 0.918 | **0.919** / **0.963** |
| `SRC` (no) | 1,238 | 0.488 / 0.615 | 0.651 / 0.659 | 0.776 / 0.776 | 0.905 / **0.917** | **0.912** / 0.697 |

![unseen-gene pathogenicity, proteingym dms, and mondrian conformal calibration](results/figures/fig4_v3_pathogenicity_dms_and_conformal.png)

## honest limitations

1. **variant-weighted vs equal-gene-weighted unseen-gene CIs:** across the 401 unseen genes, variant-weighted pooled auroc (`0.7133` vs JENNIE `0.6582`, `p = 0.254`) has wide whole-gene bootstrap intervals because a small handful of high-count genes contribute a large share of GOF variants. weighting every unseen gene equally removes that leverage and yields significant gains (`0.6964` vs `0.5763`, `p = 0.0087`).
2. **somatic oncology within-gene separation and gnomAD shift:** germline population constraint (gnomAD v4.1) improves germline channelopathies (`Heyne`: `0.6855 -> 0.8709`) and GLOF (`0.7935 -> 0.8195`), but lowers somatic oncology variant auprc (`CKB+Cancer`: `0.5610 -> 0.4301`). for somatic cancer interpretation, use `p_gof_full_no_gnomad` and `p_gof_site`. on the `15` bidirectional non-GLOF cancer genes alone, `SignFold3_WG` (`0.571`) beats ProteinMPNN (`0.466`) but trails Official LoGoFunc (`0.634`, `p = 0.36`, underpowered at `n = 15`).
3. **conformal coverage under domain shift:** mondrian split conformal prediction satisfies nominal class-conditional coverage on exchangeable unseen germline genes in GLOF (`94.8%` LOF / `94.8%` GOF at target `95%`; `89.6%` / `90.5%` at target `90%`, `84.0%` selective accuracy on `64.5%` called variants), but drops to `83.1%` overall (`88.0%` GOF, `82.3%` LOF) at target `95%` on mixed germline+somatic external cohorts due to prior and domain shift.
4. **external zero-shot sequence baseline parity on select DMS assays:** while signfold leads all models on 7/8 DMS pathogenicity assays and beats ESM-2 on GLOF within-gene (`p = 0.0039`), zero-shot ESM-2/SaProt LLR remains strong on single-assay wet-lab extreme-activity screens such as `KCNE1` and `SRC`, and all models fail to separate `MAPK1` resistance/gain extremes (`<0.50`).

## installation and quickstart

tested in a clean isolated `uv` virtual environment on macOS (python 3.12, zero `libomp` conflict, 7.2 mb portable weights bundled directly in `artifacts/models/`):

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -v tests/test_signfold.py
.venv/bin/signfold info
```

run live end-to-end prediction and generate an interactive `3Dmol.js` biophysical HTML report (downloads AlphaFold2 PDB, UniProt wild-type physical sites, ThermoMPNN, PeSTo, and ESM-2 650M into `~/.cache/signfold`; uses local `foldseek` plus `SaProt_650M_AF2` automatically when `foldseek` is on `PATH`, falling back cleanly to ESM-2 profiles otherwise):

```bash
.venv/bin/signfold predict --gene BRAF --variant V600E --alpha 0.10 --html braf_v600e.html
```

## repository layout

- `src/signfold/`: installable python package (`biophysics.py`, `graph_features.py`, `models.py`, `conformal.py`, `metrics.py`, `predictor.py`, `report.py`, `cli.py`).
- `artifacts/models/`: bundled 7.2 mb zero-pickle signfold v3.0 production weights (`manifest.json`, `portable_v3/`, `gnomad_v4_lookup.parquet`).
- `scripts/colab/`: end-to-end reproducible colab training, extraction, auditing, and clinical verification pipeline (`v3_01` through `v3_04`, plus earlier v2.1 audit script `09`).
- `scripts/generate_figures.py`: regenerates all four publication figures from `results/v3_audit/v3_full_audit.json`.
- `results/v3_audit/`: complete gene-level statistical audit json (`v3_full_audit.json`), assembly summary, and live clinical verification json.
- `results/figures/` & `results/reports/`: four v3.0 figures and eight standalone `3Dmol.js` interactive HTML reports (`KCNJ11`, `GCK`, `CASR`, `BRAF`, `TP53`).
- `tests/test_signfold.py`: 10 automated unit, SE(3)-invariance, gene-clustered statistical, conformal, CLI, and v3.0 checkpoint inference tests.
