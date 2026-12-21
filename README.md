# signfold

signfold predicts whether a human missense variant is pathogenic and whether it causes gain-of-function (GOF) or loss-of-function (LOF) directly from 3d protein structure, thermodynamic stability, elastic-network dynamics, and full-length protein language model perturbations, wrapped in class-conditional mondrian conformal risk control.

across 81,377 structure-aligned human variants in the GLOF clinical benchmark (2,729 GOF, 20,981 LOF, 57,672 neutral across 2,636 AlphaFold2 structures and 96 dual-mechanism genes), signfold v2.1 reaches `0.9380` pathogenicity auroc (vs `0.9205` for AlphaMissense and `0.7576` for our WT-mean JENNIE reproduction, paired bootstrap `p = 0.001`), `0.7585` unseen-gene direction auroc (vs `0.7392` for JENNIE, `p = 0.001`), `0.6670` paralog-family-disjoint direction auroc (vs `0.6100` for JENNIE, `p = 0.001`), and `0.6470` within-gene bidirectional auroc (`0.6580` on 76 external HGMD bidirectional genes vs `0.5000` chance for gene-level WT-mean baselines).

## the unsolved problem

existing variant effect predictors fail on GOF vs LOF direction in four concrete ways:

1. zero-shot foundation models separate pathogenic from neutral variants well (`0.83` to `0.92` auroc) yet sit near chance on GOF vs LOF direction (`0.51` to `0.60` auroc across AlphaMissense, ESM-1v, ESM-2, ESM-3 1.4B, ESM-IF1, and Evo2-1B on 23,709 GLOF pathogenic variants).
2. supervised protein-pooled models (such as WT-mean ESM-2 pooling used in JENNIE) exploit a gene-shortcut trap: they classify which gene tends to be GOF or LOF across genes, scoring exactly `0.5000` auroc inside bidirectional dual-mechanism genes where opposite mechanisms demand opposite clinical treatments (`KCNJ11`, `ABCC8`, `CASR`, `GCK`, `CACNA1A`, `TSHR`, `GNAO1`).
3. mean-pooled sequence models collapse on pathogenicity (`0.7576` vs `0.9205` for AlphaMissense), degrade sharply when paralog families are held out (`0.6100` family-disjoint auroc), and drop 26% of long-protein variants past the 1,022-residue ESM-2 truncation boundary.
4. no existing GOF vs LOF tool provides calibrated, class-conditional deferral guarantees when evidence is ambiguous.

## how signfold works

signfold factorizes missense mechanism prediction into three strictly separated components:

1. **gene-invariant 3d biophysical site representation (226 features + 3d k-nn subgraphs + local perturbation vectors)**:
   - 3d structural geometry and shrake-rupley relative solvent accessibility (RSA), multi-shell c-beta packing density, half-sphere exposure, surface burial depth, concave pocket geometry, and backbone dihedrals from AlphaFold2 v6 structures.
   - gaussian network model (GNM) slow-mode mobility, mechanical hinge strain, perturbation response scanning (PRS) allosteric effectiveness and sensitivity, and 3d residue contact-graph centrality (betweenness, closeness, pagerank, clustering).
   - exact vectorized ThermoMPNN folding stability (`ddG`) and strictly masked-self ProteinMPNN 3d inverse-folding log-likelihood ratios (`mpnn_ctx_llr`, pure-backbone `mpnn_bb_llr`, and site entropies).
   - full-length tiled ESM-2 650M wild-type profiles (zero 1,022-aa truncation) plus matched-context mutant-vs-wild-type 3d perturbation shifts (`AlloPerturb-3D`: local, 8-angstrom 3d contact shell, distal >=16-angstrom representation norms and epistatic kl-divergence shifts, plus protein-centered site and 3d-shell embedding deltas).
   - explicit within-protein robust z-scores, percentiles, 8-angstrom shell contrasts, and a zero-shot `3D-Struct GOF Index` aligning six physical axes where LOF fold destruction and GOF functional switching point in opposite directions.
2. **disentangled models and strict non-negative convex bayes fusion**:
   - six gene-invariant site experts (`SignFoldNet` SE(3)-invariant 3d k-nn microenvironment attention network, protein-centered LightGBM and CatBoost site classifiers, exact within-gene pairwise conditional logit and CatBoost `PairLogitPairwise` rankers, and the zero-shot `3D-Struct GOF Index`) combined via strict non-negative convex optimization (`w >= 0`, eliminating sign-flip inversion).
   - two unconfounded site outputs: `SignFold Within-Gene Specialist` (weights fit directly by within-gene pairwise RankNet loss across all six experts) and `SignFold Hybrid Site` (non-negative log-loss blend).
   - an isolated 2,581-dimensional unseen-gene context prior (protein-level ESM-2 mean/std plus 21 structural protein summaries, trained on unique genes) combined monotonically with the site likelihood ratio into `SignFold Hybrid Full (Bayes)`.
3. **mondrian split conformal clinical safety control**:
   - computes separate finite-sample nonconformity quantiles `q_lof` and `q_gof` for rare GOF and common LOF classes so both mechanisms meet target coverage `1 - alpha` (`alpha` in `{0.05, 0.10, 0.15, 0.20}`), issuing `CONFIDENT_GOF`, `CONFIDENT_LOF`, `NEUTRAL`, or `DEFER_AMBIGUOUS`.

## verified benchmark results

all supervised splits are strictly gene-disjoint (5-fold grouped by gene) or paralog-family-disjoint (5-fold grouped by sequence/family cluster), with all scalers, SVDs, pairwise rankers, fusion weights, and conformal thresholds fit strictly inside training folds.

### 1. zero-shot biophysical discovery (zero supervised labels)

evaluated on 23,709 structure-aligned GLOF pathogenic variants (96 bidirectional genes) and 3,691 external Gerasimavicius HGMD variants (458 in 152 genes unseen in GLOF, 76 bidirectional genes):

| zero-shot method | GLOF path auroc | GLOF dir auroc | GLOF within-gene mean (ge5) | HGMD all auroc | HGMD unseen-152 auroc | HGMD within-gene 76 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AlphaMissense (published) | 0.9205 | 0.5762 | 0.5463 (0.5353) | 0.5047 | 0.4486 | 0.4676 |
| ESM-2 650M LLR (published) | 0.8678 | 0.5901 | 0.5630 (0.5546) | 0.5955 | 0.6177 | 0.5891 |
| ESM-3 1.4B LLR (published) | 0.8342 | 0.5775 | 0.6176 (0.5812) | n/a | n/a | n/a |
| ESM-IF1 LLR (published) | 0.7512 | 0.5925 | 0.5965 (0.5953) | n/a | n/a | n/a |
| AF2 pLDDT (published) | 0.7783 | 0.6045 | 0.6503 (0.5906) | n/a | n/a | n/a |
| ThermoMPNN `-ddG` (ours) | 0.7439 | 0.5719 | 0.5852 (0.5946) | 0.6229 | 0.6014 | 0.5709 |
| ProteinMPNN masked-self `ctx LLR` (ours) | 0.7652 | 0.5704 | 0.6496 (0.6332) | 0.6397 | 0.6306 | 0.5944 |
| **3D-Struct GOF Index (ours)** | **0.7652** | **0.5854** | **0.6292 (0.6407)** | **0.6637** | **0.6297** | **0.5990** |

### 2. GLOF 5-fold gene-disjoint, paralog-family-disjoint, and external HGMD benchmarks

| model | GLOF path auroc | GLOF unseen-gene dir auroc (95% ci) | GLOF within-gene mean (ge5) | GLOF family-disjoint dir (path) | HGMD unseen-152 auroc | HGMD within-gene 76 (ge5) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| JENNIE repro (WT-mean GBDT) | 0.7576 | 0.7392 (0.7292, 0.7489) | 0.5000 (0.5000) | 0.6100 (0.6958) | 0.6566 | 0.5000 (0.5000) |
| Zero-Shot 3D-Struct Index | 0.7652 | 0.5854 (0.5747, 0.5955) | 0.6292 (0.6407) | 0.5854 (0.7652) | 0.6297 | 0.5990 (0.6972) |
| SignFold-3D Graph (Site) | 0.9242 | 0.5793 (0.5667, 0.5922) | 0.5846 (0.5500) | n/a | 0.6218 | 0.6004 (0.7205) |
| SignFold-GBDT Site | 0.9364 | 0.6804 (0.6705, 0.6900) | 0.6305 (0.5993) | 0.5858 (0.9297) | 0.6422 | 0.6392 (0.6835) |
| **SignFold Within-Gene Specialist** | **0.9380** | 0.6377 (0.6269, 0.6481) | **0.6470 (0.6431)** | 0.5845 (0.9297) | 0.6614 | 0.6415 (**0.7253**) |
| **SignFold Hybrid Site (unconf)** | **0.9380** | 0.6666 (0.6566, 0.6765) | 0.6415 (0.6076) | 0.5808 (0.9297) | 0.6515 | 0.6575 (0.7007) |
| **SignFold Hybrid Full (Bayes)** | **0.9380** | **0.7585 (0.7490, 0.7676)** | 0.6415 (0.6076) | **0.6670 (0.9297)** | **0.6668** | **0.6580** (0.7020) |

paired bootstrap tests confirm statistically significant gains for `SignFold Hybrid Full (Bayes)` over JENNIE on pathogenicity (`+0.1803`, `p = 0.001`), unseen-gene direction (`+0.0192`, `p = 0.001`), and paralog-family-disjoint direction (`+0.0570`, `p = 0.001`), and over AlphaMissense on external HGMD unseen-152 genes (`+0.2182`, `p = 0.001`). within-gene bidirectional wilcoxon p-value vs `0.50` is `9.77e-6` for `SignFold Within-Gene Specialist`.

![pareto frontier and gene-shortcut escape](results/figures/fig1_pareto_and_gene_shortcut.png)

### 3. controlled ablation ladder and bidirectional clinical spotlight

adding 3d geometry, RSA, GNM elastic-network dynamics, and contact-graph centrality to a sequence-only baseline lifts unseen-gene site direction from `0.5847` to `0.6899` (`+0.1052`) and within-gene auroc from `0.5555` to `0.6196` (`+0.0641`). on strictly held-out dual-mechanism genes with at least 5 GOF and 5 LOF variants (`JENNIE = 0.5000` on all), `SignFold Within-Gene Specialist` reaches `0.8899` on `GCK`, `0.8800` on `CLCN2`, `0.8400` on `CHRNE`, `0.7793` on `F9`, `0.7745` on `GNAO1`, `0.7667` on `HBA1`, `0.7647` on `CACNA1I`, `0.7468` on `TSHR`, `0.7457` on `ABCC8`, `0.7417` on `CACNA1A`, `0.7390` on `CASR`, and `0.7374` on `KCNJ11`.

![ablation ladder and clinical bidirectional spotlight](results/figures/fig2_ablations_and_bidirectional_spotlight.png)

### 4. mondrian conformal safety and zero-clinician-bias wet-lab DMS

on strictly unseen GLOF genes (23,709 pathogenic variants), mondrian conformal prediction tracks target coverage closely for both LOF and rare GOF separately:

| target coverage (`1 - alpha`) | GLOF all cov | GLOF LOF cov | GLOF GOF cov | GLOF called % | GLOF selective acc | HGMD unseen-152 cov (called %) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.95 (`alpha = 0.05`) | 0.9476 | 0.9473 | 0.9502 | 31.8% | 0.8351 | 0.8297 (38.6%) |
| 0.90 (`alpha = 0.10`) | 0.8953 | 0.8946 | 0.9003 | 49.4% | 0.7882 | 0.8166 (51.7%) |
| 0.85 (`alpha = 0.15`) | 0.8467 | 0.8452 | 0.8586 | 63.3% | 0.7580 | 0.7969 (64.0%) |
| 0.80 (`alpha = 0.20`) | 0.7937 | 0.7927 | 0.8018 | 75.7% | 0.7277 | 0.7598 (77.1%) |

on zero-clinician-bias wet-lab ProteinGym v1.3 deep mutational scanning assays (evaluated strictly out-of-fold by gene), `SignFold Within-Gene Specialist` reaches `0.9133` auroc on `PTEN` (beating ESM-2 `0.9000` and ThermoMPNN `0.8630`, `path = 0.8545`), `0.6654` on `GCK` (`3D-Struct Index = 0.7369`, `path = 0.7761`), and `0.5730` on `SCN5A` (beating ESM-2 `0.5578` and ThermoMPNN `0.4659`), while `MAPK1` (`0.4086`) remains challenging due to kinase activation-loop specificity.

![mondrian conformal coverage and wet-lab dms validation](results/figures/fig3_conformal_and_wetlab_dms.png)

![paralog generalization and opposite biophysical signatures](results/figures/fig4_generalization_and_biophysics.png)

### 5. live end-to-end clinical verification (including positions > 1,022 aa)

running the deployed `SignFoldPredictor` pipeline end-to-end from fresh PDB files through 3d biophysics, GNM, ThermoMPNN, ProteinMPNN, full-length tiled ESM-2 AlloPerturb-3D, and 3d k-nn graphs separates true GOF from true LOF in 4 out of 4 bidirectional clinical pairs (standalone interactive 3d HTML reports saved in [results/reports](results/reports/)):

| gene (length) | variant | truth | clinical phenotype | `p_path` | `p_gof_wg` | `p_gof_full` | `ddG` | `mpnn_ctx` | 3d html report |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `KCNJ11` (390) | `R50P` | GOF | neonatal diabetes (sulfonylurea responsive) | 0.396 | **0.301** | 0.314 | -0.24 | +1.16 | [KCNJ11_R50P_gof.html](results/reports/KCNJ11_R50P_gof.html) |
| `KCNJ11` (390) | `P254L` | LOF | congenital hyperinsulinism | 0.960 | **0.056** | 0.205 | +1.69 | -5.52 | [KCNJ11_P254L_lof.html](results/reports/KCNJ11_P254L_lof.html) |
| `CASR` (1,078) | `C131W` | GOF | autosomal dominant hypocalcemia | 0.478 | **0.231** | 0.158 | -0.23 | -0.04 | [CASR_C131W_gof.html](results/reports/CASR_C131W_gof.html) |
| `CASR` (1,078) | `G509R` | LOF | familial hypocalciuric hypercalcemia | 0.985 | **0.080** | 0.124 | +2.46 | -5.56 | [CASR_G509R_lof.html](results/reports/CASR_G509R_lof.html) |
| `GCK` (465) | `E442K` | GOF | hyperinsulinemic hypoglycemia | 0.849 | **0.348** | 0.118 | -0.02 | +0.56 | [GCK_E442K_gof.html](results/reports/GCK_E442K_gof.html) |
| `GCK` (465) | `F260S` | LOF | mody2 diabetes | 0.982 | **0.048** | 0.064 | +3.48 | -5.40 | [GCK_F260S_lof.html](results/reports/GCK_F260S_lof.html) |
| `ABCC8` (1,581) | `R1379L` | GOF | neonatal diabetes (pos >1,022 aa) | 0.887 | **0.238** | 0.144 | +0.10 | -1.20 | [ABCC8_R1379L_gof.html](results/reports/ABCC8_R1379L_gof.html) |
| `ABCC8` (1,581) | `R1214W` | LOF | congenital hyperinsulinism (pos >1,022 aa) | 0.945 | **0.057** | 0.102 | +2.72 | -6.05 | [ABCC8_R1214W_lof.html](results/reports/ABCC8_R1214W_lof.html) |

## quickstart

install in editable mode (python >= 3.10) and inspect the trained production manifest (`artifacts/models/` uses zero-pickle portable CatBoost, pure-json LightGBM, numpy linear transforms, and 5-fold PyTorch 3d checkpoints so inference works across macOS arm64, Linux, and Windows without OpenMP runtime conflicts):

```bash
uv pip install -e .
signfold info
```

predict a variant and generate an interactive 3dmol.js 3d biophysical report (auto-fetches UniProt sequence, AlphaFold2 v6 PDB, ThermoMPNN, and ESM-2 650M into `~/.cache/signfold`):

```bash
signfold predict --gene KCNJ11 --variant R50P --alpha 0.10 --html kcnj11_r50p.html
signfold predict --gene ABCC8 --variant R1379L --alpha 0.10 --html abcc8_r1379l.html
```

run the test suite (including strict SO(3) rotation + translation SE(3) invariance, gene-shortcut rejection, mondrian conformal coverage, and real checkpoint inference):

```bash
pytest -v tests/test_signfold.py
```

## repository layout

- `src/signfold/`: installable python package (`biophysics.py`, `graph_features.py`, `models.py`, `conformal.py`, `metrics.py`, `predictor.py`, `report.py`, `cli.py`).
- `scripts/colab/`: end-to-end reproducible data assembly, 3d biophysics, ThermoMPNN/ProteinMPNN, ESM-2 AlloPerturb-3D, GBDT/pairwise training, 3d neural training, and convex bayes calibration scripts (`01` through `08`).
- `scripts/generate_figures.py`: regenerates all four publication figures under `results/figures/`.
- `artifacts/models/`: trained v2.1 production manifest (`manifest.json`), 5-fold `SignFoldNet` checkpoints, and zero-pickle portable tree/linear models.
- `results/`: full benchmark json reports, clinical live verification json, 4 publication figures, and 8 standalone 3dmol.js HTML reports.
- `tests/test_signfold.py`: 9 automated mathematical invariant, conformal, and checkpoint inference tests.

## honest limitations

- **monomeric structures miss multi-chain interfaces**: single-chain AlphaFold2 monomers cannot directly see obligate homodimer, ligand, or dna-binding interfaces, which explains weaker within-gene separation in multi-subunit or dimer-driven genes such as `FGFR2` (`0.3492`), `STAT1` (`0.4000`), `FN1` (`0.1429`), and `MAPK1` DMS (`0.4086`).
- **distribution shift under conformal calibration**: mondrian conformal guarantees hold tightly on exchangeable unseen GLOF genes (`0.948 / 0.895 / 0.847 / 0.794` vs targets `0.95 / 0.90 / 0.85 / 0.80`), while external HGMD unseen-152 genes show a ~7 to 12 point coverage gap (`0.830` at `alpha = 0.05`) due to clinical curation and class-prior shift.
- **interpreting `p_gof_within_gene` vs `p_gof_full`**: in known dual-mechanism genes with a skewed GOF prior (like `KCNJ11`), the full bayes posterior can remain elevated even for a destabilizing LOF variant (`P254L`: `p_gof_full = 0.205` vs `p_gof_wg = 0.056`); clinicians analyzing a known bidirectional gene should rank variants with `p_gof_within_gene` alongside the biophysical diagnostics.
