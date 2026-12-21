# signfold

signfold is a 3d biophysical missense variant predictor and gene-level evaluation suite built to separate gain-of-function (GOF) from loss-of-function (LOF) and neutral variants using AlphaFold2 structure, ThermoMPNN stability, masked-self ProteinMPNN inverse folding, elastic-network dynamics, and full-length ESM-2 perturbations, with mondrian conformal risk control.

## independent gene-level audit verdict

an independent head-to-head benchmark ([independent_benchmark_audit.json](results/independent_audit/independent_benchmark_audit.json), run by [09_independent_benchmark_vs_jennie_and_mpnn.py](scripts/colab/09_independent_benchmark_vs_jennie_and_mpnn.py)) compared frozen signfold v2.1 against the official published JENNIE classifier (`victormaricato/glof-lof-gof-classifier/glof_clf.pkl`, using wild-type plus mutant ESM-2 650M embeddings) and zero-shot ProteinMPNN (`mpnn_ctx_llr`) on external Gerasimavicius HGMD and ProteinGym v1.3 wet-lab DMS data using strict gene-level statistical tests (5,000-draw whole-gene clustered bootstrap and paired gene-level wilcoxon signed-rank tests):

1. **unseen-gene pathogenicity (genuine improvement):** across 139 completely unseen HGMD genes (2,493 variants: 408 pathogenic, 2,085 neutral), `SignFold_Path` scores `0.7690` auroc (`0.4402` auprc), significantly beating actual JENNIE (`0.6019`, `delta = +0.1672`, gene-cluster `p = 0.0004`), zero-shot ProteinMPNN (`0.6615`, `p = 0.0002`), ESM-2 LLR (`0.7227`, `p = 0.0002`), and AlphaMissense (`0.7420`, `p = 0.0204`). the gain holds on `pos <= 1020` where JENNIE is untruncated (`0.7694` vs `0.6076`, `p = 0.0012`; vs AlphaMissense `0.7383`, `p = 0.0044`). signfold also leads all 5 aligned wet-lab DMS pathogenicity assays (`PTEN 0.917`, `SRC 0.907`, `KCNE1 0.835`, unseen `VKORC1 0.754`, `MAPK1 0.609`).
2. **within-gene GOF vs LOF direction (beats actual JENNIE, does not decisively beat simple zero-shot 3d/sequence baselines):**
   - **vs actual JENNIE:** even with mutant sequences, actual JENNIE sits near chance within bidirectional HGMD genes (`0.4615` across 49 non-GLOF-variant bidirectional genes; `0.4692` on 45 genes with `pos <= 1020`). `SignFold_WithinGene` reaches `0.6360` (`delta = +0.1745`, wilcoxon `p = 0.0065`, demeaned `p = 0.0003`) and `0.6759` on `pos <= 1020` (`delta = +0.2067`, wilcoxon `p = 0.0055`).
   - **vs zero-shot ProteinMPNN and ESM-2 LLR:** on those same 49 strictly non-GLOF HGMD genes, `SignFold_WithinGene` (`0.6360`) does not significantly beat zero-shot ProteinMPNN (`0.5678`, `delta = +0.0682`, wilcoxon `p = 0.174`; demeaned `0.6300` vs `0.5920`, `p = 0.025`) and ties zero-shot ESM-2 LLR (`0.6364`, wilcoxon `p = 0.658`). on GLOF 5-fold gene-disjoint OOF (81 aligned bidirectional genes), `SignFold_WithinGene` (`0.6470`) is statistically indistinguishable from zero-shot ProteinMPNN alone (`0.6496`, wilcoxon `p = 0.591`) and AF2 pLDDT (`0.6430`, `p = 0.721`). on all 69 HGMD bidirectional genes (which include training-gene variants) and the 20 high-count (`>=3` per class) genes, `SignFold_WithinGene` reaches `0.6642` / `0.6754` vs ProteinMPNN `0.6087` / `0.5993` (`p = 0.033` / `0.0033`).
3. **cross-gene unseen-gene GOF vs LOF direction (no improvement established):** across 143 completely unseen HGMD genes (422 variants: 47 GOF, 375 LOF), `SignFold_Full` scores `0.6192` auroc (`0.5438` on `pos <= 1020`), trailing actual JENNIE (`0.6742`, `delta = -0.0551`, gene-cluster `p = 0.675`; `pos <= 1020`: `0.6115`, `p = 0.659`) and statistically tied with zero-shot ProteinMPNN (`0.6041`, `delta = +0.0151`, `p = 0.845`). on GLOF OOF, resampling whole genes yields `p = 0.413` against our earlier WT-mean proxy (`0.7585` vs `0.7392`), and actual JENNIE's published GLOF 5-fold gene-disjoint CV already reports `0.7409` pooled (`0.7586 +/- 0.0741` fold mean).
4. **wet-lab DMS extreme-activity direction (5 aligned assays):** `SignFold_WithinGene` beats actual JENNIE on 4/5 assays (`PTEN 0.940 vs 0.572`, unseen `VKORC1 0.715 vs 0.456`, `KCNE1 0.616 vs 0.510`, `SRC 0.660 vs 0.621`; `MAPK1 0.410 vs 0.518`), beats ProteinMPNN slightly on 3/5, and trails zero-shot `ESM-2 LLR` on 4/5 (`KCNE1 0.916`, `SRC 0.912`, `VKORC1 0.820`, `MAPK1 0.500`; `PTEN 0.922`).

**bottom line:** signfold's current evidence establishes a genuine, gene-level significant gain in unseen-gene pathogenicity over JENNIE, ProteinMPNN, ESM-2, and AlphaMissense, and a genuine within-gene direction gain over actual JENNIE. it does **not** establish a reliable GOF vs LOF direction predictor superior to actual JENNIE across unseen genes or consistently superior to single zero-shot 3d/sequence baselines (ProteinMPNN, ESM-2 LLR) inside genes.

## independent benchmark summary tables

### 1. external HGMD unseen genes (100% absent from all 2,809 GLOF genes)

| model | direction auroc, 143 unseen genes (n=422) | direction auroc, `pos <= 1020` (n=412) | pathogenicity auroc, 139 unseen genes (n=2,493) | pathogenicity auroc, `pos <= 1020` (n=2,445) |
| --- | ---: | ---: | ---: | ---: |
| Actual JENNIE (`glof_clf.pkl`) | **0.6742** | **0.6115** | 0.6019 | 0.6076 |
| ProteinMPNN `ctx LLR` (0-shot) | 0.6041 | 0.5939 | 0.6615 | 0.6633 |
| ThermoMPNN `-ddG` (0-shot) | 0.5658 | 0.5563 | 0.6408 | 0.6416 |
| ESM-2 `LLR` (0-shot) | 0.5987 | 0.5731 | 0.7227 | 0.7242 |
| AlphaMissense (published) | 0.4546 | 0.4332 | 0.7420 | 0.7383 |
| SignFold Within-Gene (frozen v2.1) | 0.6005 | 0.5516 | **0.7690** | **0.7694** |
| SignFold Full Bayes (frozen v2.1) | 0.6192 | 0.5438 | **0.7690** | **0.7694** |

### 2. external HGMD within-gene bidirectional separation (mean per-gene auroc / demeaned auroc)

| model | 49 non-GLOF-var bidir genes (all pos) | 45 non-GLOF-var bidir genes (`pos <= 1020`) | 69 all HGMD bidir genes | 20 HGMD bidir genes (`>=3` per class) | 7 unseen HGMD bidir genes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Actual JENNIE (`glof_clf.pkl`) | 0.4615 / 0.4888 | 0.4692 / 0.5199 | 0.5413 / 0.5609 | 0.5595 / 0.5711 | 0.3244 / 0.4774 |
| AlphaMissense | 0.4880 / 0.4669 | 0.4881 / 0.4657 | 0.4577 / 0.4549 | 0.4732 / 0.4523 | 0.5000 / 0.5903 |
| AF2 `-pLDDT` (0-shot) | 0.5332 / 0.5412 | 0.5266 / 0.5390 | 0.5807 / 0.5436 | 0.5165 / 0.5385 | 0.3333 / 0.4115 |
| ProteinMPNN `ctx LLR` (0-shot) | 0.5678 / 0.5920 | 0.6069 / 0.6104 | 0.6087 / 0.5776 | 0.5993 / 0.6123 | 0.4286 / 0.4861 |
| ESM-2 `LLR` (0-shot) | **0.6364** / 0.5815 | 0.6384 / 0.5895 | 0.5748 / 0.5634 | 0.5899 / 0.5874 | 0.6845 / 0.6007 |
| **SignFold Within-Gene** | 0.6360 / **0.6300** | **0.6759** / **0.6489** | **0.6642** / **0.6176** | **0.6754** / **0.6536** | 0.5952 / 0.5625 |
| **SignFold Site** | 0.6316 / 0.6128 | 0.6741 / 0.6295 | 0.6614 / 0.6026 | 0.6762 / 0.6356 | **0.7143** / **0.6354** |

### 3. experimental wet-lab proteingym v1.3 DMS (5 aligned assays, top 10% vs bottom 15% direction / binary pathogenicity)

| gene (unseen in GLOF?) | JENNIE dir / path | ProteinMPNN dir / path | ESM-2 LLR dir / path | SignFold-WG dir / SignFold path |
| --- | ---: | ---: | ---: | ---: |
| `VKORC1` (yes, unseen) | 0.456 / 0.510 | 0.623 / 0.595 | **0.820** / 0.744 | 0.715 / **0.754** |
| `PTEN` (no) | 0.572 / 0.665 | 0.878 / 0.802 | 0.922 / 0.873 | **0.940** / **0.917** |
| `KCNE1` (no) | 0.510 / 0.663 | 0.623 / 0.566 | **0.916** / 0.826 | 0.616 / **0.835** |
| `SRC` (no) | 0.621 / 0.474 | 0.656 / 0.683 | **0.912** / 0.906 | 0.660 / **0.907** |
| `MAPK1` (no) | **0.518** / 0.521 | 0.456 / 0.492 | 0.500 / 0.571 | 0.410 / **0.609** |

## quickstart

install in editable mode (python >= 3.10) and inspect the trained production manifest (`artifacts/models/` uses zero-pickle portable CatBoost, pure-json LightGBM, numpy transforms, and 5-fold PyTorch checkpoints):

```bash
uv pip install -e .
signfold info
signfold predict --gene KCNJ11 --variant R50P --alpha 0.10 --html kcnj11_r50p.html
pytest -v tests/test_signfold.py
```

## repository layout

- `src/signfold/`: installable python package (`biophysics.py`, `graph_features.py`, `models.py`, `conformal.py`, `metrics.py` with gene-clustered statistical tests, `predictor.py`, `report.py`, `cli.py`).
- `scripts/colab/`: reproducible training and evaluation scripts (`01` through `09_independent_benchmark_vs_jennie_and_mpnn.py`).
- `results/independent_audit/`: independent benchmark json report (`independent_benchmark_audit.json`) and local per-variant prediction parquets.
- `results/`: GLOF CV json reports, 4 figures, and 8 standalone 3dmol.js HTML reports.
- `tests/test_signfold.py`: 10 automated invariant, statistical, conformal, and checkpoint inference tests.
