# signfold shareable datasets and license catalog

every model training dataset, evaluation benchmark, and external competitor score used by signfold comes from public scientific sources. open-license datasets are bundled directly in `data/shareable/` with sha-256 checksums in `data/shareable/SHA256_MANIFEST.json`, while large third-party prediction archives are queried reproducibly by script.

## 1. bundled shareable datasets (`data/shareable/`)

| file | contents | n variants / genes | license | upstream source |
| --- | --- | --- | --- | --- |
| `glof_training_cc_by_4.parquet` | expert-curated clinical training set (GOF, LOF, Neutral) | 112,399 / 2,809 | CC-BY-4.0 | [victormaricato/glof](https://huggingface.co/datasets/victormaricato/glof) (Maricato et al., 2026) |
| `uniprot_fresh_mutagenesis_cc_by_4.parquet` | fresh experimental site-directed mutagenesis (`ft_mutagen`), strictly zero overlap with all 2,923 genes in GLOF, HGMD, and PreMode, with matched SignFold, Official LoGoFunc, JENNIE, ESM-2, ProteinMPNN, ThermoMPNN, and AF2 scores | 2,714 / 1,193 | CC-BY-4.0 | [UniProtKB](https://www.uniprot.org/) + [LoGoFunc Zenodo 13835271](https://zenodo.org/records/13835271) |
| `civic_fresh_oncology_cc0.parquet` | live clinical oncology GOF vs LOF functional evidence (39 zero-overlap novel missense variants across 12 genes; 59 total across 17 genes) | 59 / 17 | CC0-1.0 | [CIViC](https://civicdb.org/) |
| `proteingym_fresh_dms_manifest_mit.parquet` | manifest of 14 untouched human functional DMS assays (6 completely unseen genes + paired `CARD11` wet-lab GOF/LOF screens) | 14 assays / 13 genes | MIT | [ProteinGym v1.3](https://proteingym.org/) |
| `proteingym_fresh_dms_preds_mit.parquet` | per-variant scores across all 14 untouched human ProteinGym v1.3 DMS assays, including matched Official LoGoFunc (`logofunc_dir`, CC-BY-4.0) scores for standalone wet-lab assay evaluation | 50,540 / 13 | MIT + CC-BY-4.0 | [ProteinGym v1.3](https://proteingym.org/) + [LoGoFunc Zenodo 13835271](https://zenodo.org/records/13835271) |
| `unseen_clinical_401_predictions_cc_by.parquet` | deduplicated prediction summary across all 401 unseen clinical genes absent from GLOF training (PreMode CKB/Cancer/Heyne/Itan + Gerasimavicius *Nat Commun* 2022) | 1,475 / 401 | CC-BY-4.0 | [Gerasimavicius et al., 2022](https://doi.org/10.1038/s41467-022-31686-6), [PreMode](https://huggingface.co/gzhong/PreMode) |
| `unseen_open_feature_parity_sample.parquet` | 100 strictly open non-Itan unseen clinical variants with all 234 biophysical features for live checkpoint inference parity checks in CI | 100 / non-GLOF | CC-BY-4.0 | [PreMode](https://huggingface.co/gzhong/PreMode) + open AF2/UniProt/gnomAD features |
| `artifacts/models/gnomad_v4_lookup.parquet` | unsupervised human population constraint summary per gene (gnomAD v4.1) | ~18,000 genes | ODC-By / CC0 | [gnomAD v4.1](https://gnomad.broadinstitute.org/) |

## 2. third-party competitor archives fetched by script (`scripts/fetch_competitor_baselines.py`)

because full genome-wide and multi-model parquet archives are large (`3.66 GB` for LoGoFunc genome-wide GRCh38 predictions), `scripts/fetch_competitor_baselines.py` fetches only the exact needed variants on demand via pure-python tabix + BGZF HTTP range requests:

- **Official LoGoFunc genome-wide predictions (CC-BY-4.0):** [Zenodo 13835271](https://zenodo.org/records/13835271) (`LoGoFuncVotingEnsemble_metadata_preds_final.csv.gz` + `.tbi`).
- **Frontier foundation model benchmarks (MIT / CC-BY-4.0):** [victormaricato/jennie-paper](https://github.com/victormaricato/jennie-paper/tree/main/results) (`ESM-3 1.4B`, `ESM-IF1`, `Evo2`, `ESM-1v 650M`, `AlphaMissense`, and `Actual JENNIE`).
- **Wild-type 3D structures and physical annotations:** [AlphaFold Protein Structure Database](https://alphafold.ebi.ac.uk/) (CC-BY-4.0) and [UniProtKB REST](https://rest.uniprot.org/) (CC-BY-4.0, strictly excluding `ft_mutagen`, `ft_variant`, and all disease fields during feature extraction).

## 3. strict zero-leakage policy

1. **model training:** signfold v3.1/v3.2 was trained strictly on open CC-BY-4.0 GLOF data (`2,809` genes). zero variants or labels from HGMD, PreMode (CKB/Cancer/Heyne/Itan), UniProtKB `ft_mutagen`, CIViC, or ProteinGym DMS ever entered training or calibration.
2. **feature leakage prevention:** wild-type UniProt physical queries (`fetch_uniprot_physical_sites`) request only wild-type structural/domain/active/binding/PTM coordinates and strictly exclude `ft_mutagen`, `ft_variant`, and clinical disease comments.
3. **competitor training-set overlap transparency:** Official LoGoFunc was trained on HGMD/Itan genes. all head-to-head evaluations against Official LoGoFunc explicitly report strictly non-Itan and strictly unseen-by-both-SignFold-and-LoGoFunc subsets alongside pooled results.
