# data sources

the [bundled tables](../data/shareable/) include the rows used to check the published scores. the [checksum manifest](../data/shareable/SHA256_MANIFEST.json) covers these tables and the [model files](../artifacts/models/). the software license applies to the code. the table below lists the sources and licenses recorded for the data.

| file | contents | source | license |
| --- | --- | --- | --- |
| [training labels](../data/shareable/glof_training_cc_by_4.parquet) | 112,399 variants in 2,809 genes before filtering | [glof](https://huggingface.co/datasets/victormaricato/glof) | CC-BY-4.0 |
| [clinical scores](../data/shareable/unseen_clinical_401_predictions_cc_by.parquet) | 1,475 variants in 401 genes | [premode](https://huggingface.co/gzhong/PreMode), [gerasimavicius et al.](https://doi.org/10.1038/s41467-022-31686-6) | CC-BY-4.0 |
| [experimental scores](../data/shareable/uniprot_fresh_mutagenesis_cc_by_4.parquet) | 2,714 variants in 1,193 genes | [uniprot](https://www.uniprot.org/), [logofunc](https://zenodo.org/records/13835271) | CC-BY-4.0 |
| [oncology records](../data/shareable/civic_fresh_oncology_cc0.parquet) | 59 variants in 17 genes, including 39 held-out variants | [civic](https://civicdb.org/) | CC0-1.0 for civic records |
| [assay list](../data/shareable/proteingym_fresh_dms_manifest_mit.parquet) | 14 assays in 13 genes | [proteingym v1.3](https://proteingym.org/) | MIT |
| [assay scores](../data/shareable/proteingym_fresh_dms_preds_mit.parquet) | 50,540 rows from those assays | [proteingym](https://proteingym.org/), [logofunc](https://zenodo.org/records/13835271) | MIT, CC-BY-4.0 |
| [checkpoint sample](../data/shareable/unseen_open_feature_parity_sample.parquet) | 100 clinical examples with input features | [premode](https://huggingface.co/gzhong/PreMode), [alphafold](https://alphafold.ebi.ac.uk/), [uniprot](https://www.uniprot.org/), [gnomad](https://gnomad.broadinstitute.org/) | CC-BY-4.0 |
| [gene constraint](../artifacts/models/gnomad_v4_lookup.parquet) | population statistics by gene | [gnomad v4.1](https://gnomad.broadinstitute.org/) | ODC-By / CC0 |

## reading the prediction tables

`y_dir` is the recorded direction, with 1 for gain and 0 for loss. `ship_full`, `ship_site` and `ship_wg` contain the full, site and within-gene scores. `ship_path` estimates pathogenicity separately. a missing competitor score means that method did not cover the row.

the clinical cohort excludes training genes and keeps one row per protein substitution. the uniprot cohort also excludes genes in the earlier clinical benchmarks. uniprot annotations used as model inputs exclude disease, variant and mutagenesis fields.

the [dataset builder](../scripts/build_shareable_datasets.py) records how the tables were assembled. the [baseline script](../scripts/fetch_competitor_baselines.py) uses [logofunc predictions](https://zenodo.org/records/13835271) and the [jennie benchmarks](https://github.com/victormaricato/jennie-paper/tree/main/results). the full external archives are not bundled.

[benchmark definitions](BENCHMARKS.md) · [reproduction guide](../scripts/README.md)
