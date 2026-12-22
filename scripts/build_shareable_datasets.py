"""package clean, openly licensed shareable benchmark datasets and sha-256 checksum manifest.

assembles strictly open-license, redistributable benchmark tables under data/shareable/:
  1. glof_training_cc_by_4.parquet (cc-by-4.0, victormaricato/glof, 112,399 variants / 2,809 genes)
  2. uniprot_fresh_mutagenesis_cc_by_4.parquet (cc-by-4.0, uniprotkb ft_mutagen, 2,714 variants / 1,193 strictly unseen genes + official logofunc/jennie/signfold scores)
  3. civic_fresh_oncology_cc0.parquet (cc0-1.0 public domain, civic functional evidence, 59 variants / 39 novel zero-overlap)
  4. proteingym_fresh_dms_manifest_mit.parquet (mit, 14 untouched proteingym v1.3 human assays manifest)
  5. proteingym_fresh_dms_preds_mit.parquet (mit, 50,540 variants across 14 fresh proteingym dms assays + card11 paired wet-lab)
  6. unseen_clinical_401_predictions_cc_by.parquet (cc-by open summary predictions for independent 401-gene & selective-precision verification)
  7. unseen_open_feature_parity_sample.parquet (100 non-itan open-cohort rows with full 234 features for live checkpoint parity verification in ci)
  8. SHA256_MANIFEST.json covering all bundled zero-pickle model artifacts and shareable datasets.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from signfold.verify import generate_checksum_manifest

SHARE = ROOT / "data" / "shareable"
SHARE.mkdir(parents=True, exist_ok=True)


def main() -> None:
    # 1. glof training dataset (cc-by-4.0)
    glof_src = ROOT / "data" / "raw" / "glof_dataset.parquet"
    if glof_src.exists():
        shutil.copy2(glof_src, SHARE / "glof_training_cc_by_4.parquet")

    # 2. fresh 1,193 unseen uniprot mutagenesis benchmark (cc-by-4.0 + cc-by-4.0 logofunc scores)
    up_v5 = ROOT / "results" / "v5_novelty_utility" / "fresh_uniprot_with_logofunc.parquet"
    up_v4 = ROOT / "results" / "v4_audit" / "v4_fresh_preds_uniprot_mutagen.parquet"
    up_src = up_v5 if up_v5.exists() else up_v4
    if up_src.exists():
        pd.read_parquet(up_src).to_parquet(SHARE / "uniprot_fresh_mutagenesis_cc_by_4.parquet", index=False)

    # 3. fresh civic clinical oncology functional evidence (cc0 public domain)
    civ_v5 = ROOT / "results" / "v5_novelty_utility" / "fresh_civic_with_logofunc.parquet"
    civ_v4 = ROOT / "results" / "v4_audit" / "v4_fresh_preds_civic.parquet"
    civ_src = civ_v5 if civ_v5.exists() else civ_v4
    if civ_src.exists():
        pd.read_parquet(civ_src).to_parquet(SHARE / "civic_fresh_oncology_cc0.parquet", index=False)

    # 4 & 5. 14 untouched proteingym human dms manifest & predictions (mit + cc-by-4.0 logofunc matched scores)
    pg_m = ROOT / "results" / "v4_audit" / "fresh_proteingym_manifest.parquet"
    pg_p = ROOT / "results" / "v4_audit" / "v4_fresh_preds_dms.parquet"
    lf_p = ROOT / "data" / "external_baselines" / "official_logofunc_fetched.parquet"
    if pg_m.exists():
        shutil.copy2(pg_m, SHARE / "proteingym_fresh_dms_manifest_mit.parquet")
    if pg_p.exists():
        dms_df = pd.read_parquet(pg_p)
        dms_df["pos"] = dms_df["pos"].astype(int)
        if lf_p.exists() and "logofunc_dir" not in dms_df.columns:
            lf_df = pd.read_parquet(lf_p)[["gene", "ref_aa", "pos", "alt_aa", "logofunc_dir"]].drop_duplicates(
                subset=["gene", "ref_aa", "pos", "alt_aa"]
            )
            lf_df["pos"] = lf_df["pos"].astype(int)
            dms_df = dms_df.merge(lf_df, on=["gene", "ref_aa", "pos", "alt_aa"], how="left")
        dms_df.to_parquet(SHARE / "proteingym_fresh_dms_preds_mit.parquet", index=False)

    # 6. compact 401 unseen clinical prediction table for independent metric & selective-precision verification
    pm_p = ROOT / "results" / "v4_audit" / "v4_shipped_preds_premode.parquet"
    hg_p = ROOT / "results" / "v4_audit" / "v4_shipped_preds_hgmd_dir.parquet"
    if pm_p.exists() and hg_p.exists():
        pm = pd.read_parquet(pm_p)
        hg = pd.read_parquet(hg_p)
        cols_keep = [
            "gene", "uniprot_id", "ref_aa", "pos", "alt_aa", "y_dir",
            "ddg_pred", "mpnn_ctx_llr", "saprot_llr", "esm2_wt_llr", "plddt", "rsa",
            "jennie_dir", "ship_path", "ship_wg", "ship_site", "ship_full_nogn", "ship_full",
        ]
        p_sub = pm[~pm["in_glof_gene"]][cols_keep + ["data_source", "logofunc_dir"]].copy()
        h_sub = hg[~hg["in_glof_gene"]][cols_keep].copy()
        h_sub["data_source"] = "Gerasimavicius_NatComm2022"
        h_sub["logofunc_dir"] = float("nan")
        # canonical deduplication order matching v4_01_benchmark_shipped_on_401_and_clinical.py
        c401 = pd.concat([h_sub, p_sub], ignore_index=True)
        c401["pos"] = c401["pos"].astype(int)
        c401 = c401.drop_duplicates(subset=["uniprot_id", "ref_aa", "pos", "alt_aa"], keep="first").reset_index(drop=True)
        c401.to_parquet(SHARE / "unseen_clinical_401_predictions_cc_by.parquet", index=False)

        # 7. 100 strictly open non-itan rows with full 234 features for live checkpoint parity check in ci
        manifest_m = json.loads((ROOT / "artifacts" / "models" / "manifest.json").read_text())
        feat_cols = manifest_m["site_cols"] + manifest_m["prot_cols"] + manifest_m["gnomad_cols"]
        open_sub = pm[(~pm["in_glof_gene"]) & (~pm["data_source"].str.contains("Itan", na=False))].head(100).copy()
        keep_parity = [
            "gene", "uniprot_id", "ref_aa", "pos", "alt_aa", "y_dir", "data_source",
            "ship_path", "ship_wg", "ship_site", "ship_full_nogn", "ship_full",
        ] + [c for c in feat_cols if c in open_sub.columns]
        open_sub[keep_parity].to_parquet(SHARE / "unseen_open_feature_parity_sample.parquet", index=False)

    # 8. generate deterministic sha-256 manifest covering all bundled models + shareable datasets
    # remove old manifest first so it doesn't hash itself
    m_out = SHARE / "SHA256_MANIFEST.json"
    if m_out.exists():
        m_out.unlink()
    manifest = generate_checksum_manifest(ROOT)
    m_out.write_text(json.dumps(manifest, indent=2))
    print(f"packaged shareable datasets and wrote SHA256_MANIFEST.json ({manifest['n_files']} files)")


if __name__ == "__main__":
    main()
