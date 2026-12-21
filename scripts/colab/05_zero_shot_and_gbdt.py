"""zero-shot biophysical verification, jennie baseline audit, and factorized biophysical gbdt.

builds the unified feature tables with orthogonal fold-vs-function residuals,
audits all 7 published foundation models + jennie on both unseen-gene and
within-gene bidirectional axes, verifies the zero-shot fold-vs-function residual,
and trains strictly factorized gene-invariant site + isolated gene-prior +
pathogenicity gbdt models under both gene-disjoint and family-disjoint 5-fold cv.
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.special import expit, logit
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

for cand in ["/content/project/src", str(Path(__file__).resolve().parents[2] / "src")]:
    if os.path.isdir(cand) and cand not in sys.path:
        sys.path.insert(0, cand)

from signfold.metrics import (
    bootstrap_auc_ci,
    evaluate_within_gene_bidirectional,
    expected_calibration_error,
    paired_bootstrap_auc_diff,
    safe_auc,
    safe_auprc,
)

WORK = Path("/content/work")
DATA = WORK / "data"
FEAT_DIR = WORK / "features"
EMB_DIR = FEAT_DIR / "esm2_emb"
JENNIE_DIR = DATA / "jennie_baselines"
OUT_DIR = WORK / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def add_orthogonal_biophysical_residuals(df: pd.DataFrame) -> pd.DataFrame:
    """construct physics-derived orthogonal fold-vs-function disentanglement features.

    positive values indicate high evolutionary/functional constraint or distal
    allosteric perturbation paired with preserved thermodynamic folding stability
    (the hallmark biophysical signature of gain-of-function variants).
    """
    df = df.copy()
    # evolutionary constraint (higher = more forbidden by evolution)
    evol_var = -df["esm2_wt_llr"].to_numpy(dtype=np.float32)
    evol_var_z = -df["esm2_llr_z_prot"].to_numpy(dtype=np.float32)
    evol_site_z = -df["esm2_site_mean_z"].to_numpy(dtype=np.float32)

    # structural folding destabilization (higher = more unfolding)
    ddg_v = df["ddg_pred"].to_numpy(dtype=np.float32)
    ddg_z = df["ddg_z_prot"].to_numpy(dtype=np.float32)
    ddg_site_z = df["ddg_site_mean_z"].to_numpy(dtype=np.float32)
    mpnn_destab_z = -df["mpnn_ctx_llr_z_prot"].to_numpy(dtype=np.float32)

    # orthogonal fold-vs-function residuals (pure within-protein scales!)
    df["resid_evol_minus_ddg_z"] = evol_var_z - ddg_z
    df["resid_site_evol_minus_stab_z"] = evol_site_z - ddg_site_z
    df["resid_evol_minus_mpnn_z"] = evol_var_z - mpnn_destab_z
    df["resid_evol_minus_burial_z"] = evol_site_z - df["cn8_z"].to_numpy(dtype=np.float32)
    df["resid_evol_plus_rsa_z"] = evol_site_z + df["rsa_z"].to_numpy(dtype=np.float32)
    df["resid_evol_minus_plddt_z"] = evol_site_z - df["plddt_z"].to_numpy(dtype=np.float32)

    # functional switch signature: strongly constrained evolutionarily while mildly affecting fold ddg
    mild_gate = np.exp(-0.5 * (np.maximum(ddg_v, 0.0) / 1.2) ** 2)
    df["resid_evol_x_mild_ddg"] = evol_var * mild_gate
    df["resid_evol_over_ddg"] = evol_var / (np.maximum(ddg_v, 0.0) + 1.0)

    # allosteric propagation vs folding collapse
    df["resid_allo_distal_minus_ddg"] = np.log1p(df["allo_dh_distal"].to_numpy(dtype=np.float32)) - 0.5 * ddg_z
    df["resid_kl_distal_minus_ddg"] = np.log1p(df["allo_kl_distal"].to_numpy(dtype=np.float32) * 100.0) - 0.5 * ddg_z
    df["resid_hinge_x_evol"] = df["gnm_hinge_strain_pct"].to_numpy(dtype=np.float32) * evol_var
    df["resid_prs_x_mild_ddg"] = df["gnm_prs_eff_pct"].to_numpy(dtype=np.float32) * mild_gate
    df["resid_pocket_x_evol"] = df["pocket_concavity_pct"].to_numpy(dtype=np.float32) * evol_var
    df["resid_betweenness_x_mild_ddg"] = df["graph_betweenness_pct"].to_numpy(dtype=np.float32) * mild_gate
    df["resid_surf_cys_x_evol"] = df["inter_surf_cys_change"].to_numpy(dtype=np.float32) * evol_var
    df["resid_charge_rev_x_mild"] = df["aa_charge_reversal"].to_numpy(dtype=np.float32) * mild_gate

    # pure within-gene standardized versions of alloperturb features (computed per uniprot_id)
    for col in ["allo_dh_site_norm", "allo_dh_3d8", "allo_dh_distal", "allo_prop_distal_vs_site", "allo_kl_3d8", "allo_kl_distal"]:
        vals = df[col].to_numpy(dtype=np.float64)
        g_med = df.groupby("uniprot_id")[col].transform("median").to_numpy(dtype=np.float64)
        g_std = df.groupby("uniprot_id")[col].transform("std").fillna(1.0).to_numpy(dtype=np.float64)
        g_std = np.where(g_std > 1e-6, g_std, 1.0)
        df[f"{col}_gz"] = np.clip((vals - g_med) / g_std, -6.0, 6.0).astype(np.float32)

    return df


def load_merged_dataset(base_path: Path, name: str) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """join aligned variant table with struct3d, stab, esm2_allo, and esm2 vectors."""
    base = pd.read_parquet(base_path).copy()
    base["row_idx"] = base.index.to_numpy(dtype=np.int64)

    f3d = pd.read_parquet(FEAT_DIR / f"struct3d_{name}.parquet")
    fstab = pd.read_parquet(FEAT_DIR / f"stab_{name}.parquet")
    fesm = pd.read_parquet(FEAT_DIR / f"esm2_allo_{name}.parquet")

    df = base.merge(f3d, on="row_idx", how="inner")
    df = df.merge(fstab, on="row_idx", how="inner")
    df = df.merge(fesm, on="row_idx", how="inner")
    df = add_orthogonal_biophysical_residuals(df)
    df = df.reset_index(drop=True)

    # align esm2 1280-d vectors onto the merged dataframe row order
    v_npz = np.load(EMB_DIR / f"esm2_vecs_{name}.npz", allow_pickle=False)
    v_map = {int(r): i for i, r in enumerate(v_npz["row_idx"])}
    idx_vec = np.array([v_map[int(r)] for r in df["row_idx"]], dtype=np.int64)
    vecs = {
        "h_wt_site": v_npz["h_wt_site"][idx_vec],
        "dh_site": v_npz["dh_site"][idx_vec],
        "dh_3d": v_npz["dh_3d"][idx_vec],
    }

    # attach protein-mean esm2 embeddings (preload compressed arrays once outside loop!)
    p_npz = np.load(EMB_DIR / "protein_mean_esm2.npz", allow_pickle=False)
    p_map = {str(u): i for i, u in enumerate(p_npz["uids"])}
    p_mean_arr = p_npz["mean_emb"]
    p_std_arr = p_npz["std_emb"]
    p_mean = np.zeros((len(df), 1280), dtype=np.float16)
    p_std = np.zeros((len(df), 1280), dtype=np.float16)
    p_idxs = np.array([p_map.get(str(u), -1) for u in df["uniprot_id"]], dtype=np.int64)
    valid_p = p_idxs >= 0
    p_mean[valid_p] = p_mean_arr[p_idxs[valid_p]]
    p_std[valid_p] = p_std_arr[p_idxs[valid_p]]
    vecs["h_prot_mean"] = p_mean
    vecs["h_prot_std"] = p_std

    print(f"loaded merged {name}: {len(df):,} variants, {df.shape[1]} tabular cols", flush=True)
    return df, vecs


def split_feature_columns(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """strictly partition tabular features into pure gene-invariant site features vs gene summaries."""
    meta_cols = {
        "row_idx", "VARIANTKEY", "LABEL", "ENSG", "GENE_SYMBOL", "AA_POSITION",
        "PROTEIN_REF", "PROTEIN_ALT", "uniprot_id", "seq_len", "seq_match",
        "family_cluster", "has_pdb", "is_bidir_gene", "y", "fold_gene", "fold_family",
        "Gene", "Uniprot_id", "Uniprot_variant", "am_score", "in_glof_gene",
        "in_glof_family", "in_glof_variant", "assay", "gene_symbol", "dms_score", "dms_bin",
    }
    gene_cols = []
    site_cols = []
    for c in df.columns:
        if c in meta_cols:
            continue
        if not np.issubdtype(df[c].dtype, np.number):
            continue
        # strictly isolate any protein-level summary or length feature into gene_cols!
        if c.startswith("prot_") or c == "protein_len":
            gene_cols.append(c)
        else:
            site_cols.append(c)
    return site_cols, gene_cols


def audit_published_baselines(glof: pd.DataFrame, gera: pd.DataFrame) -> Dict[str, dict]:
    """evaluate all 7 published jennie foundation models on glof overall + within-gene bidirectional."""
    print("\n=== [1] AUDITING PUBLISHED ZERO-SHOT FOUNDATION MODELS ON GLOF ===", flush=True)
    results = {}

    def eval_series(name: str, path_score: np.ndarray, dir_score: np.ndarray, df_sub: pd.DataFrame):
        y_path = (df_sub["y"].to_numpy() != 0).astype(int)
        m_dir = df_sub["y"].to_numpy() != 0
        y_dir = (df_sub.loc[m_dir, "y"].to_numpy() == 2).astype(int)
        genes_dir = df_sub.loc[m_dir, "GENE_SYMBOL"].to_numpy()

        p_auc = safe_auc(y_path, path_score)
        d_auc = safe_auc(y_dir, dir_score[m_dir])
        d_auprc = safe_auprc(y_dir, dir_score[m_dir])
        wg = evaluate_within_gene_bidirectional(y_dir, dir_score[m_dir], genes_dir)
        # also check inverted sign (since lof has stronger conservation/stability loss!)
        wg_inv = evaluate_within_gene_bidirectional(y_dir, -dir_score[m_dir], genes_dir)
        results[name] = {
            "path_auroc": round(p_auc, 4),
            "dir_auroc_raw": round(d_auc, 4),
            "dir_auroc_oriented": round(max(d_auc, 1.0 - d_auc), 4) if not np.isnan(d_auc) else float("nan"),
            "dir_auprc": round(d_auprc, 4),
            "within_gene_mean_raw": wg["mean_per_gene_auroc"],
            "within_gene_mean_oriented": max(wg["mean_per_gene_auroc"], wg_inv["mean_per_gene_auroc"]),
            "within_gene_demeaned_oriented": max(wg["within_gene_demeaned_auroc"], wg_inv["within_gene_demeaned_auroc"]),
            "n_eval": int((~np.isnan(dir_score[m_dir])).sum()),
        }
        print(
            f"  {name:34s} | path={results[name]['path_auroc']:.4f} | "
            f"dir={results[name]['dir_auroc_raw']:.4f} (orient {results[name]['dir_auroc_oriented']:.4f}) | "
            f"within-gene={results[name]['within_gene_mean_oriented']:.4f} (dm {results[name]['within_gene_demeaned_oriented']:.4f})",
            flush=True,
        )

    # join published foundation model parquets onto glof by VARIANTKEY
    vkey_col = "VARIANTKEY"
    base_keys = glof[[vkey_col, "y", "GENE_SYMBOL"]].copy()

    # 1. AlphaMissense
    am_path = JENNIE_DIR / "01_alphamissense_GLOF.parquet"
    if am_path.exists():
        am = pd.read_parquet(am_path)
        kc = [c for c in am.columns if "variant" in c.lower()][0]
        sc = [c for c in am.columns if "am_" in c.lower() or "score" in c.lower() or "patho" in c.lower()][0]
        m = base_keys.merge(am[[kc, sc]].drop_duplicates(kc), left_on=vkey_col, right_on=kc, how="left")
        s = m[sc].to_numpy(dtype=np.float64)
        eval_series("AlphaMissense (published)", s, s, glof)

    # 2. ESM-1v, ESM-2, ESM-3, ESM-IF1, Evo2, AF2 pLDDT from published parquets
    pub_specs = [
        ("ESM-1v LLR (published)", "02_esm_llr_esm1v_t33_650M_UR90S_1.parquet", True),
        ("ESM-2 LLR (published)", "02_esm_llr_esm2_t33_650M_UR50D.parquet", True),
        ("ESM-3 1.4B LLR (published)", "15_esm3_llr.parquet", True),
        ("ESM-IF1 LLR (published)", "16_esm_if_llr.parquet", True),
        ("Evo2-1B LLR (published)", "18_evo2_llr_GLOF.parquet", True),
        ("AF2 pLDDT (published)", "13_alphafold_features_GLOF.parquet", False),
    ]
    for label, fname, negate_for_path in pub_specs:
        fp = JENNIE_DIR / fname
        if not fp.exists():
            continue
        p = pd.read_parquet(fp)
        kc_cands = [c for c in p.columns if c.lower() in ("variantkey", "variant_key", "variant")]
        if not kc_cands:
            continue
        kc = kc_cands[0]
        # find score column
        sc_cands = [c for c in p.columns if any(k in c.lower() for k in ("llr", "plddt_at_pos", "score"))]
        if not sc_cands:
            continue
        sc = sc_cands[0]
        m = base_keys.merge(p[[kc, sc]].drop_duplicates(kc), left_on=vkey_col, right_on=kc, how="left")
        raw_s = m[sc].to_numpy(dtype=np.float64)
        path_s = -raw_s if negate_for_path else raw_s
        # direction convention: higher = GOF (remember LOF is more negative LLR / higher pLDDT, so +LLR / -pLDDT points toward GOF!)
        dir_s = raw_s if negate_for_path else -raw_s
        eval_series(label, path_s, dir_s, glof)

    # 3. OUR ZERO-SHOT BIOPHYSICAL SIGNALS (ZERO SUPERVISION!)
    print("\n=== [2] ZERO-SHOT BIOPHYSICAL HYPOTHESIS TEST (ZERO TRAINING!) ===", flush=True)
    eval_series("Zero-Shot: -ESM2 LLR (ours, 100% len)", -glof["esm2_wt_llr"].to_numpy(), glof["esm2_wt_llr"].to_numpy(), glof)
    eval_series("Zero-Shot: ThermoMPNN ddG (ours)", glof["ddg_pred"].to_numpy(), -glof["ddg_pred"].to_numpy(), glof)
    eval_series("Zero-Shot: ProteinMPNN ctx LLR (ours)", -glof["mpnn_ctx_llr"].to_numpy(), glof["mpnn_ctx_llr"].to_numpy(), glof)
    eval_series("Zero-Shot: RSA (exposure, ours)", -glof["rsa"].to_numpy(), glof["rsa"].to_numpy(), glof)
    eval_series("Zero-Shot: Fold-vs-Func Residual (ours!)", -glof["esm2_wt_llr"].to_numpy(), glof["resid_evol_minus_ddg_z"].to_numpy(), glof)
    eval_series("Zero-Shot: Site Fold-vs-Func Resid (ours!)", -glof["esm2_site_mean_llr"].to_numpy(), glof["resid_site_evol_minus_stab_z"].to_numpy(), glof)
    eval_series("Zero-Shot: Evol x Mild-ddG Switch (ours!)", -glof["esm2_wt_llr"].to_numpy(), glof["resid_evol_x_mild_ddg"].to_numpy(), glof)

    # also check zero-shot Fold-vs-Func residual on external Gerasimavicius unseen genes!
    m_gu = ~gera["in_glof_gene"].to_numpy()
    y_gu = (gera.loc[m_gu, "y"].to_numpy() == 2).astype(int)
    y_ga = (gera["y"].to_numpy() == 2).astype(int)
    print("\n  [External Gerasimavicius Zero-Shot Check]", flush=True)
    for name, col, sign in [
        ("AlphaMissense", "am_score", 1.0),
        ("ThermoMPNN -ddG", "ddg_pred", -1.0),
        ("ESM2 +LLR", "esm2_wt_llr", 1.0),
        ("Fold-vs-Func Residual (ours)", "resid_evol_minus_ddg_z", 1.0),
        ("Site Fold-vs-Func Resid (ours)", "resid_site_evol_minus_stab_z", 1.0),
        ("Evol x Mild-ddG Switch (ours)", "resid_evol_x_mild_ddg", 1.0),
    ]:
        s_all = sign * gera[col].to_numpy(dtype=np.float64)
        wg_g = evaluate_within_gene_bidirectional(y_ga, s_all, gera["Gene"].to_numpy())
        print(
            f"    {name:32s} | all={safe_auc(y_ga, s_all):.4f} | unseen152={safe_auc(y_gu, s_all[m_gu]):.4f} | "
            f"within-gene(76)={wg_g['mean_per_gene_auroc']:.4f}",
            flush=True,
        )

    return results


def build_gene_balanced_weights(genes: np.ndarray, y_dir: np.ndarray, bidir_boost: float = 2.0) -> np.ndarray:
    """inverse-sqrt gene-size weighting with extra weight on bidirectional genes.

    prevents mega-genes with 200+ lof variants from drowning out rare gof and
    dual-mechanism genes during training.
    """
    s = pd.Series(genes)
    counts = s.map(s.value_counts()).to_numpy(dtype=np.float64)
    w = 1.0 / np.sqrt(np.maximum(counts, 1.0))

    # boost bidirectional genes inside training fold
    df_tmp = pd.DataFrame({"g": genes, "y": y_dir})
    g_ncls = df_tmp.groupby("g")["y"].nunique()
    bidir_g = set(g_ncls[g_ncls >= 2].index)
    is_bi = np.isin(genes, list(bidir_g))
    w = np.where(is_bi, w * bidir_boost, w)

    # class balance between GOF (y=1) and LOF (y=0)
    w_pos = w[y_dir == 1].sum()
    w_neg = w[y_dir == 0].sum()
    if w_pos > 0 and w_neg > 0:
        w = np.where(y_dir == 1, w * (w_neg / w_pos), w)
    w = w / (w.mean() + 1e-8)
    return w.astype(np.float32)


def run_cv_suite(
    glof: pd.DataFrame,
    vecs_glof: Dict[str, np.ndarray],
    gera: pd.DataFrame,
    vecs_gera: Dict[str, np.ndarray],
    dms: pd.DataFrame | None,
    vecs_dms: Dict[str, np.ndarray] | None,
    fold_col: str = "fold_gene",
) -> Tuple[Dict[str, dict], pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """run strict 5-fold cv for jennie reproduction + signfold factorized gbdt suite."""
    print(f"\n=== [3] RUNNING STRICT 5-FOLD CV ({fold_col}) ===", flush=True)
    site_cols, gene_cols = split_feature_columns(glof)
    print(f"  features: {len(site_cols)} strictly gene-invariant site cols, {len(gene_cols)} isolated gene cols", flush=True)

    y_all = glof["y"].to_numpy(dtype=np.int32)
    y_path_all = (y_all != 0).astype(np.int32)
    m_path_all = y_all != 0
    y_dir_all = (y_all == 2).astype(np.int32)
    folds = glof[fold_col].to_numpy(dtype=np.int32)
    genes = glof["GENE_SYMBOL"].to_numpy()

    X_site_all = glof[site_cols].to_numpy(dtype=np.float32)
    X_gene_all = glof[gene_cols].to_numpy(dtype=np.float32)
    X_site_gera = gera[site_cols].to_numpy(dtype=np.float32)
    X_gene_gera = gera[gene_cols].to_numpy(dtype=np.float32)
    X_site_dms = dms[site_cols].to_numpy(dtype=np.float32) if dms is not None else None
    X_gene_dms = dms[gene_cols].to_numpy(dtype=np.float32) if dms is not None else None

    # oof containers
    oof = {
        "jennie_ref_dir": np.full(len(glof), np.nan),
        "jennie_ref_path": np.full(len(glof), np.nan),
        "gbdt_path": np.full(len(glof), np.nan),
        "gbdt_site_lgb": np.full(len(glof), np.nan),
        "gbdt_site_cat": np.full(len(glof), np.nan),
        "gbdt_site_ens": np.full(len(glof), np.nan),
        "gbdt_gene_prior": np.full(len(glof), np.nan),
        "gbdt_full_bayes": np.full(len(glof), np.nan),
    }
    gera_preds = {k: np.zeros(len(gera), dtype=np.float64) for k in oof}
    dms_preds = {k: np.zeros(len(dms), dtype=np.float64) for k in oof} if dms is not None else None

    # feature group indices for ablation checks inside fold_gene
    h_prot_g = vecs_glof["h_prot_mean"].astype(np.float32)
    h_prot_gera = vecs_gera["h_prot_mean"].astype(np.float32)
    h_prot_dms = vecs_dms["h_prot_mean"].astype(np.float32) if vecs_dms is not None else None

    dh_site_g = vecs_glof["dh_site"].astype(np.float32)
    dh_3d_g = vecs_glof["dh_3d"].astype(np.float32)
    h_wt_g = vecs_glof["h_wt_site"].astype(np.float32)

    dh_site_gera = vecs_gera["dh_site"].astype(np.float32)
    dh_3d_gera = vecs_gera["dh_3d"].astype(np.float32)
    h_wt_gera = vecs_gera["h_wt_site"].astype(np.float32)

    if vecs_dms is not None:
        dh_site_dms = vecs_dms["dh_site"].astype(np.float32)
        dh_3d_dms = vecs_dms["dh_3d"].astype(np.float32)
        h_wt_dms = vecs_dms["h_wt_site"].astype(np.float32)

    for f in range(5):
        tr = folds != f
        te = folds == f
        tr_dir = tr & m_path_all
        te_dir = te & m_path_all
        print(f"  [fold {f}] train={tr.sum():,} (path={tr_dir.sum():,}, gof={(y_all[tr]==2).sum():,}), test={te.sum():,} (gof={(y_all[te]==2).sum():,})", flush=True)

        # --- 0. Exact JENNIE Baseline Reproduction (ESM-2 WT protein-mean + 3-class GBDT) ---
        svd_j = TruncatedSVD(n_components=64, random_state=42 + f)
        Z_j_tr = svd_j.fit_transform(h_prot_g[tr])
        Z_j_te = svd_j.transform(h_prot_g[te])
        Z_j_ge = svd_j.transform(h_prot_gera)
        clf_j = lgb.LGBMClassifier(
            objective="multiclass", num_class=3, n_estimators=300, learning_rate=0.05,
            num_leaves=31, reg_lambda=1.0, random_state=42 + f, n_jobs=-1, verbose=-1,
        )
        clf_j.fit(Z_j_tr, y_all[tr])
        pj_te = clf_j.predict_proba(Z_j_te)
        oof["jennie_ref_path"][te] = 1.0 - pj_te[:, 0]
        oof["jennie_ref_dir"][te] = pj_te[:, 2] / np.maximum(pj_te[:, 1] + pj_te[:, 2], 1e-8)
        pj_ge = clf_j.predict_proba(Z_j_ge)
        gera_preds["jennie_ref_dir"] += (pj_ge[:, 2] / np.maximum(pj_ge[:, 1] + pj_ge[:, 2], 1e-8)) / 5.0

        # --- Fit STRICTLY IN-FOLD unsupervised SVD on local mutation perturbation vectors ---
        # note: zero gene-mean embeddings here! strictly local site & 3d-shell perturbation!
        svd_wt = TruncatedSVD(n_components=32, random_state=42 + f)
        svd_dh = TruncatedSVD(n_components=32, random_state=42 + f)
        svd_3d = TruncatedSVD(n_components=32, random_state=42 + f)

        # fit svd on pathogenic + sampled neutral inside training fold
        svd_wt.fit(h_wt_g[tr_dir])
        svd_dh.fit(dh_site_g[tr_dir])
        svd_3d.fit(dh_3d_g[tr_dir])

        def build_site_mat(X_sc, hw, dh, d3):
            return np.concatenate([
                X_sc,
                svd_wt.transform(hw),
                svd_dh.transform(dh),
                svd_3d.transform(d3),
            ], axis=1).astype(np.float32)

        Xs_tr_all = build_site_mat(X_site_all[tr], h_wt_g[tr], dh_site_g[tr], dh_3d_g[tr])
        Xs_te_all = build_site_mat(X_site_all[te], h_wt_g[te], dh_site_g[te], dh_3d_g[te])
        Xs_tr_dir = build_site_mat(X_site_all[tr_dir], h_wt_g[tr_dir], dh_site_g[tr_dir], dh_3d_g[tr_dir])
        Xs_gera = build_site_mat(X_site_gera, h_wt_gera, dh_site_gera, dh_3d_gera)
        Xs_dms = build_site_mat(X_site_dms, h_wt_dms, dh_site_dms, dh_3d_dms) if dms is not None else None

        # --- 1. Pathogenicity Head (Pathogenic vs Neutral, strictly standalone!) ---
        clf_path = lgb.LGBMClassifier(
            n_estimators=600, learning_rate=0.04, num_leaves=47, min_child_samples=40,
            subsample=0.8, colsample_bytree=0.7, reg_lambda=2.0, random_state=42 + f, n_jobs=-1, verbose=-1,
        )
        clf_path.fit(Xs_tr_all, y_path_all[tr])
        oof["gbdt_path"][te] = clf_path.predict_proba(Xs_te_all)[:, 1]
        gera_preds["gbdt_path"] += clf_path.predict_proba(Xs_gera)[:, 1] / 5.0
        if dms is not None:
            dms_preds["gbdt_path"] += clf_path.predict_proba(Xs_dms)[:, 1] / 5.0

        # --- 2. Pure Gene-Invariant Site Mechanism Heads (LightGBM + CatBoost) ---
        w_dir_tr = build_gene_balanced_weights(genes[tr_dir], y_dir_all[tr_dir], bidir_boost=2.5)

        clf_site_lgb = lgb.LGBMClassifier(
            n_estimators=550, learning_rate=0.03, num_leaves=31, max_depth=6,
            min_child_samples=35, subsample=0.75, subsample_freq=1, colsample_bytree=0.6,
            reg_alpha=1.0, reg_lambda=5.0, random_state=100 + f, n_jobs=-1, verbose=-1,
        )
        clf_site_lgb.fit(Xs_tr_dir, y_dir_all[tr_dir], sample_weight=w_dir_tr)
        p_sl_te = clf_site_lgb.predict_proba(Xs_te_all)[:, 1]
        oof["gbdt_site_lgb"][te] = p_sl_te
        gera_preds["gbdt_site_lgb"] += clf_site_lgb.predict_proba(Xs_gera)[:, 1] / 5.0
        if dms is not None:
            dms_preds["gbdt_site_lgb"] += clf_site_lgb.predict_proba(Xs_dms)[:, 1] / 5.0

        clf_site_cat = CatBoostClassifier(
            iterations=700, learning_rate=0.035, depth=6, l2_leaf_reg=8.0,
            random_seed=200 + f, verbose=0, thread_count=-1,
        )
        clf_site_cat.fit(Xs_tr_dir, y_dir_all[tr_dir], sample_weight=w_dir_tr)
        p_sc_te = clf_site_cat.predict_proba(Xs_te_all)[:, 1]
        oof["gbdt_site_cat"][te] = p_sc_te
        gera_preds["gbdt_site_cat"] += clf_site_cat.predict_proba(Xs_gera)[:, 1] / 5.0
        if dms is not None:
            dms_preds["gbdt_site_cat"] += clf_site_cat.predict_proba(Xs_dms)[:, 1] / 5.0

        # log-odds ensemble of pure site models
        logit_site_te = 0.5 * logit(np.clip(p_sl_te, 1e-5, 1 - 1e-5)) + 0.5 * logit(np.clip(p_sc_te, 1e-5, 1 - 1e-5))
        oof["gbdt_site_ens"][te] = expit(logit_site_te)

        # --- 3. Isolated Gene-Context Prior Branch (1 row per unique training gene!) ---
        # fit strictly on gene-level aggregated representations so variant multiplicity cannot leak!
        tr_path_df = glof.loc[tr_dir, ["GENE_SYMBOL", "y"]].copy()
        tr_path_df["idx"] = np.where(tr_dir)[0]
        gene_agg = tr_path_df.groupby("GENE_SYMBOL").agg(
            n_gof=("y", lambda s: int((s == 2).sum())),
            n_lof=("y", lambda s: int((s == 1).sum())),
            first_idx=("idx", "first"),
        ).reset_index()
        gene_agg["gof_frac"] = gene_agg["n_gof"] / (gene_agg["n_gof"] + gene_agg["n_lof"])
        # binary label for gene prior (or soft weighted duplicate rows for exact gene-level log-loss!)
        g_idx = gene_agg["first_idx"].to_numpy()

        svd_gp = TruncatedSVD(n_components=48, random_state=300 + f)
        Z_gp_tr = svd_gp.fit_transform(h_prot_g[g_idx])
        Xg_tr_unique = np.concatenate([X_gene_all[g_idx], Z_gp_tr], axis=1).astype(np.float32)

        # build exact fractional-target dataset (each gene gets total weight 1.0 split by gof_frac)
        Xg_fit = np.concatenate([Xg_tr_unique, Xg_tr_unique], axis=0)
        yg_fit = np.concatenate([np.ones(len(g_idx)), np.zeros(len(g_idx))])
        wg_fit = np.concatenate([gene_agg["gof_frac"].to_numpy(), 1.0 - gene_agg["gof_frac"].to_numpy()])
        pos_m = wg_fit > 1e-6
        Xg_fit, yg_fit, wg_fit = Xg_fit[pos_m], yg_fit[pos_m], wg_fit[pos_m]
        # balance gene-level positive vs negative mass
        wg_fit = np.where(yg_fit == 1, wg_fit * (wg_fit[yg_fit == 0].sum() / max(wg_fit[yg_fit == 1].sum(), 1e-6)), wg_fit)

        Xg_te = np.concatenate([X_gene_all[te], svd_gp.transform(h_prot_g[te])], axis=1).astype(np.float32)
        Xg_gera = np.concatenate([X_gene_gera, svd_gp.transform(h_prot_gera)], axis=1).astype(np.float32)

        # regularized linear + catboost ensemble on unique genes (prevents overfitting ~2000 genes!)
        scaler_g = StandardScaler()
        lr_g = LogisticRegression(C=0.05, max_iter=500)
        lr_g.fit(scaler_g.fit_transform(Xg_fit), yg_fit, sample_weight=wg_fit)
        cat_g = CatBoostClassifier(
            iterations=400, learning_rate=0.03, depth=4, l2_leaf_reg=15.0,
            random_seed=300 + f, verbose=0, thread_count=-1,
        )
        cat_g.fit(Xg_fit, yg_fit, sample_weight=wg_fit)

        pg_te = 0.5 * lr_g.predict_proba(scaler_g.transform(Xg_te))[:, 1] + 0.5 * cat_g.predict_proba(Xg_te)[:, 1]
        pg_ge = 0.5 * lr_g.predict_proba(scaler_g.transform(Xg_gera))[:, 1] + 0.5 * cat_g.predict_proba(Xg_gera)[:, 1]
        oof["gbdt_gene_prior"][te] = pg_te
        gera_preds["gbdt_gene_prior"] += pg_ge / 5.0
        if dms is not None:
            Xg_dms = np.concatenate([X_gene_dms, svd_gp.transform(h_prot_dms)], axis=1).astype(np.float32)
            pg_dm = 0.5 * lr_g.predict_proba(scaler_g.transform(Xg_dms))[:, 1] + 0.5 * cat_g.predict_proba(Xg_dms)[:, 1]
            dms_preds["gbdt_gene_prior"] += pg_dm / 5.0

    # finalize gera / dms ensemble site probabilities
    gera_preds["gbdt_site_ens"] = expit(
        0.5 * logit(np.clip(gera_preds["gbdt_site_lgb"], 1e-5, 1 - 1e-5))
        + 0.5 * logit(np.clip(gera_preds["gbdt_site_cat"], 1e-5, 1 - 1e-5))
    )
    if dms is not None:
        dms_preds["gbdt_site_ens"] = expit(
            0.5 * logit(np.clip(dms_preds["gbdt_site_lgb"], 1e-5, 1 - 1e-5))
            + 0.5 * logit(np.clip(dms_preds["gbdt_site_cat"], 1e-5, 1 - 1e-5))
        )

    # --- 4. Nested Out-of-Fold Bayes Log-Odds Fusion: logit_full = a * logit_site + b * logit_gene + c ---
    ls_all = logit(np.clip(oof["gbdt_site_ens"], 1e-5, 1 - 1e-5))
    lg_all = logit(np.clip(oof["gbdt_gene_prior"], 1e-5, 1 - 1e-5))
    ls_ge = logit(np.clip(gera_preds["gbdt_site_ens"], 1e-5, 1 - 1e-5))
    lg_ge = logit(np.clip(gera_preds["gbdt_gene_prior"], 1e-5, 1 - 1e-5))

    for f in range(5):
        tr_dir = (folds != f) & m_path_all
        te = folds == f
        cal = LogisticRegression(C=1.0)
        cal.fit(np.column_stack([ls_all[tr_dir], lg_all[tr_dir]]), y_dir_all[tr_dir])
        oof["gbdt_full_bayes"][te] = cal.predict_proba(np.column_stack([ls_all[te], lg_all[te]]))[:, 1]
        gera_preds["gbdt_full_bayes"] += cal.predict_proba(np.column_stack([ls_ge, lg_ge]))[:, 1] / 5.0
        if dms is not None:
            ls_dm = logit(np.clip(dms_preds["gbdt_site_ens"], 1e-5, 1 - 1e-5))
            lg_dm = logit(np.clip(dms_preds["gbdt_gene_prior"], 1e-5, 1 - 1e-5))
            dms_preds["gbdt_full_bayes"] += cal.predict_proba(np.column_stack([ls_dm, lg_dm]))[:, 1] / 5.0

    # --- Summarize all metrics cleanly ---
    summary = {}
    y_dir_path = y_dir_all[m_path_all]
    genes_path = genes[m_path_all]
    y_ga = (gera["y"].to_numpy() == 2).astype(int)
    m_gu = ~gera["in_glof_gene"].to_numpy()

    print(f"\n  === CV SUMMARY ({fold_col}) ===", flush=True)
    for mname, path_key, dir_key in [
        ("JENNIE_repro (WT-mean GBDT)", "jennie_ref_path", "jennie_ref_dir"),
        ("SignFold-GBDT-GenePriorOnly", "gbdt_path", "gbdt_gene_prior"),
        ("SignFold-GBDT-SiteOnly (LGB)", "gbdt_path", "gbdt_site_lgb"),
        ("SignFold-GBDT-SiteOnly (Cat)", "gbdt_path", "gbdt_site_cat"),
        ("SignFold-GBDT-SiteOnly (Ens)", "gbdt_path", "gbdt_site_ens"),
        ("SignFold-GBDT-FullBayes", "gbdt_path", "gbdt_full_bayes"),
    ]:
        p_auc = safe_auc(y_path_all, oof[path_key])
        p_ap = safe_auprc(y_path_all, oof[path_key])
        d_auc, d_lo, d_hi = bootstrap_auc_ci(y_dir_path, oof[dir_key][m_path_all], n_boot=500)
        d_ap = safe_auprc(y_dir_path, oof[dir_key][m_path_all])
        wg = evaluate_within_gene_bidirectional(y_dir_path, oof[dir_key][m_path_all], genes_path)

        # per-fold unseen-gene direction mean +/- std
        fold_aucs = [
            safe_auc(y_dir_all[(folds == ff) & m_path_all], oof[dir_key][(folds == ff) & m_path_all])
            for ff in range(5)
        ]

        ge_all = safe_auc(y_ga, gera_preds[dir_key])
        ge_unseen = safe_auc(y_ga[m_gu], gera_preds[dir_key][m_gu])
        ge_wg = evaluate_within_gene_bidirectional(y_ga, gera_preds[dir_key], gera["Gene"].to_numpy())

        summary[mname] = {
            "path_auroc": round(p_auc, 4),
            "path_auprc": round(p_ap, 4),
            "dir_auroc_pooled": round(d_auc, 4),
            "dir_auroc_ci": [round(d_lo, 4), round(d_hi, 4)],
            "dir_auroc_fold_mean": round(float(np.mean(fold_aucs)), 4),
            "dir_auroc_fold_std": round(float(np.std(fold_aucs)), 4),
            "dir_auprc": round(d_ap, 4),
            "within_gene_mean_auroc": wg["mean_per_gene_auroc"],
            "within_gene_weighted_auroc": wg["weighted_per_gene_auroc"],
            "within_gene_ge3_auroc": wg["ge3_mean_per_gene_auroc"],
            "within_gene_ge5_auroc": wg["ge5_mean_per_gene_auroc"],
            "within_gene_demeaned_auroc": wg["within_gene_demeaned_auroc"],
            "within_gene_wilcoxon_p": wg["wilcoxon_p_vs_0.5"],
            "gera_all_auroc": round(ge_all, 4),
            "gera_unseen152_auroc": round(ge_unseen, 4),
            "gera_within_gene_auroc": ge_wg["mean_per_gene_auroc"],
        }
        print(
            f"  {mname:30s} | path={p_auc:.4f} | dir={d_auc:.4f} (fold {np.mean(fold_aucs):.4f}+/-{np.std(fold_aucs):.4f}) | "
            f"WG-mean={wg['mean_per_gene_auroc']:.4f} (ge5={wg['ge5_mean_per_gene_auroc']:.4f}, dm={wg['within_gene_demeaned_auroc']:.4f}) | "
            f"Gera(all={ge_all:.4f}, uns={ge_unseen:.4f}, WG={ge_wg['mean_per_gene_auroc']:.4f})",
            flush=True,
        )

    # paired significance vs jennie reproduction
    sig_full_vs_jennie = paired_bootstrap_auc_diff(
        y_dir_path, oof["gbdt_full_bayes"][m_path_all], oof["jennie_ref_dir"][m_path_all]
    )
    sig_site_vs_jennie_wg = paired_bootstrap_auc_diff(
        y_dir_path[glof.loc[m_path_all, "is_bidir_gene"].to_numpy()],
        oof["gbdt_site_ens"][m_path_all][glof.loc[m_path_all, "is_bidir_gene"].to_numpy()],
        oof["jennie_ref_dir"][m_path_all][glof.loc[m_path_all, "is_bidir_gene"].to_numpy()],
    )
    summary["paired_tests"] = {
        "full_bayes_vs_jennie_all_dir": sig_full_vs_jennie,
        "site_ens_vs_jennie_bidir": sig_site_vs_jennie_wg,
    }
    print(f"  [Paired Test] FullBayes vs JENNIE (all dir): delta={sig_full_vs_jennie['delta']:+.4f}, p={sig_full_vs_jennie['p_value']:.4g}", flush=True)

    oof_df = glof[["row_idx", "VARIANTKEY", "GENE_SYMBOL", "uniprot_id", "AA_POSITION", "PROTEIN_REF", "PROTEIN_ALT", "y", "is_bidir_gene", "fold_gene", "fold_family"]].copy()
    for k, v in oof.items():
        oof_df[k] = v

    gera_out = gera[["row_idx", "Gene", "uniprot_id", "AA_POSITION", "PROTEIN_REF", "PROTEIN_ALT", "y", "in_glof_gene", "in_glof_variant", "am_score"]].copy()
    for k, v in gera_preds.items():
        gera_out[k] = v

    dms_out = None
    if dms is not None and dms_preds is not None:
        dms_out = dms[["row_idx", "assay", "gene_symbol", "uniprot_id", "AA_POSITION", "PROTEIN_REF", "PROTEIN_ALT", "dms_score", "dms_bin"]].copy()
        for k, v in dms_preds.items():
            dms_out[k] = v

    return summary, oof_df, gera_out, dms_out


def main() -> None:
    glof, vecs_glof = load_merged_dataset(DATA / "glof_aligned.parquet", "glof")
    gera, vecs_gera = load_merged_dataset(DATA / "gerasimavicius_aligned.parquet", "gera")

    dms_path = DATA / "dms_aligned.parquet"
    dms, vecs_dms = (None, None)
    if dms_path.exists() and (FEAT_DIR / "esm2_allo_dms.parquet").exists():
        dms, vecs_dms = load_merged_dataset(dms_path, "dms")

    # save merged tabular datasets so script 06 (signfold-3d pytorch) loads directly without rebuilding
    glof.to_parquet(FEAT_DIR / "master_glof.parquet", index=False)
    gera.to_parquet(FEAT_DIR / "master_gera.parquet", index=False)
    if dms is not None:
        dms.to_parquet(FEAT_DIR / "master_dms.parquet", index=False)

    zs_res = audit_published_baselines(glof, gera)
    gene_cv_res, oof_gene, gera_gene, dms_gene = run_cv_suite(glof, vecs_glof, gera, vecs_gera, dms, vecs_dms, fold_col="fold_gene")
    fam_cv_res, oof_fam, _, _ = run_cv_suite(glof, vecs_glof, gera, vecs_gera, None, None, fold_col="fold_family")

    oof_gene.to_parquet(OUT_DIR / "gbdt_oof_gene.parquet", index=False)
    oof_fam.to_parquet(OUT_DIR / "gbdt_oof_family.parquet", index=False)
    gera_gene.to_parquet(OUT_DIR / "gbdt_preds_gera.parquet", index=False)
    if dms_gene is not None:
        dms_gene.to_parquet(OUT_DIR / "gbdt_preds_dms.parquet", index=False)

    all_res = {
        "zero_shot_and_published": zs_res,
        "gene_disjoint_cv": gene_cv_res,
        "family_disjoint_cv": fam_cv_res,
    }
    (OUT_DIR / "05_gbdt_and_zeroshot_results.json").write_text(json.dumps(all_res, indent=2))
    print(f"\nwrote {OUT_DIR / '05_gbdt_and_zeroshot_results.json'}", flush=True)


if __name__ == "__main__":
    main()
