"""zero-shot biophysical verification, jennie baseline audit, and disentangled gbdt + pairwise ranking suite.

implements three core scientific mechanisms:
  1. zero-shot biophysical composite & 3d-shell contrast features verified on
     glof (unseen genes + 96 bidirectional genes) and external gerasimavicius hgmd.
  2. strict gene-purged site mechanism experts:
       - centered site embeddings (h_wt_site - h_prot_mean) eliminating global
         protein-family leakage from local representations.
       - exact within-gene pairwise-difference conditional logit + catboost
         pairlogitpairwise ranker where gene confounders cancel identically:
         (x_a + c_g) - (x_b + c_g) = x_a - x_b.
       - gene-balanced lightgbm + catboost on centered site biophysics.
  3. full-spectrum 2,581-dim ([h_prot_mean, h_prot_std, 3d protein summaries])
     isolated gene-prior branch trained strictly 1 row per unique gene, combined
     with site experts via nested bayes log-odds calibration.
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
from catboost import CatBoostClassifier, CatBoostRanker, Pool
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
    """construct physics-derived biophysical composites, 3d-shell contrasts, and residuals."""
    df = df.copy()
    evol_var = -df["esm2_wt_llr"].to_numpy(dtype=np.float32)
    evol_var_z = -df["esm2_llr_z_prot"].to_numpy(dtype=np.float32)
    evol_site_z = -df["esm2_site_mean_z"].to_numpy(dtype=np.float32)

    ddg_v = df["ddg_pred"].to_numpy(dtype=np.float32)
    ddg_z = df["ddg_z_prot"].to_numpy(dtype=np.float32)
    ddg_site_z = df["ddg_site_mean_z"].to_numpy(dtype=np.float32)
    mpnn_ctx_z = df["mpnn_ctx_llr_z_prot"].to_numpy(dtype=np.float32)
    plddt_z = df["plddt_z"].to_numpy(dtype=np.float32)
    rsa_z = df["rsa_z"].to_numpy(dtype=np.float32)
    cn8_z = df["cn8_z"].to_numpy(dtype=np.float32)
    bb_ent_z = df["bb_ent_z"].to_numpy(dtype=np.float32)

    # aligned zero-shot biophysical gof-vs-lof index (all 6 physical axes aligned toward gof!)
    # higher = preserved 3d fold stability, higher inverse-folding compatibility, exposed/flexible niche
    df["biophys_gof_index_zs"] = (
        0.25 * mpnn_ctx_z
        - 0.20 * ddg_z
        - 0.15 * ddg_site_z
        - 0.20 * plddt_z
        + 0.10 * rsa_z
        + 0.10 * df["esm2_llr_z_prot"].to_numpy(dtype=np.float32)
    ).astype(np.float32)

    # pure 3d-structure zero-shot gof index (no sequence model at all)
    df["biophys_struct_gof_index_zs"] = (
        0.30 * mpnn_ctx_z
        - 0.25 * ddg_z
        - 0.25 * plddt_z
        + 0.10 * rsa_z
        - 0.10 * cn8_z
        + 0.10 * bb_ent_z
    ).astype(np.float32)

    # local 3d microenvironment shell contrasts (site vs its immediate 8a 3d structural neighborhood)
    df["contrast_plddt_minus_shell8"] = (df["plddt"] - df["plddt_shell8_mean"]).astype(np.float32)
    df["contrast_rsa_minus_shell8"] = (df["rsa"] - df["rsa_shell8_mean"]).astype(np.float32)
    df["contrast_ddg_site_minus_shell8"] = (df["ddg_site_mean"] - df["ddg_shell8_mean"]).astype(np.float32)
    df["contrast_plddt_minus_w15"] = (df["plddt"] - df["plddt_w15"]).astype(np.float32)

    # orthogonal fold-vs-function residuals (separating fold collapse from functional disruption)
    df["resid_evol_minus_ddg_z"] = evol_var_z - ddg_z
    df["resid_site_evol_minus_stab_z"] = evol_site_z - ddg_site_z
    df["resid_evol_minus_mpnn_z"] = evol_var_z - (-mpnn_ctx_z)
    df["resid_evol_minus_burial_z"] = evol_site_z - cn8_z
    df["resid_evol_plus_rsa_z"] = evol_site_z + rsa_z
    df["resid_evol_minus_plddt_z"] = evol_site_z - plddt_z

    mild_gate = np.exp(-0.5 * (np.maximum(ddg_v, 0.0) / 1.2) ** 2)
    df["resid_evol_x_mild_ddg"] = evol_var * mild_gate
    df["resid_evol_over_ddg"] = evol_var / (np.maximum(ddg_v, 0.0) + 1.0)

    df["resid_allo_distal_minus_ddg"] = np.log1p(df["allo_dh_distal"].to_numpy(dtype=np.float32)) - 0.5 * ddg_z
    df["resid_kl_distal_minus_ddg"] = np.log1p(df["allo_kl_distal"].to_numpy(dtype=np.float32) * 100.0) - 0.5 * ddg_z
    df["resid_hinge_x_evol"] = df["gnm_hinge_strain_pct"].to_numpy(dtype=np.float32) * evol_var
    df["resid_prs_x_mild_ddg"] = df["gnm_prs_eff_pct"].to_numpy(dtype=np.float32) * mild_gate
    df["resid_pocket_x_evol"] = df["pocket_concavity_pct"].to_numpy(dtype=np.float32) * evol_var
    df["resid_betweenness_x_mild_ddg"] = df["graph_betweenness_pct"].to_numpy(dtype=np.float32) * mild_gate
    df["resid_surf_cys_x_evol"] = df["inter_surf_cys_change"].to_numpy(dtype=np.float32) * evol_var
    df["resid_charge_rev_x_mild"] = df["aa_charge_reversal"].to_numpy(dtype=np.float32) * mild_gate

    # within-gene standardized versions of alloperturb features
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

    v_npz = np.load(EMB_DIR / f"esm2_vecs_{name}.npz", allow_pickle=False)
    v_map = {int(r): i for i, r in enumerate(v_npz["row_idx"])}
    idx_vec = np.array([v_map[int(r)] for r in df["row_idx"]], dtype=np.int64)
    h_wt_site = v_npz["h_wt_site"][idx_vec]
    dh_site = v_npz["dh_site"][idx_vec]
    dh_3d = v_npz["dh_3d"][idx_vec]

    # preload compressed protein summary arrays once outside lookup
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

    # protein-centered site embedding purges global protein-family identity from site representations!
    h_wt_centered = (h_wt_site.astype(np.float32) - p_mean.astype(np.float32)).astype(np.float16)

    vecs = {
        "h_wt_site": h_wt_site,
        "h_wt_centered": h_wt_centered,
        "dh_site": dh_site,
        "dh_3d": dh_3d,
        "h_prot_mean": p_mean,
        "h_prot_std": p_std,
    }
    print(f"loaded merged {name}: {len(df):,} variants, {df.shape[1]} tabular cols", flush=True)
    return df, vecs


def split_feature_columns(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """strictly partition tabular features into site features vs isolated protein summary cols."""
    meta_cols = {
        "row_idx", "VARIANTKEY", "LABEL", "ENSG", "GENE_SYMBOL", "AA_POSITION",
        "PROTEIN_REF", "PROTEIN_ALT", "uniprot_id", "seq_len", "seq_match",
        "family_cluster", "has_pdb", "is_bidir_gene", "y", "fold_gene", "fold_family",
        "Gene", "Uniprot_id", "Uniprot_variant", "am_score", "in_glof_gene",
        "in_glof_family", "in_glof_variant", "assay", "gene_symbol", "dms_score", "dms_bin",
    }
    gene_cols, site_cols = [], []
    for c in df.columns:
        if c in meta_cols or not np.issubdtype(df[c].dtype, np.number):
            continue
        if c.startswith("prot_") or c == "protein_len":
            gene_cols.append(c)
        else:
            site_cols.append(c)
    return site_cols, gene_cols


def audit_published_baselines(glof: pd.DataFrame, gera: pd.DataFrame) -> Dict[str, dict]:
    """evaluate all 7 published foundation models and our zero-shot biophysical indices."""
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
        wg_inv = evaluate_within_gene_bidirectional(y_dir, -dir_score[m_dir], genes_dir)
        results[name] = {
            "path_auroc": round(p_auc, 4),
            "dir_auroc_raw": round(d_auc, 4),
            "dir_auroc_oriented": round(max(d_auc, 1.0 - d_auc), 4) if not np.isnan(d_auc) else float("nan"),
            "dir_auprc": round(d_auprc, 4),
            "within_gene_mean_raw": wg["mean_per_gene_auroc"],
            "within_gene_mean_oriented": max(wg["mean_per_gene_auroc"], wg_inv["mean_per_gene_auroc"]),
            "within_gene_ge5_oriented": max(wg["ge5_mean_per_gene_auroc"], wg_inv["ge5_mean_per_gene_auroc"]),
            "within_gene_demeaned_oriented": max(wg["within_gene_demeaned_auroc"], wg_inv["within_gene_demeaned_auroc"]),
            "n_eval": int((~np.isnan(dir_score[m_dir])).sum()),
        }
        print(
            f"  {name:38s} | path={results[name]['path_auroc']:.4f} | "
            f"dir={results[name]['dir_auroc_oriented']:.4f} | "
            f"WG-mean={results[name]['within_gene_mean_oriented']:.4f} (ge5={results[name]['within_gene_ge5_oriented']:.4f}, dm={results[name]['within_gene_demeaned_oriented']:.4f})",
            flush=True,
        )

    vkey_col = "VARIANTKEY"
    base_keys = glof[[vkey_col, "y", "GENE_SYMBOL"]].copy()

    am_path = JENNIE_DIR / "01_alphamissense_GLOF.parquet"
    if am_path.exists():
        am = pd.read_parquet(am_path)
        kc = [c for c in am.columns if "variant" in c.lower()][0]
        sc = [c for c in am.columns if "am_" in c.lower() or "score" in c.lower() or "patho" in c.lower()][0]
        m = base_keys.merge(am[[kc, sc]].drop_duplicates(kc), left_on=vkey_col, right_on=kc, how="left")
        s = m[sc].to_numpy(dtype=np.float64)
        eval_series("AlphaMissense (published)", s, s, glof)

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
        kc = [c for c in p.columns if c.lower() in ("variantkey", "variant_key", "variant")][0]
        sc = [c for c in p.columns if any(k in c.lower() for k in ("llr", "plddt_at_pos", "score"))][0]
        m = base_keys.merge(p[[kc, sc]].drop_duplicates(kc), left_on=vkey_col, right_on=kc, how="left")
        raw_s = m[sc].to_numpy(dtype=np.float64)
        eval_series(label, -raw_s if negate_for_path else raw_s, raw_s if negate_for_path else -raw_s, glof)

    print("\n=== [2] ZERO-SHOT BIOPHYSICAL INDICES (ZERO SUPERVISED TRAINING!) ===", flush=True)
    eval_series("Zero-Shot: ESM-2 LLR (ours, 100% len)", -glof["esm2_wt_llr"].to_numpy(), glof["esm2_wt_llr"].to_numpy(), glof)
    eval_series("Zero-Shot: ThermoMPNN -ddG (ours)", glof["ddg_pred"].to_numpy(), -glof["ddg_pred"].to_numpy(), glof)
    eval_series("Zero-Shot: ProteinMPNN ctx LLR (ours)", -glof["mpnn_ctx_llr"].to_numpy(), glof["mpnn_ctx_llr"].to_numpy(), glof)
    eval_series("Zero-Shot: 3D-Struct GOF Index (ours!)", -glof["mpnn_ctx_llr"].to_numpy(), glof["biophys_struct_gof_index_zs"].to_numpy(), glof)
    eval_series("Zero-Shot: Full Biophys GOF Index (ours!)", -glof["esm2_wt_llr"].to_numpy(), glof["biophys_gof_index_zs"].to_numpy(), glof)

    # external gerasimavicius zero-shot check
    m_gu = ~gera["in_glof_gene"].to_numpy()
    y_gu = (gera.loc[m_gu, "y"].to_numpy() == 2).astype(int)
    y_ga = (gera["y"].to_numpy() == 2).astype(int)
    print("\n  [External Gerasimavicius Zero-Shot Check]", flush=True)
    gera_zs = {}
    for name, col, sign in [
        ("AlphaMissense", "am_score", 1.0),
        ("ThermoMPNN -ddG", "ddg_pred", -1.0),
        ("ProteinMPNN ctx LLR", "mpnn_ctx_llr", 1.0),
        ("ESM2 +LLR", "esm2_wt_llr", 1.0),
        ("3D-Struct GOF Index (ours)", "biophys_struct_gof_index_zs", 1.0),
        ("Full Biophys GOF Index (ours)", "biophys_gof_index_zs", 1.0),
    ]:
        s_all = sign * gera[col].to_numpy(dtype=np.float64)
        wg_g = evaluate_within_gene_bidirectional(y_ga, s_all, gera["Gene"].to_numpy())
        gera_zs[name] = {
            "all": round(safe_auc(y_ga, s_all), 4),
            "unseen152": round(safe_auc(y_gu, s_all[m_gu]), 4),
            "within_gene76": wg_g["mean_per_gene_auroc"],
            "within_gene_dm": wg_g["within_gene_demeaned_auroc"],
        }
        print(
            f"    {name:32s} | all={gera_zs[name]['all']:.4f} | unseen152={gera_zs[name]['unseen152']:.4f} | "
            f"WG76={gera_zs[name]['within_gene76']:.4f} (dm={gera_zs[name]['within_gene_dm']:.4f})",
            flush=True,
        )
    results["gera_zero_shot"] = gera_zs
    return results


def build_gene_balanced_weights(genes: np.ndarray, y_dir: np.ndarray, bidir_boost: float = 2.5) -> np.ndarray:
    """inverse-sqrt gene-size weighting with extra weight on bidirectional genes."""
    s = pd.Series(genes)
    counts = s.map(s.value_counts()).to_numpy(dtype=np.float64)
    w = 1.0 / np.sqrt(np.maximum(counts, 1.0))

    df_tmp = pd.DataFrame({"g": genes, "y": y_dir})
    bidir_g = set(df_tmp.groupby("g")["y"].nunique().pipe(lambda x: x[x >= 2]).index)
    w = np.where(np.isin(genes, list(bidir_g)), w * bidir_boost, w)

    w_pos = w[y_dir == 1].sum()
    w_neg = w[y_dir == 0].sum()
    if w_pos > 0 and w_neg > 0:
        w = np.where(y_dir == 1, w * (w_neg / w_pos), w)
    return (w / (w.mean() + 1e-8)).astype(np.float32)


def fit_within_gene_pairwise_experts(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    genes_tr: np.ndarray,
    X_eval_list: List[np.ndarray],
    seed: int = 42,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """train provably gene-unconfounded within-gene pairwise difference & catboost ranker experts.

    for every training bidirectional gene g, forms all (gof_a, lof_b) pairs inside g.
    any hidden gene-level offset c(g) cancels identically: (x_a + c_g) - (x_b + c_g) = x_a - x_b.
    each bidirectional gene receives equal total pair weight regardless of size.
    """
    X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)
    scaler = StandardScaler()
    X_tr_s = np.clip(scaler.transform(X_tr) if False else scaler.fit_transform(X_tr), -6.0, 6.0).astype(np.float32)

    # 1. Exact Conditional Logit / Pairwise Difference Logistic Ranker (equal weight per bidirectional gene!)
    diff_rows = []
    diff_labels = []
    diff_weights = []

    # 2. Also collect contiguous groups & pair lists for CatBoost PairLogitPairwise
    cb_idxs = []
    cb_labels = []
    cb_groups = []
    cb_pairs = []
    cb_pair_weights = []
    local_cursor = 0
    gid_counter = 0

    for g in np.unique(genes_tr):
        m = genes_tr == g
        idxs = np.where(m)[0]
        pos = idxs[y_tr[idxs] == 1]
        neg = idxs[y_tr[idxs] == 0]
        if len(pos) == 0 or len(neg) == 0:
            continue

        # subsample pairs gently if a single gene has >400 pairs so training stays fast & balanced
        rng = np.random.default_rng(seed + gid_counter)
        all_pairs = [(int(p), int(n)) for p in pos for n in neg]
        if len(all_pairs) > 300:
            sel = rng.choice(len(all_pairs), size=300, replace=False)
            all_pairs = [all_pairs[int(k)] for k in sel]

        pw = 1.0 / len(all_pairs)
        for p_i, n_i in all_pairs:
            dx = X_tr_s[p_i] - X_tr_s[n_i]
            diff_rows.append(dx)
            diff_labels.append(1)
            diff_weights.append(pw)
            # antisymmetric mirror ensures exact zero intercept
            diff_rows.append(-dx)
            diff_labels.append(0)
            diff_weights.append(pw)

        # catboost group entries (contiguous per gene!)
        g_members = np.concatenate([pos, neg])
        pos_local = {int(orig): local_cursor + k for k, orig in enumerate(pos)}
        neg_local = {int(orig): local_cursor + len(pos) + k for k, orig in enumerate(neg)}
        cb_idxs.extend(g_members.tolist())
        cb_labels.extend([1.0] * len(pos) + [0.0] * len(neg))
        cb_groups.extend([gid_counter] * len(g_members))
        for p_i, n_i in all_pairs:
            cb_pairs.append((pos_local[p_i], neg_local[n_i]))
            cb_pair_weights.append(pw)
        local_cursor += len(g_members)
        gid_counter += 1

    # fit strongly regularized conditional logit on pairwise differences (score = w^T x_s)
    X_diff = np.stack(diff_rows, axis=0)
    y_diff = np.array(diff_labels, dtype=np.int32)
    w_diff = np.array(diff_weights, dtype=np.float64)
    w_diff = w_diff / w_diff.mean()

    lr_pair = LogisticRegression(C=0.02, fit_intercept=False, max_iter=500)
    lr_pair.fit(X_diff, y_diff, sample_weight=w_diff)
    w_vec = lr_pair.coef_[0].astype(np.float32)

    # fit catboost pairwise ranker (non-linear 3d biophysical interactions strictly within genes!)
    cb_X = X_tr[np.array(cb_idxs, dtype=np.int64)]
    cb_pool = Pool(
        data=cb_X,
        label=np.array(cb_labels, dtype=np.float32),
        group_id=np.array(cb_groups, dtype=np.int32),
        pairs=cb_pairs,
        pairs_weight=np.array(cb_pair_weights, dtype=np.float32),
    )
    cb_rank = CatBoostRanker(
        loss_function="PairLogitPairwise",
        iterations=450,
        learning_rate=0.03,
        depth=5,
        l2_leaf_reg=12.0,
        random_seed=seed,
        verbose=0,
        thread_count=-1,
    )
    cb_rank.fit(cb_pool)

    # score all evaluation matrices
    lr_outs, cb_outs = [], []
    for X_ev in X_eval_list:
        if X_ev is None:
            lr_outs.append(None)
            cb_outs.append(None)
            continue
        X_ev_c = np.nan_to_num(X_ev, nan=0.0, posinf=0.0, neginf=0.0)
        X_ev_s = np.clip(scaler.transform(X_ev_c), -6.0, 6.0).astype(np.float32)
        lr_outs.append((X_ev_s @ w_vec).astype(np.float64))
        cb_outs.append(cb_rank.predict(X_ev_c).astype(np.float64))
    return lr_outs, cb_outs


def fit_full_spectrum_gene_prior(
    X_gene_tr_u: np.ndarray,
    h_mean_tr_u: np.ndarray,
    h_std_tr_u: np.ndarray,
    gof_frac_u: np.ndarray,
    eval_tuples: List[Tuple[np.ndarray, np.ndarray, np.ndarray] | None],
    seed: int = 42,
) -> List[np.ndarray | None]:
    """full-spectrum 2,581-dim isolated gene prior trained strictly 1 row per unique gene."""
    # l2-normalize esm2 embeddings + standardize 3d structural protein summaries
    def norm_rows(m: np.ndarray) -> np.ndarray:
        m = np.nan_to_num(m.astype(np.float32), nan=0.0)
        return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-6)

    sc_g = StandardScaler()
    Xg_tr = np.clip(sc_g.fit_transform(np.nan_to_num(X_gene_tr_u, nan=0.0)), -5.0, 5.0).astype(np.float32)
    Z_tr = np.concatenate([Xg_tr * 0.25, norm_rows(h_mean_tr_u), norm_rows(h_std_tr_u)], axis=1)

    # fractional binary targets (exact gene-level cross-entropy, class-balanced across unique genes!)
    Z_fit = np.concatenate([Z_tr, Z_tr], axis=0)
    y_fit = np.concatenate([np.ones(len(Z_tr)), np.zeros(len(Z_tr))])
    w_fit = np.concatenate([gof_frac_u, 1.0 - gof_frac_u])
    m = w_fit > 1e-6
    Z_fit, y_fit, w_fit = Z_fit[m], y_fit[m], w_fit[m]
    w_fit = np.where(y_fit == 1, w_fit * (w_fit[y_fit == 0].sum() / max(w_fit[y_fit == 1].sum(), 1e-6)), w_fit)

    # blend strong L2 logistic at two regularization scales + svd-catboost on unique genes
    lr_strong = LogisticRegression(C=0.5, max_iter=600).fit(Z_fit, y_fit, sample_weight=w_fit)
    lr_med = LogisticRegression(C=2.0, max_iter=600).fit(Z_fit, y_fit, sample_weight=w_fit)

    svd_g = TruncatedSVD(n_components=64, random_state=seed)
    G_cb_u = np.concatenate([Xg_tr, svd_g.fit_transform(np.concatenate([norm_rows(h_mean_tr_u), norm_rows(h_std_tr_u)], axis=1))], axis=1)
    G_cb_fit = np.concatenate([G_cb_u, G_cb_u], axis=0)[m]
    cb_g = CatBoostClassifier(
        iterations=450, learning_rate=0.03, depth=4, l2_leaf_reg=18.0,
        random_seed=seed, verbose=0, thread_count=-1,
    ).fit(G_cb_fit, y_fit, sample_weight=w_fit)

    outs = []
    eps = 1e-5
    for tup in eval_tuples:
        if tup is None:
            outs.append(None)
            continue
        xg_ev, hm_ev, hs_ev = tup
        xg_s = np.clip(sc_g.transform(np.nan_to_num(xg_ev, nan=0.0)), -5.0, 5.0).astype(np.float32)
        hm_n, hs_n = norm_rows(hm_ev), norm_rows(hs_ev)
        Z_ev = np.concatenate([xg_s * 0.25, hm_n, hs_n], axis=1)
        G_cb_ev = np.concatenate([xg_s, svd_g.transform(np.concatenate([hm_n, hs_n], axis=1))], axis=1)

        p1 = lr_strong.predict_proba(Z_ev)[:, 1]
        p2 = lr_med.predict_proba(Z_ev)[:, 1]
        p3 = cb_g.predict_proba(G_cb_ev)[:, 1]
        # log-odds average (gives extra weight to full-spectrum 2581-d regularized linear models)
        l_ens = (
            0.40 * logit(np.clip(p1, eps, 1 - eps))
            + 0.35 * logit(np.clip(p2, eps, 1 - eps))
            + 0.25 * logit(np.clip(p3, eps, 1 - eps))
        )
        outs.append(expit(l_ens))
    return outs


def run_cv_suite(
    glof: pd.DataFrame,
    vecs_glof: Dict[str, np.ndarray],
    gera: pd.DataFrame,
    vecs_gera: Dict[str, np.ndarray],
    dms: pd.DataFrame | None,
    vecs_dms: Dict[str, np.ndarray] | None,
    fold_col: str = "fold_gene",
) -> Tuple[Dict[str, dict], pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """run strict 5-fold cv for jennie reproduction + signfold disentangled pairwise + gbdt suite."""
    print(f"\n=== [3] RUNNING STRICT 5-FOLD CV ({fold_col}) ===", flush=True)
    site_cols, gene_cols = split_feature_columns(glof)
    print(f"  features: {len(site_cols)} site cols, {len(gene_cols)} isolated gene cols", flush=True)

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

    oof = {
        "jennie_ref_dir": np.full(len(glof), np.nan),
        "jennie_ref_path": np.full(len(glof), np.nan),
        "gbdt_path": np.full(len(glof), np.nan),
        "pair_cond_logit": np.full(len(glof), np.nan),
        "pair_cb_rank": np.full(len(glof), np.nan),
        "gbdt_site_lgb": np.full(len(glof), np.nan),
        "gbdt_site_cat": np.full(len(glof), np.nan),
        "gbdt_site_ens": np.full(len(glof), np.nan),
        "gbdt_site_pure_wg": np.full(len(glof), np.nan),
        "gbdt_gene_prior": np.full(len(glof), np.nan),
        "gbdt_full_bayes": np.full(len(glof), np.nan),
    }
    gera_preds = {k: np.zeros(len(gera), dtype=np.float64) for k in oof}
    dms_preds = {k: np.zeros(len(dms), dtype=np.float64) for k in oof} if dms is not None else None

    h_prot_g = vecs_glof["h_prot_mean"].astype(np.float32)
    h_std_g = vecs_glof["h_prot_std"].astype(np.float32)
    h_prot_gera = vecs_gera["h_prot_mean"].astype(np.float32)
    h_std_gera = vecs_gera["h_prot_std"].astype(np.float32)
    h_prot_dms = vecs_dms["h_prot_mean"].astype(np.float32) if vecs_dms is not None else None
    h_std_dms = vecs_dms["h_prot_std"].astype(np.float32) if vecs_dms is not None else None

    # use protein-CENTERED site embeddings (h_wt_site - h_prot_mean) so global gene identity is purged!
    hc_g = vecs_glof["h_wt_centered"].astype(np.float32)
    dh_site_g = vecs_glof["dh_site"].astype(np.float32)
    dh_3d_g = vecs_glof["dh_3d"].astype(np.float32)

    hc_gera = vecs_gera["h_wt_centered"].astype(np.float32)
    dh_site_gera = vecs_gera["dh_site"].astype(np.float32)
    dh_3d_gera = vecs_gera["dh_3d"].astype(np.float32)

    if vecs_dms is not None:
        hc_dms = vecs_dms["h_wt_centered"].astype(np.float32)
        dh_site_dms = vecs_dms["dh_site"].astype(np.float32)
        dh_3d_dms = vecs_dms["dh_3d"].astype(np.float32)

    # map dms genes to strictly unseen folds
    dms_gene_to_fold = {}
    if dms is not None:
        for dg in dms["gene_symbol"].unique():
            mg = glof["GENE_SYMBOL"] == dg
            if mg.any():
                dms_gene_to_fold[dg] = int(glof.loc[mg, fold_col].iloc[0])

    for f in range(5):
        tr = folds != f
        te = folds == f
        tr_dir = tr & m_path_all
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

        # --- Fit STRICTLY IN-FOLD SVD on PROTEIN-CENTERED site & 3D perturbation vectors ---
        svd_hc = TruncatedSVD(n_components=32, random_state=42 + f).fit(hc_g[tr_dir])
        svd_dh = TruncatedSVD(n_components=32, random_state=42 + f).fit(dh_site_g[tr_dir])
        svd_3d = TruncatedSVD(n_components=32, random_state=42 + f).fit(dh_3d_g[tr_dir])

        def build_site_mat(X_sc, hc, dh, d3):
            return np.concatenate([
                X_sc,
                svd_hc.transform(hc),
                svd_dh.transform(dh),
                svd_3d.transform(d3),
            ], axis=1).astype(np.float32)

        Xs_tr_all = build_site_mat(X_site_all[tr], hc_g[tr], dh_site_g[tr], dh_3d_g[tr])
        Xs_te_all = build_site_mat(X_site_all[te], hc_g[te], dh_site_g[te], dh_3d_g[te])
        Xs_tr_dir = build_site_mat(X_site_all[tr_dir], hc_g[tr_dir], dh_site_g[tr_dir], dh_3d_g[tr_dir])
        Xs_gera = build_site_mat(X_site_gera, hc_gera, dh_site_gera, dh_3d_gera)
        Xs_dms = build_site_mat(X_site_dms, hc_dms, dh_site_dms, dh_3d_dms) if dms is not None else None

        # --- 1. Pathogenicity Head (Pathogenic vs Neutral, strictly standalone!) ---
        clf_path = lgb.LGBMClassifier(
            n_estimators=650, learning_rate=0.04, num_leaves=47, min_child_samples=40,
            subsample=0.8, colsample_bytree=0.7, reg_lambda=2.0, random_state=42 + f, n_jobs=-1, verbose=-1,
        )
        clf_path.fit(Xs_tr_all, y_path_all[tr])
        oof["gbdt_path"][te] = clf_path.predict_proba(Xs_te_all)[:, 1]
        gera_preds["gbdt_path"] += clf_path.predict_proba(Xs_gera)[:, 1] / 5.0

        # --- 2A. Provably Gene-Unconfounded Within-Gene Pairwise Ranking Experts ---
        lr_outs, cb_outs = fit_within_gene_pairwise_experts(
            Xs_tr_dir, y_dir_all[tr_dir], genes[tr_dir],
            [Xs_te_all, Xs_gera, Xs_dms], seed=42 + f,
        )
        oof["pair_cond_logit"][te] = lr_outs[0]
        oof["pair_cb_rank"][te] = cb_outs[0]
        gera_preds["pair_cond_logit"] += lr_outs[1] / 5.0
        gera_preds["pair_cb_rank"] += cb_outs[1] / 5.0

        # --- 2B. Centered-Embedding Gene-Balanced Site GBDTs (LightGBM + CatBoost) ---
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

        clf_site_cat = CatBoostClassifier(
            iterations=700, learning_rate=0.035, depth=6, l2_leaf_reg=8.0,
            random_seed=200 + f, verbose=0, thread_count=-1,
        )
        clf_site_cat.fit(Xs_tr_dir, y_dir_all[tr_dir], sample_weight=w_dir_tr)
        p_sc_te = clf_site_cat.predict_proba(Xs_te_all)[:, 1]
        oof["gbdt_site_cat"][te] = p_sc_te
        gera_preds["gbdt_site_cat"] += clf_site_cat.predict_proba(Xs_gera)[:, 1] / 5.0

        # --- 3. Full-Spectrum 2,581-dim Isolated Gene-Context Prior (1 row per unique gene!) ---
        tr_path_df = glof.loc[tr_dir, ["GENE_SYMBOL", "y"]].copy()
        tr_path_df["idx"] = np.where(tr_dir)[0]
        gene_agg = tr_path_df.groupby("GENE_SYMBOL").agg(
            n_gof=("y", lambda s: int((s == 2).sum())),
            n_lof=("y", lambda s: int((s == 1).sum())),
            first_idx=("idx", "first"),
        ).reset_index()
        gof_frac = (gene_agg["n_gof"] / (gene_agg["n_gof"] + gene_agg["n_lof"])).to_numpy(dtype=np.float64)
        g_idx = gene_agg["first_idx"].to_numpy()

        gp_outs = fit_full_spectrum_gene_prior(
            X_gene_all[g_idx], h_prot_g[g_idx], h_std_g[g_idx], gof_frac,
            [
                (X_gene_all[te], h_prot_g[te], h_std_g[te]),
                (X_gene_gera, h_prot_gera, h_std_gera),
                (X_gene_dms, h_prot_dms, h_std_dms) if dms is not None else None,
            ],
            seed=300 + f,
        )
        oof["gbdt_gene_prior"][te] = gp_outs[0]
        gera_preds["gbdt_gene_prior"] += gp_outs[1] / 5.0

        # dms strictly unseen fold assignment (zero gene overlap!)
        if dms is not None:
            p_dm_path = clf_path.predict_proba(Xs_dms)[:, 1]
            p_dm_sl = clf_site_lgb.predict_proba(Xs_dms)[:, 1]
            p_dm_sc = clf_site_cat.predict_proba(Xs_dms)[:, 1]
            for dg in dms["gene_symbol"].unique():
                m_dg = (dms["gene_symbol"] == dg).to_numpy()
                if dg in dms_gene_to_fold:
                    if dms_gene_to_fold[dg] == f:
                        dms_preds["gbdt_path"][m_dg] = p_dm_path[m_dg]
                        dms_preds["gbdt_site_lgb"][m_dg] = p_dm_sl[m_dg]
                        dms_preds["gbdt_site_cat"][m_dg] = p_dm_sc[m_dg]
                        dms_preds["pair_cond_logit"][m_dg] = lr_outs[2][m_dg]
                        dms_preds["pair_cb_rank"][m_dg] = cb_outs[2][m_dg]
                        dms_preds["gbdt_gene_prior"][m_dg] = gp_outs[2][m_dg]
                else:
                    dms_preds["gbdt_path"][m_dg] += p_dm_path[m_dg] / 5.0
                    dms_preds["gbdt_site_lgb"][m_dg] += p_dm_sl[m_dg] / 5.0
                    dms_preds["gbdt_site_cat"][m_dg] += p_dm_sc[m_dg] / 5.0
                    dms_preds["pair_cond_logit"][m_dg] += lr_outs[2][m_dg] / 5.0
                    dms_preds["pair_cb_rank"][m_dg] += cb_outs[2][m_dg] / 5.0
                    dms_preds["gbdt_gene_prior"][m_dg] += gp_outs[2][m_dg] / 5.0

    # --- 4. Nested Out-of-Fold Calibrated Ensembles (Pure Within-Gene, Site Ensemble, Full Bayes) ---
    eps = 1e-5
    def zstd(a: np.ndarray, ref_m: np.ndarray) -> np.ndarray:
        mu = float(np.nanmean(a[ref_m]))
        sd = max(float(np.nanstd(a[ref_m])), 1e-6)
        return (a - mu) / sd

    l_sl = logit(np.clip(oof["gbdt_site_lgb"], eps, 1 - eps))
    l_sc = logit(np.clip(oof["gbdt_site_cat"], eps, 1 - eps))
    l_gp = logit(np.clip(oof["gbdt_gene_prior"], eps, 1 - eps))
    s_pr = oof["pair_cond_logit"]
    s_cb = oof["pair_cb_rank"]
    s_zs = glof["biophys_gof_index_zs"].to_numpy(dtype=np.float64)

    l_sl_g = logit(np.clip(gera_preds["gbdt_site_lgb"], eps, 1 - eps))
    l_sc_g = logit(np.clip(gera_preds["gbdt_site_cat"], eps, 1 - eps))
    l_gp_g = logit(np.clip(gera_preds["gbdt_gene_prior"], eps, 1 - eps))
    s_pr_g = gera_preds["pair_cond_logit"]
    s_cb_g = gera_preds["pair_cb_rank"]
    s_zs_g = gera["biophys_gof_index_zs"].to_numpy(dtype=np.float64)

    for f in range(5):
        tr_d = (folds != f) & m_path_all
        te = folds == f
        tr_bi = tr_d & glof["is_bidir_gene"].to_numpy()

        # standardize pairwise ranker outputs inside training fold
        mu_pr, sd_pr = float(s_pr[tr_d].mean()), max(float(s_pr[tr_d].std()), 1e-6)
        mu_cb, sd_cb = float(s_cb[tr_d].mean()), max(float(s_cb[tr_d].std()), 1e-6)
        mu_zs, sd_zs = float(s_zs[tr_d].mean()), max(float(s_zs[tr_d].std()), 1e-6)

        z_pr = (s_pr - mu_pr) / sd_pr
        z_cb = (s_cb - mu_cb) / sd_cb
        z_zs = (s_zs - mu_zs) / sd_zs

        z_pr_g = (s_pr_g - mu_pr) / sd_pr
        z_cb_g = (s_cb_g - mu_cb) / sd_cb
        z_zs_g = (s_zs_g - mu_zs) / sd_zs

        # pure within-gene unconfounded ensemble (pairwise conditional logit + catboost pairlogit + zero-shot physics!)
        X_pw_all = np.column_stack([z_pr, z_cb, z_zs])
        X_pw_g = np.column_stack([z_pr_g, z_cb_g, z_zs_g])
        cal_pw = LogisticRegression(C=0.5).fit(X_pw_all[tr_bi], y_dir_all[tr_bi])
        oof["gbdt_site_pure_wg"][te] = cal_pw.predict_proba(X_pw_all[te])[:, 1]
        gera_preds["gbdt_site_pure_wg"] += cal_pw.predict_proba(X_pw_g)[:, 1] / 5.0

        # combined gene-invariant site ensemble (centered gbdt + pairwise rankers + zero-shot physics)
        X_site_ens = np.column_stack([l_sl, l_sc, z_pr, z_cb, z_zs])
        X_site_ens_g = np.column_stack([l_sl_g, l_sc_g, z_pr_g, z_cb_g, z_zs_g])
        cal_se = LogisticRegression(C=0.5).fit(X_site_ens[tr_d], y_dir_all[tr_d])
        oof["gbdt_site_ens"][te] = cal_se.predict_proba(X_site_ens[te])[:, 1]
        gera_preds["gbdt_site_ens"] += cal_se.predict_proba(X_site_ens_g)[:, 1] / 5.0

        # full bayes factorized fusion (site ensemble + pairwise + full-spectrum gene prior!)
        X_full = np.column_stack([l_sl, l_sc, z_pr, z_cb, z_zs, l_gp])
        X_full_g = np.column_stack([l_sl_g, l_sc_g, z_pr_g, z_cb_g, z_zs_g, l_gp_g])
        cal_full = LogisticRegression(C=0.5).fit(X_full[tr_d], y_dir_all[tr_d])
        oof["gbdt_full_bayes"][te] = cal_full.predict_proba(X_full[te])[:, 1]
        gera_preds["gbdt_full_bayes"] += cal_full.predict_proba(X_full_g)[:, 1] / 5.0

        if dms is not None:
            l_sl_d = logit(np.clip(dms_preds["gbdt_site_lgb"], eps, 1 - eps))
            l_sc_d = logit(np.clip(dms_preds["gbdt_site_cat"], eps, 1 - eps))
            l_gp_d = logit(np.clip(dms_preds["gbdt_gene_prior"], eps, 1 - eps))
            z_pr_d = (dms_preds["pair_cond_logit"] - mu_pr) / sd_pr
            z_cb_d = (dms_preds["pair_cb_rank"] - mu_cb) / sd_cb
            z_zs_d = (dms["biophys_gof_index_zs"].to_numpy(dtype=np.float64) - mu_zs) / sd_zs
            dms_preds["gbdt_site_pure_wg"] += cal_pw.predict_proba(np.column_stack([z_pr_d, z_cb_d, z_zs_d]))[:, 1] / 5.0
            dms_preds["gbdt_site_ens"] += cal_se.predict_proba(np.column_stack([l_sl_d, l_sc_d, z_pr_d, z_cb_d, z_zs_d]))[:, 1] / 5.0
            dms_preds["gbdt_full_bayes"] += cal_full.predict_proba(np.column_stack([l_sl_d, l_sc_d, z_pr_d, z_cb_d, z_zs_d, l_gp_d]))[:, 1] / 5.0

    # --- Summarize all metrics cleanly ---
    summary = {}
    y_dir_path = y_dir_all[m_path_all]
    genes_path = genes[m_path_all]
    y_ga = (gera["y"].to_numpy() == 2).astype(int)
    m_gu = ~gera["in_glof_gene"].to_numpy()

    print(f"\n  === CV SUMMARY ({fold_col}) ===", flush=True)
    for mname, path_key, dir_key in [
        ("JENNIE_repro (WT-mean GBDT)", "jennie_ref_path", "jennie_ref_dir"),
        ("SignFold-GenePrior-2581d", "gbdt_path", "gbdt_gene_prior"),
        ("SignFold-Pairwise-CondLogit", "gbdt_path", "pair_cond_logit"),
        ("SignFold-Pairwise-CatRank", "gbdt_path", "pair_cb_rank"),
        ("SignFold-PureWithinGene-Ens", "gbdt_path", "gbdt_site_pure_wg"),
        ("SignFold-GBDT-Site-Centered", "gbdt_path", "gbdt_site_ens"),
        ("SignFold-GBDT-FullBayes", "gbdt_path", "gbdt_full_bayes"),
    ]:
        p_auc = safe_auc(y_path_all, oof[path_key])
        p_ap = safe_auprc(y_path_all, oof[path_key])
        d_auc, d_lo, d_hi = bootstrap_auc_ci(y_dir_path, oof[dir_key][m_path_all], n_boot=500)
        d_ap = safe_auprc(y_dir_path, oof[dir_key][m_path_all])
        wg = evaluate_within_gene_bidirectional(y_dir_path, oof[dir_key][m_path_all], genes_path)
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

    sig_full_vs_jennie = paired_bootstrap_auc_diff(
        y_dir_path, oof["gbdt_full_bayes"][m_path_all], oof["jennie_ref_dir"][m_path_all]
    )
    summary["paired_tests"] = {"full_bayes_vs_jennie_all_dir": sig_full_vs_jennie}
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
