"""signfold v4.0 step 1: benchmark the exact shipped production model on the same
401 unseen genes and all untouched external cohorts (comparing shipped single-model
predictions directly against the 5-fold cv ensemble), perform the complete
calibration and confident-error post-mortem (v3.0 mondrian singletons vs v3.1
gene-clustered selective precision control), and verify live end-to-end clinical
inference on all 8 bidirectional pairs.
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import requests
import torch
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from tqdm import tqdm

warnings.filterwarnings("ignore")

for cand in ["/content/project/src", str(Path(__file__).resolve().parents[2] / "src")]:
    if os.path.isdir(cand) and cand not in sys.path:
        sys.path.insert(0, cand)

from signfold.conformal import MondrianConformalCalibrator, SelectiveRiskCalibrator
from signfold.metrics import (
    evaluate_within_gene_bidirectional,
    expected_calibration_error,
    paired_gene_cluster_bootstrap_auc_diff,
    paired_gene_cluster_bootstrap_metric_diff,
    paired_within_gene_comparison,
    safe_auc,
    safe_auprc,
)
from signfold.predictor import SignFoldPredictor

WORK = Path("/content/work_v4")
INP = WORK / "inputs"
OUT = WORK / "results"
CACHE = WORK / "cache"
REP_DIR = OUT / "reports"
ARTIFACT_DIR = Path("/content/project/artifacts/models")

for d in (WORK, INP, OUT, CACHE, REP_DIR):
    d.mkdir(parents=True, exist_ok=True)


def fetch_uniprot_sequences(uids: List[str], cache_file: Path) -> Dict[str, str]:
    """fetch canonical uniprot sequences in parallel batches with local json cache."""
    seqs: Dict[str, str] = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    missing = [u for u in sorted(set(uids)) if u and u not in seqs]
    if not missing:
        return seqs

    print(f"  fetching {len(missing)} canonical sequences from uniprot rest...", flush=True)

    def fetch_batch(batch: List[str]) -> Dict[str, str]:
        q = " OR ".join(f"accession:{u}" for u in batch)
        out: Dict[str, str] = {}
        try:
            r = requests.get(
                "https://rest.uniprot.org/uniprotkb/search",
                params={"query": q, "format": "tsv", "fields": "accession,sequence", "size": len(batch) + 5},
                timeout=45,
            )
            if r.status_code == 200:
                for line in r.text.strip().splitlines()[1:]:
                    parts = line.split("\t")
                    if len(parts) >= 2 and parts[1].strip():
                        out[parts[0].strip()] = parts[1].strip()
        except Exception:
            pass
        # individual fallback for any secondary/merged accession missed by batch query
        for u in batch:
            if u not in out:
                try:
                    r2 = requests.get(f"https://rest.uniprot.org/uniprotkb/{u}.fasta", timeout=20)
                    if r2.status_code == 200 and r2.text.startswith(">"):
                        seq_s = "".join(l.strip() for l in r2.text.splitlines()[1:])
                        if seq_s:
                            out[u] = seq_s
                except Exception:
                    pass
        return out

    batches = [missing[i:i + 40] for i in range(0, len(missing), 40)]
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(fetch_batch, b) for b in batches]
        for f in as_completed(futs):
            seqs.update(f.result())

    cache_file.write_text(json.dumps(seqs))
    print(f"  resolved sequences for {sum(1 for u in uids if u in seqs)}/{len(set(uids))} proteins", flush=True)
    return seqs


@torch.inference_mode()
def extract_protein_esm2_mean_std(
    uids: List[str],
    seqs: Dict[str, str],
    out_npz: Path,
    device: torch.device,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """compute exact full-length tiled esm-2 650m mean/std embeddings matching predictor._predict_variant_v3."""
    emb_map: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    if out_npz.exists():
        z = np.load(out_npz, allow_pickle=False)
        for i, u in enumerate(z["uids"]):
            emb_map[str(u)] = (z["mean_emb"][i].astype(np.float32), z["std_emb"][i].astype(np.float32))

    todo = [u for u in sorted(set(uids)) if u in seqs and u not in emb_map]
    if todo:
        print(f"  computing full-length tiled esm-2 650m embeddings for {len(todo)} proteins on {device}...", flush=True)
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        esm_name = "facebook/esm2_t33_650M_UR50D"
        tok = AutoTokenizer.from_pretrained(esm_name)
        model = AutoModelForMaskedLM.from_pretrained(
            esm_name, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32
        ).to(device).eval()

        for uid in tqdm(todo, desc="ESM-2 650M prot emb"):
            seq = seqs[uid]
            L = len(seq)
            win, stride = 512, 384
            starts = [0] if L <= win else list(range(0, max(1, L - win + 1), stride))
            if L > win and starts[-1] + win < L:
                starts.append(L - win)
            h_sum = np.zeros((L, 1280), dtype=np.float32)
            cnt = np.zeros(L, dtype=np.float32)
            for st in starts:
                en = min(L, st + win)
                enc = tok([seq[st:en]], return_tensors="pt", add_special_tokens=True)
                enc = {k: v.to(device) for k, v in enc.items()}
                out = model(**enc, output_hidden_states=True)
                Lw = en - st
                h_sum[st:en] += out.hidden_states[-1][0, 1:1 + Lw].float().cpu().numpy()
                cnt[st:en] += 1.0
            h_full = h_sum / np.maximum(cnt[:, None], 1.0)
            emb_map[uid] = (h_full.mean(axis=0).astype(np.float32), h_full.std(axis=0).astype(np.float32))

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        all_u = sorted(emb_map.keys())
        np.savez_compressed(
            out_npz,
            uids=np.array(all_u),
            mean_emb=np.stack([emb_map[u][0].astype(np.float16) for u in all_u]),
            std_emb=np.stack([emb_map[u][1].astype(np.float16) for u in all_u]),
        )
    return emb_map


def score_dataframe_with_shipped_predictor(
    pred: SignFoldPredictor,
    df: pd.DataFrame,
    emb_map: Dict[str, Tuple[np.ndarray, np.ndarray]],
    desc: str,
) -> pd.DataFrame:
    """score every row via the exact shipped SignFoldPredictor.predict_v3_from_features code path."""
    zero = np.zeros(1280, dtype=np.float32)
    out_cols = {
        "ship_path": [], "ship_wg": [], "ship_site": [],
        "ship_full_nogn": [], "ship_full": [],
        "ship_gp_nogn": [], "ship_gp_full": [],
        "ship_call_10": [], "ship_sel_dir_10": [], "ship_path_call": [],
        "ship_dir_priority": [], "ship_mondrian_set_10": [],
    }
    site_cols = pred.site_cols
    prot_cols = pred.prot_cols
    gn_cols = pred.gnomad_cols

    # pre-extract dictionaries cleanly for exact call parity with production cli
    site_present = [c for c in site_cols if c in df.columns]
    prot_present = [c for c in prot_cols if c in df.columns]
    gn_present = [c for c in gn_cols if c in df.columns]

    for row in tqdm(df.itertuples(index=False), total=len(df), desc=desc):
        rdict = row._asdict()
        uid = str(rdict.get("uniprot_id", ""))
        gene = str(rdict.get("gene", rdict.get("GENE_SYMBOL", "")))
        ref_aa = str(rdict.get("ref_aa", rdict.get("PROTEIN_REF", "A")))
        alt_aa = str(rdict.get("alt_aa", rdict.get("PROTEIN_ALT", "V")))
        pos = int(rdict.get("pos", rdict.get("AA_POSITION", 1)))

        sf = {c: float(rdict[c]) for c in site_present}
        pf = {c: float(rdict[c]) for c in prot_present}
        gf = {c: float(rdict[c]) for c in gn_present} if gn_present else None
        hm, hs = emb_map.get(uid, (zero, zero))

        res = pred.predict_v3_from_features(
            site_feat_dict=sf,
            prot_feat_dict=pf,
            h_prot_mean=hm,
            h_prot_std=hs,
            ref_aa=ref_aa,
            pos=pos,
            alt_aa=alt_aa,
            gene=gene,
            uniprot_id=uid,
            gnomad_feat_dict=gf,
            alpha=0.10,
        )
        out_cols["ship_path"].append(res["p_pathogenic"])
        out_cols["ship_wg"].append(res["p_gof_within_gene"])
        out_cols["ship_site"].append(res["p_gof_site"])
        out_cols["ship_full_nogn"].append(res["p_gof_full_no_gnomad"])
        out_cols["ship_full"].append(res["p_gof_full"])
        out_cols["ship_gp_nogn"].append(res["p_gof_gene_prior_no_gnomad"])
        out_cols["ship_gp_full"].append(res["p_gof_gene_prior"])
        out_cols["ship_call_10"].append(res["conformal_call"])
        out_cols["ship_sel_dir_10"].append(res["selective_direction_call"])
        out_cols["ship_path_call"].append(res["pathogenicity_call"])
        out_cols["ship_dir_priority"].append(res["direction_priority"])
        out_cols["ship_mondrian_set_10"].append(",".join(res["mondrian_coverage_set"]))

    res_df = df.copy()
    for k, v in out_cols.items():
        res_df[k] = v
    return res_df


def calibration_and_selective_audit(
    y: np.ndarray,
    p: np.ndarray,
    genes: np.ndarray,
    mondrian_cals: Dict[str, MondrianConformalCalibrator],
    selective_cals: Dict[str, SelectiveRiskCalibrator],
    label: str,
) -> Dict[str, Any]:
    """compute full reliability bins, ece, brier, and mondrian-vs-selective precision comparison."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=np.float64)
    genes = np.asarray(genes)

    bins_edges = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.65, 1.01]
    rel_bins = []
    for lo, hi in zip(bins_edges[:-1], bins_edges[1:]):
        m = (p >= lo) & (p < hi)
        if m.any():
            rel_bins.append({
                "bin": f"[{lo:.2f}, {min(hi, 1.0):.2f})",
                "n_variants": int(m.sum()),
                "n_genes": int(len(np.unique(genes[m]))),
                "mean_pred": round(float(p[m].mean()), 4),
                "empirical_gof_rate": round(float(y[m].mean()), 4),
                "calibration_gap": round(float(p[m].mean() - y[m].mean()), 4),
            })

    mon_eval = {}
    sel_eval = {}
    for k in sorted(mondrian_cals.keys()):
        mon_eval[k] = mondrian_cals[k].evaluate(y, p)
    for k in sorted(selective_cals.keys()):
        sel_eval[k] = selective_cals[k].evaluate(y, p)

    # also report empirical gof enrichment above the elevated priority threshold (p >= 0.47)
    m_hi = p >= 0.47
    hi_gof = {
        "threshold": 0.47,
        "n_variants": int(m_hi.sum()),
        "n_genes": int(len(np.unique(genes[m_hi]))) if m_hi.any() else 0,
        "empirical_gof_ppv": round(float(y[m_hi].mean()), 4) if m_hi.any() else None,
        "gof_recall": round(float((m_hi & (y == 1)).sum() / max(int((y == 1).sum()), 1)), 4),
    }

    out = {
        "cohort": label,
        "n_variants": int(len(y)),
        "n_gof": int(y.sum()),
        "n_genes": int(len(np.unique(genes))),
        "base_gof_rate": round(float(y.mean()), 4),
        "mean_pred_p": round(float(p.mean()), 4),
        "max_pred_p": round(float(p.max()), 4),
        "ece_10bin": round(float(expected_calibration_error(y, p, n_bins=10)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "reliability_bins": rel_bins,
        "v3_0_mondrian_singletons": mon_eval,
        "v3_1_selective_precision": sel_eval,
        "high_gof_priority_p47": hi_gof,
    }
    m10 = mon_eval.get("alpha_0.10", {})
    s10 = sel_eval.get("alpha_0.10", {})
    print(
        f"  [CAL {label}] n={len(y)} ({len(np.unique(genes))}g, base={y.mean():.3f}) | "
        f"ECE={out['ece_10bin']:.4f} Brier={out['brier']:.4f} | "
        f"v3.0 Mondrian@0.10 GOF_PPV={m10.get('gof_precision_called')} LOF_PPV={m10.get('lof_precision_called')} | "
        f"v3.1 Selective@0.10 LOF_PPV={s10.get('lof_precision_called')} (n={s10.get('n_called_lof')}) GOF_called={s10.get('n_called_gof')}",
        flush=True,
    )
    return out


def eval_direction_cohort_shipped_vs_cv(
    sub: pd.DataFrame,
    title: str,
    has_logofunc: bool = False,
    has_am: bool = True,
) -> Dict[str, Any]:
    """benchmark the exact shipped model vs 5-fold cv and all published baselines with gene-level tests."""
    y = sub["y_dir"].to_numpy(dtype=int)
    g = sub["gene"].to_numpy()
    models = {
        "Actual_JENNIE": sub["jennie_dir"].to_numpy(dtype=np.float64),
        "ProteinMPNN_ctx_LLR": sub["mpnn_ctx_llr"].to_numpy(dtype=np.float64),
        "ThermoMPNN_neg_ddG": -sub["ddg_pred"].to_numpy(dtype=np.float64),
        "SaProt_LLR": sub["saprot_llr"].to_numpy(dtype=np.float64),
        "ESM2_LLR": sub["esm2_wt_llr"].to_numpy(dtype=np.float64),
        "AF2_neg_pLDDT": -sub["plddt"].to_numpy(dtype=np.float64),
        "CV5_SignFold_WithinGene": sub["sf3_wg"].to_numpy(dtype=np.float64),
        "CV5_SignFold_Site": sub["sf3_site"].to_numpy(dtype=np.float64),
        "CV5_SignFold_Full_NoGnomAD": sub["sf3_full_nogn"].to_numpy(dtype=np.float64),
        "CV5_SignFold_Full": sub["sf3_full"].to_numpy(dtype=np.float64),
        "Shipped_SignFold_WithinGene": sub["ship_wg"].to_numpy(dtype=np.float64),
        "Shipped_SignFold_Site": sub["ship_site"].to_numpy(dtype=np.float64),
        "Shipped_SignFold_Full_NoGnomAD": sub["ship_full_nogn"].to_numpy(dtype=np.float64),
        "Shipped_SignFold_Full": sub["ship_full"].to_numpy(dtype=np.float64),
    }
    if has_am and "am_score" in sub.columns:
        models["AlphaMissense"] = sub["am_score"].to_numpy(dtype=np.float64)
    if has_logofunc and "logofunc_dir" in sub.columns:
        models["Official_LoGoFunc"] = sub["logofunc_dir"].to_numpy(dtype=np.float64)

    g_counts = pd.Series(g).map(pd.Series(g).value_counts()).to_numpy(dtype=np.float64)
    w_eq = 1.0 / np.maximum(g_counts, 1.0)
    scores = {}
    for k, s in models.items():
        ok = np.isfinite(s)
        eq_auc = float(roc_auc_score(y[ok], s[ok], sample_weight=w_eq[ok])) if (ok.sum() > 2 and len(np.unique(y[ok])) == 2) else float("nan")
        eq_ap = float(average_precision_score(y[ok], s[ok], sample_weight=w_eq[ok])) if (ok.sum() > 2 and len(np.unique(y[ok])) == 2) else float("nan")
        scores[k] = {
            "auroc": round(safe_auc(y, s), 4),
            "auprc": round(safe_auprc(y, s), 4),
            "eq_gene_auroc": round(eq_auc, 4),
            "eq_gene_auprc": round(eq_ap, 4),
        }

    # exact parity / mismatch telemetry between shipped model and 5-fold cv ensemble
    ship_vs_cv = {}
    for suf in ("WithinGene", "Site", "Full_NoGnomAD", "Full"):
        a = models[f"Shipped_SignFold_{suf}"]
        b = models[f"CV5_SignFold_{suf}"]
        ship_vs_cv[suf] = {
            "shipped_auroc": scores[f"Shipped_SignFold_{suf}"]["auroc"],
            "cv5_auroc": scores[f"CV5_SignFold_{suf}"]["auroc"],
            "delta_auroc": round(scores[f"Shipped_SignFold_{suf}"]["auroc"] - scores[f"CV5_SignFold_{suf}"]["auroc"], 4),
            "shipped_eq_auroc": scores[f"Shipped_SignFold_{suf}"]["eq_gene_auroc"],
            "cv5_eq_auroc": scores[f"CV5_SignFold_{suf}"]["eq_gene_auroc"],
            "delta_eq_auroc": round(scores[f"Shipped_SignFold_{suf}"]["eq_gene_auroc"] - scores[f"CV5_SignFold_{suf}"]["eq_gene_auroc"], 4),
            "shipped_auprc": scores[f"Shipped_SignFold_{suf}"]["auprc"],
            "cv5_auprc": scores[f"CV5_SignFold_{suf}"]["auprc"],
            "pearson_r": round(float(np.corrcoef(a, b)[0, 1]), 4),
            "mean_abs_diff": round(float(np.mean(np.abs(a - b))), 4),
            "max_abs_diff": round(float(np.max(np.abs(a - b))), 4),
        }

    print(f"\n  [{title}] n={len(sub)} (GOF={int(y.sum())}), genes={sub['gene'].nunique()}", flush=True)
    for k in [
        "Shipped_SignFold_Full", "CV5_SignFold_Full", "Shipped_SignFold_Full_NoGnomAD",
        "Shipped_SignFold_Site", "Actual_JENNIE", "Official_LoGoFunc",
        "ProteinMPNN_ctx_LLR", "SaProt_LLR", "ESM2_LLR", "AlphaMissense",
    ]:
        if k in scores:
            v = scores[k]
            print(f"    {k:32s} | AUROC={v['auroc']:.4f} (eqG={v['eq_gene_auroc']:.4f}) | AUPRC={v['auprc']:.4f} (eqG={v['eq_gene_auprc']:.4f})", flush=True)

    refs = ["CV5_SignFold_Full", "Actual_JENNIE", "ProteinMPNN_ctx_LLR", "SaProt_LLR", "ESM2_LLR"]
    if "Official_LoGoFunc" in models:
        refs.insert(2, "Official_LoGoFunc")
    if "AlphaMissense" in models:
        refs.append("AlphaMissense")

    tests, tests_ap, tests_eq, tests_eqp = {}, {}, {}, {}
    for m1 in ("Shipped_SignFold_Full", "Shipped_SignFold_Full_NoGnomAD"):
        for m2 in refs:
            if m1 == "Shipped_SignFold_Full_NoGnomAD" and m2 not in ("Actual_JENNIE", "Official_LoGoFunc", "ProteinMPNN_ctx_LLR"):
                continue
            t = paired_gene_cluster_bootstrap_auc_diff(y, models[m1], models[m2], g, n_boot=3000, seed=42)
            t_ap = paired_gene_cluster_bootstrap_metric_diff(y, models[m1], models[m2], g, metric="auprc", equal_gene_weight=False, n_boot=1500, seed=43)
            t_eq = paired_gene_cluster_bootstrap_metric_diff(y, models[m1], models[m2], g, metric="auroc", equal_gene_weight=True, n_boot=3000, seed=44)
            t_eqp = paired_gene_cluster_bootstrap_metric_diff(y, models[m1], models[m2], g, metric="auprc", equal_gene_weight=True, n_boot=1500, seed=45)
            tests[f"{m1}_vs_{m2}"] = t
            tests_ap[f"{m1}_vs_{m2}"] = t_ap
            tests_eq[f"{m1}_vs_{m2}"] = t_eq
            tests_eqp[f"{m1}_vs_{m2}"] = t_eqp
            print(
                f"    {m1:30s} vs {m2:20s} | dAUC={t['delta']:+.4f} (p={t['p_value']:.4f}) | "
                f"eqG_dAUC={t_eq['delta']:+.4f} [{t_eq['ci_low']:+.4f},{t_eq['ci_high']:+.4f}] (p={t_eq['p_value']:.4f}) | "
                f"dAP={t_ap['delta']:+.4f} (p={t_ap['p_value']:.4f})",
                flush=True,
            )

    return {
        "n_variants": int(len(sub)),
        "n_gof": int(y.sum()),
        "n_genes": int(sub["gene"].nunique()),
        "scores": scores,
        "shipped_vs_cv5": ship_vs_cv,
        "gene_cluster_tests": tests,
        "gene_cluster_auprc_tests": tests_ap,
        "equal_gene_auroc_tests": tests_eq,
        "equal_gene_auprc_tests": tests_eqp,
    }


def eval_within_gene_shipped(
    sub: pd.DataFrame,
    title: str,
    min_k: int = 1,
    has_logofunc: bool = False,
) -> Dict[str, Any]:
    y = sub["y_dir"].to_numpy(dtype=int)
    g = sub["gene"].to_numpy()
    models = {
        "Actual_JENNIE": sub["jennie_dir"].to_numpy(dtype=np.float64),
        "ProteinMPNN_ctx_LLR": sub["mpnn_ctx_llr"].to_numpy(dtype=np.float64),
        "ThermoMPNN_neg_ddG": -sub["ddg_pred"].to_numpy(dtype=np.float64),
        "SaProt_LLR": sub["saprot_llr"].to_numpy(dtype=np.float64),
        "ESM2_LLR": sub["esm2_wt_llr"].to_numpy(dtype=np.float64),
        "AF2_neg_pLDDT": -sub["plddt"].to_numpy(dtype=np.float64),
        "CV5_SignFold_WithinGene": sub["sf3_wg"].to_numpy(dtype=np.float64),
        "CV5_SignFold_Site": sub["sf3_site"].to_numpy(dtype=np.float64),
        "Shipped_SignFold_WithinGene": sub["ship_wg"].to_numpy(dtype=np.float64),
        "Shipped_SignFold_Site": sub["ship_site"].to_numpy(dtype=np.float64),
        "Shipped_SignFold_Full": sub["ship_full"].to_numpy(dtype=np.float64),
    }
    if has_logofunc and "logofunc_dir" in sub.columns:
        models["Official_LoGoFunc"] = sub["logofunc_dir"].to_numpy(dtype=np.float64)

    wgs = {}
    print(f"\n  [WITHIN-GENE: {title}] (min_k={min_k})", flush=True)
    for k, s in models.items():
        ev = evaluate_within_gene_bidirectional(y, s, g, min_per_class=min_k)
        wgs[k] = {
            "n_genes": ev["n_bidir_genes"],
            "mean": ev["mean_per_gene_auroc"],
            "weighted": ev["weighted_per_gene_auroc"],
            "demeaned": ev["within_gene_demeaned_auroc"],
        }
        print(f"    {k:30s} | nG={ev['n_bidir_genes']:2d} | mean={ev['mean_per_gene_auroc']:.4f} | dm={ev['within_gene_demeaned_auroc']:.4f}", flush=True)

    refs = ["CV5_SignFold_Site", "Actual_JENNIE", "ProteinMPNN_ctx_LLR", "SaProt_LLR", "ESM2_LLR", "AF2_neg_pLDDT"]
    if "Official_LoGoFunc" in models:
        refs.insert(2, "Official_LoGoFunc")
    tests = {}
    for ref in refs:
        for cname, ckey in [("Ship_WG", "Shipped_SignFold_WithinGene"), ("Ship_Site", "Shipped_SignFold_Site")]:
            t = paired_within_gene_comparison(y, models[ckey], models[ref], g, min_per_class=min_k, n_boot=3000, seed=42)
            tests[f"{cname}_vs_{ref}"] = t
            if cname == "Ship_Site" or ref in ("Actual_JENNIE", "ProteinMPNN_ctx_LLR"):
                print(f"    {cname:10s} vs {ref:20s} | nG={t['n_genes']:2d} | delta={t['delta_mean']:+.4f} wilc_p={t['wilcoxon_p']:.4f} | dm_delta={t['demeaned_delta']:+.4f} (p={t['demeaned_p']:.4f})", flush=True)
    return {"within_gene_scores": wgs, "paired_gene_tests": tests}


def run_live_clinical_verification(pred: SignFoldPredictor) -> List[Dict[str, Any]]:
    """run live end-to-end shipped v3.1 inference on the 8 clinical bidirectional cases."""
    print("\n=== [LIVE CLINICAL VERIFICATION] EXACT SHIPPED SIGNFOLD V3.1 ON 8 CASES ===", flush=True)
    cases = [
        ("KCNJ11", "Q14654", "R201H", "GOF", "neonatal diabetes (atp-binding pocket)"),
        ("KCNJ11", "Q14654", "R301C", "LOF", "congenital hyperinsulinism (core destabilizing)"),
        ("GCK", "P35557", "V455M", "GOF", "activating hyperinsulinism (allosteric switch)"),
        ("GCK", "P35557", "F260S", "LOF", "mody2 diabetes (hydrophobic core)"),
        ("CASR", "P41180", "A116T", "GOF", "autosomal dominant hypocalcemia"),
        ("CASR", "P41180", "R185Q", "LOF", "familial hypocalciuric hypercalcemia"),
        ("BRAF", "P15056", "V600E", "GOF", "oncogenic kinase activation loop"),
        ("TP53", "P04637", "R175H", "LOF", "structural core tumor suppressor loss"),
    ]
    rows = []
    mon10 = pred.calibrators["alpha_0.10"]
    for gene, uid, var, truth, note in cases:
        html_p = REP_DIR / f"report_{gene}_{var}.html"
        res = pred.predict_variant(
            variant=var, gene=gene, uniprot_id=uid, alpha=0.10, html_out=html_p,
        )
        # record what legacy v3.0 mondrian singleton logic would have emitted for side-by-side audit
        if res["p_pathogenic"] < 0.35:
            old_call = "NEUTRAL"
        else:
            old_call = mon10.predict_sets(np.array([res["p_gof_full"]]))[2][0]
        res["legacy_v3_0_mondrian_call"] = old_call
        res["expected_mechanism"] = truth
        res["clinical_note"] = note
        rows.append(res)
        print(
            f"  {gene:7s} {var:6s} [{truth:3s}] | path={res['p_pathogenic']:.3f} ({res['pathogenicity_call']:23s}) | "
            f"wg={res['p_gof_within_gene']:.3f} site={res['p_gof_site']:.3f} full={res['p_gof_full']:.3f} | "
            f"v3.0={old_call:15s} -> v3.1={res['conformal_call']:15s} (dir={res['selective_direction_call']}, prio={res['direction_priority']})",
            flush=True,
        )
    return rows


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[signfold v4.0 step 1] benchmarking exact shipped model at {ARTIFACT_DIR} on {device}", flush=True)

    pred = SignFoldPredictor(artifact_dir=ARTIFACT_DIR, thermompnn_dir="/content/ThermoMPNN", cache_dir=CACHE)
    print(f"  loaded shipped SignFoldPredictor version={pred.version}", flush=True)

    oof = pd.read_parquet(INP / "v3_oof_glof.parquet")
    hgmd_dir = pd.read_parquet(INP / "v3_preds_hgmd_dir.parquet")
    hgmd_path = pd.read_parquet(INP / "v3_preds_hgmd_path.parquet")
    premode = pd.read_parquet(INP / "v3_preds_premode.parquet")
    dms = pd.read_parquet(INP / "v3_preds_dms.parquet")

    all_uids = sorted(
        set(hgmd_dir["uniprot_id"].dropna().astype(str))
        | set(hgmd_path["uniprot_id"].dropna().astype(str))
        | set(premode["uniprot_id"].dropna().astype(str))
        | set(dms["uniprot_id"].dropna().astype(str))
    )
    print(f"  total unique external proteins across 4 cohorts: {len(all_uids)}", flush=True)

    seqs = fetch_uniprot_sequences(all_uids, CACHE / "ext_sequences.json")
    emb_map = extract_protein_esm2_mean_std(all_uids, seqs, CACHE / "ext_esm2_mean_std.npz", device)

    # score every external cohort through the exact shipped SignFoldPredictor
    hgmd_dir_s = score_dataframe_with_shipped_predictor(pred, hgmd_dir, emb_map, "Shipped HGMD dir")
    hgmd_path_s = score_dataframe_with_shipped_predictor(pred, hgmd_path, emb_map, "Shipped HGMD path")
    premode_s = score_dataframe_with_shipped_predictor(pred, premode, emb_map, "Shipped PreMode")
    dms_s = score_dataframe_with_shipped_predictor(pred, dms, emb_map, "Shipped DMS")

    hgmd_dir_s.to_parquet(OUT / "v4_shipped_preds_hgmd_dir.parquet", index=False)
    hgmd_path_s.to_parquet(OUT / "v4_shipped_preds_hgmd_path.parquet", index=False)
    premode_s.to_parquet(OUT / "v4_shipped_preds_premode.parquet", index=False)
    dms_s.to_parquet(OUT / "v4_shipped_preds_dms.parquet", index=False)

    # construct exact 401 unseen genes and 303 non-Itan unseen genes matching v3_full_audit.json
    common_m = [
        "gene", "uniprot_id", "ref_aa", "pos", "alt_aa", "y_dir",
        "jennie_dir", "mpnn_ctx_llr", "ddg_pred", "saprot_llr", "esm2_wt_llr", "plddt", "am_score",
        "sf3_wg", "sf3_site", "sf3_full_nogn", "sf3_full",
        "ship_wg", "ship_site", "ship_full_nogn", "ship_full", "ship_path",
        "ship_call_10", "ship_sel_dir_10", "ship_path_call", "ship_dir_priority", "ship_mondrian_set_10",
    ]
    pm_non_itan = premode_s[~premode_s["data_source"].str.contains("Itan")].copy()
    pm_ckb_cancer = premode_s[premode_s["data_source"].isin(["CKB", "Cancer"])].copy()
    pm_heyne = premode_s[premode_s["data_source"] == "Heyne"].copy()

    u401 = pd.concat([
        hgmd_dir_s[~hgmd_dir_s["in_glof_gene"]][common_m],
        premode_s[~premode_s["in_glof_gene"]][common_m],
    ], ignore_index=True).drop_duplicates(subset=["uniprot_id", "ref_aa", "pos", "alt_aa"]).reset_index(drop=True)

    u303 = pd.concat([
        hgmd_dir_s[~hgmd_dir_s["in_glof_gene"]][common_m],
        pm_non_itan[~pm_non_itan["in_glof_gene"]][common_m],
    ], ignore_index=True).drop_duplicates(subset=["uniprot_id", "ref_aa", "pos", "alt_aa"]).reset_index(drop=True)

    nov_all = pd.concat([
        hgmd_dir_s[~hgmd_dir_s["in_glof_var"]][common_m],
        premode_s[~premode_s["in_glof_var"]][common_m],
    ], ignore_index=True).drop_duplicates(subset=["uniprot_id", "ref_aa", "pos", "alt_aa"]).reset_index(drop=True)

    nov_non_itan = pd.concat([
        hgmd_dir_s[~hgmd_dir_s["in_glof_var"]][common_m],
        pm_non_itan[~pm_non_itan["in_glof_var"]][common_m],
    ], ignore_index=True).drop_duplicates(subset=["uniprot_id", "ref_aa", "pos", "alt_aa"]).reset_index(drop=True)

    audit: Dict[str, Any] = {
        "shipped_version": pred.version,
        "artifact_dir": str(ARTIFACT_DIR),
        "unseen_401_all": eval_direction_cohort_shipped_vs_cv(u401, "EXACT SHIPPED vs CV5: 401 UNSEEN GENES (all pos)"),
        "unseen_401_le1020": eval_direction_cohort_shipped_vs_cv(u401[u401["pos"] <= 1020], "EXACT SHIPPED vs CV5: 401 UNSEEN GENES (pos<=1020)"),
        "unseen_303_non_itan_all": eval_direction_cohort_shipped_vs_cv(u303, "EXACT SHIPPED vs CV5: 303 NON-ITAN UNSEEN GENES"),
        "unseen_hgmd_144": eval_direction_cohort_shipped_vs_cv(hgmd_dir_s[~hgmd_dir_s["in_glof_gene"]], "EXACT SHIPPED vs CV5: HGMD 144 UNSEEN GENES"),
        "unseen_oncology_ckb_cancer": eval_direction_cohort_shipped_vs_cv(pm_ckb_cancer[~pm_ckb_cancer["in_glof_gene"]], "EXACT SHIPPED vs CV5: ONCOLOGY CKB+CANCER UNSEEN (vs LoGoFunc)", has_logofunc=True),
        "heyne_electrophysiology_all": eval_direction_cohort_shipped_vs_cv(pm_heyne, "EXACT SHIPPED vs CV5: HEYNE CHANNELS (all)", has_logofunc=True),
        "within_gene_69_all_non_glof": eval_within_gene_shipped(nov_all, "EXACT SHIPPED: 69 NON-GLOF BIDIRECTIONAL GENES", min_k=1),
        "within_gene_63_non_itan": eval_within_gene_shipped(nov_non_itan, "EXACT SHIPPED: 63 NON-ITAN NON-GLOF BIDIRECTIONAL GENES", min_k=1),
        "within_gene_non_glof_ge3": eval_within_gene_shipped(nov_all, "EXACT SHIPPED: NON-GLOF BIDIRECTIONAL (>=3/class)", min_k=3),
    }

    # pathogenicity on 141 unseen hgmd genes
    yp = hgmd_path_s["y_path"].to_numpy(dtype=int)
    gp = hgmd_path_s["gene"].to_numpy()
    pmods = {
        "Shipped_SignFold_Path": hgmd_path_s["ship_path"].to_numpy(),
        "CV5_SignFold_Path": hgmd_path_s["sf3_path"].to_numpy(),
        "Actual_JENNIE": hgmd_path_s["jennie_path"].to_numpy(),
        "AlphaMissense": hgmd_path_s["am_score"].to_numpy(),
        "SaProt_neg_LLR": -hgmd_path_s["saprot_llr"].to_numpy(),
        "ESM2_neg_LLR": -hgmd_path_s["esm2_wt_llr"].to_numpy(),
        "ProteinMPNN_neg_ctx": -hgmd_path_s["mpnn_ctx_llr"].to_numpy(),
    }
    audit["unseen_hgmd_pathogenicity_141"] = {
        "n_variants": int(len(hgmd_path_s)),
        "n_genes": int(hgmd_path_s["gene"].nunique()),
        "scores": {k: {"auroc": round(safe_auc(yp, s), 4), "auprc": round(safe_auprc(yp, s), 4)} for k, s in pmods.items()},
        "gene_cluster_tests": {
            f"Shipped_Path_vs_{m2}": paired_gene_cluster_bootstrap_auc_diff(yp, pmods["Shipped_SignFold_Path"], pmods[m2], gp, n_boot=3000, seed=42)
            for m2 in ("CV5_SignFold_Path", "Actual_JENNIE", "AlphaMissense", "SaProt_neg_LLR", "ESM2_neg_LLR")
        },
    }

    # calibration & confident-error post-mortem (GLOF OOF + exact shipped 401 unseen + exact shipped 303 non-Itan)
    print("\n=== [CALIBRATION & SELECTIVE PRECISION AUDIT] V3.0 MONDRIAN VS V3.1 SELECTIVE ===", flush=True)
    dir_oof = oof[oof["LABEL"].isin(["LOF", "GOF"])].copy()
    audit["calibration_audit"] = {
        "glof_oof": calibration_and_selective_audit(
            (dir_oof["LABEL"] == "GOF").to_numpy(dtype=int),
            dir_oof["sf3_full"].to_numpy(dtype=np.float64),
            dir_oof["GENE_SYMBOL"].to_numpy(),
            pred.calibrators,
            pred.selective_calibrators,
            "GLOF OOF (1,891 genes)",
        ),
        "shipped_401_unseen": calibration_and_selective_audit(
            u401["y_dir"].to_numpy(dtype=int),
            u401["ship_full"].to_numpy(dtype=np.float64),
            u401["gene"].to_numpy(),
            pred.calibrators,
            pred.selective_calibrators,
            "Shipped v3.1 on 401 unseen genes",
        ),
        "cv5_401_unseen": calibration_and_selective_audit(
            u401["y_dir"].to_numpy(dtype=int),
            u401["sf3_full"].to_numpy(dtype=np.float64),
            u401["gene"].to_numpy(),
            pred.calibrators,
            pred.selective_calibrators,
            "CV5 on 401 unseen genes",
        ),
        "shipped_303_non_itan": calibration_and_selective_audit(
            u303["y_dir"].to_numpy(dtype=int),
            u303["ship_full"].to_numpy(dtype=np.float64),
            u303["gene"].to_numpy(),
            pred.calibrators,
            pred.selective_calibrators,
            "Shipped v3.1 on 303 non-Itan unseen genes",
        ),
        "pathogenicity_gate_false_neutral_rates_glof_oof": {
            lbl: {
                "n": int((oof["LABEL"] == lbl).sum()),
                "frac_lt_0.35": round(float((oof.loc[oof["LABEL"] == lbl, "sf3_path"] < 0.35).mean()), 4),
                "frac_lt_0.15": round(float((oof.loc[oof["LABEL"] == lbl, "sf3_path"] < 0.15).mean()), 4),
            }
            for lbl in ("NEUTRAL", "LOF", "GOF")
        },
        "pathogenicity_gate_false_neutral_rates_401_shipped": {
            "LOF": {
                "n": int((u401["y_dir"] == 0).sum()),
                "frac_lt_0.35": round(float((u401.loc[u401["y_dir"] == 0, "ship_path"] < 0.35).mean()), 4),
                "frac_lt_0.15": round(float((u401.loc[u401["y_dir"] == 0, "ship_path"] < 0.15).mean()), 4),
            },
            "GOF": {
                "n": int((u401["y_dir"] == 1).sum()),
                "frac_lt_0.35": round(float((u401.loc[u401["y_dir"] == 1, "ship_path"] < 0.35).mean()), 4),
                "frac_lt_0.15": round(float((u401.loc[u401["y_dir"] == 1, "ship_path"] < 0.15).mean()), 4),
            },
        },
    }

    # live end-to-end clinical verification on the 8 clinical cases
    clinical_rows = run_live_clinical_verification(pred)
    audit["live_clinical_summary"] = {
        "n_cases": len(clinical_rows),
        "v3_0_confident_calls": sum(1 for r in clinical_rows if r["legacy_v3_0_mondrian_call"] in {"CONFIDENT_GOF", "CONFIDENT_LOF"}),
        "v3_0_confident_errors": sum(
            1 for r in clinical_rows
            if (r["legacy_v3_0_mondrian_call"] == "CONFIDENT_GOF" and r["expected_mechanism"] != "GOF")
            or (r["legacy_v3_0_mondrian_call"] == "CONFIDENT_LOF" and r["expected_mechanism"] != "LOF")
        ),
        "v3_1_confident_calls": sum(1 for r in clinical_rows if r["conformal_call"] in {"CONFIDENT_GOF", "CONFIDENT_LOF"}),
        "v3_1_confident_errors": sum(
            1 for r in clinical_rows
            if (r["conformal_call"] == "CONFIDENT_GOF" and r["expected_mechanism"] != "GOF")
            or (r["conformal_call"] == "CONFIDENT_LOF" and r["expected_mechanism"] != "LOF")
        ),
        "v3_1_neutral_false_negatives_on_true_gof": [
            f"{r['gene']} {r['variant']}" for r in clinical_rows if r["expected_mechanism"] == "GOF" and r["conformal_call"] == "NEUTRAL"
        ],
    }

    (OUT / "v4_shipped_401_audit.json").write_text(json.dumps(audit, indent=2))
    (OUT / "v4_live_clinical_verification.json").write_text(json.dumps(clinical_rows, indent=2))
    print(f"\nDONE v4_01! saved {OUT / 'v4_shipped_401_audit.json'} and {OUT / 'v4_live_clinical_verification.json'}", flush=True)


if __name__ == "__main__":
    main()
