"""extract 3d structural, dynamical, and contact-graph biophysics for all alphafold pdbs.

runs in parallel across colab cpu cores using src/signfold/biophysics.py and
saves per-protein feature dictionaries plus unified variant-level 3d feature
tables for glof, gerasimavicius hgmd, and proteingym dms.
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

# allow importing signfold from /content/signfold_src or repo src
for cand in ["/content/signfold_src", "/content/src", str(Path(__file__).resolve().parents[2] / "src")]:
    if os.path.isdir(cand) and cand not in sys.path:
        sys.path.insert(0, cand)

from signfold.biophysics import (
    compute_aa_substitution_features,
    extract_protein_3d_features,
    within_protein_normalize,
)

WORK = Path("/content/work")
DATA = WORK / "data"
PDB_DIR = DATA / "af2_pdb"
FEAT_DIR = WORK / "features"
PROT_3D_DIR = FEAT_DIR / "prot_3d"
FEAT_DIR.mkdir(parents=True, exist_ok=True)
PROT_3D_DIR.mkdir(parents=True, exist_ok=True)

# scalar per-residue keys to extract and normalize within each protein
SCALAR_KEYS = [
    "plddt", "plddt_w5", "plddt_w15", "plddt_grad", "plddt_shell8_mean", "plddt_shell8_std",
    "sasa", "rsa", "rsa_shell8_mean",
    "cn6", "cn8", "cn10", "cn12", "cn15", "cn8_long", "cn12_long",
    "hse_up", "hse_down", "hse_ratio", "dir_occlusion",
    "depth_to_surface", "dist_centroid_norm", "pocket_concavity",
    "phi_sin", "phi_cos", "psi_sin", "psi_cos",
    "is_helix", "is_sheet", "is_coil",
    "rel_pos", "dist_termini", "protein_len",
    "gnm_msf_slow", "gnm_hinge_strain", "gnm_mode1_amp", "gnm_prs_eff", "gnm_prs_sens",
    "graph_clustering", "graph_closeness", "graph_betweenness", "graph_pagerank", "graph_long_range_ratio",
]

# features that benefit most from gene-invariant within-protein z-score & percentile rank
NORM_KEYS = [
    "plddt", "plddt_grad", "rsa", "rsa_shell8_mean", "cn8", "cn12", "cn8_long",
    "hse_ratio", "dir_occlusion", "depth_to_surface", "dist_centroid_norm", "pocket_concavity",
    "gnm_msf_slow", "gnm_hinge_strain", "gnm_prs_eff", "gnm_prs_sens",
    "graph_clustering", "graph_closeness", "graph_betweenness", "graph_pagerank", "graph_long_range_ratio",
]


def _frag_offset(pdb_fname: str) -> int:
    """return 0-based residue offset for alphafolddb fragment filename AF-<uid>-F<k>-model_v*.pdb."""
    import re
    m = re.search(r"-F(\d+)-", pdb_fname)
    if not m:
        return 0
    k = int(m.group(1))
    return (k - 1) * 200


def process_one_protein(args: Tuple[str, List[str], int]) -> Tuple[str, bool, str]:
    """compute and cache merged per-residue 3d biophysics for one uniprot protein."""
    uid, pdb_files, seq_len = args
    out_npz = PROT_3D_DIR / f"{uid}.npz"
    if out_npz.exists() and out_npz.stat().st_size > 100:
        return uid, True, "cached"

    if not pdb_files:
        return uid, False, "no_pdb"

    # parse every available fragment; for multi-fragment long proteins, pick the tile
    # whose center is closest to each canonical residue position
    frag_feats = []
    for fn in pdb_files:
        p = PDB_DIR / fn
        if not p.exists():
            continue
        try:
            d = extract_protein_3d_features(p)
            if len(d["resnums"]) == 0:
                continue
            offset = _frag_offset(fn)
            # alphafold fragments number residues 1..1400 internally; shift by (k-1)*200
            canon_res = d["resnums"] + offset
            center = float(canon_res.min() + canon_res.max()) / 2.0
            frag_feats.append((center, canon_res, d))
        except Exception as exc:
            return uid, False, f"err:{exc}"

    if not frag_feats:
        return uid, False, "empty"

    # single fragment fast path (99% of proteins)
    if len(frag_feats) == 1:
        _, canon_res, d = frag_feats[0]
        save_dict = {
            "resnums": canon_res.astype(np.int32),
            "CA": d["CA"].astype(np.float16),
            "CB": d["CB"].astype(np.float16),
            "N": d["N"].astype(np.float16),
            "C": d["C"].astype(np.float16),
        }
        for k in SCALAR_KEYS:
            save_dict[k] = d[k].astype(np.float32)
    else:
        # merge multi-fragment coordinates and scalar features by closest fragment center
        max_pos = max(seq_len, max(int(cr.max()) for _, cr, _ in frag_feats))
        best_dist = np.full(max_pos + 1, 1e9, dtype=np.float32)
        filled = np.zeros(max_pos + 1, dtype=bool)
        merged_ca = np.zeros((max_pos + 1, 3), dtype=np.float32)
        merged_cb = np.zeros((max_pos + 1, 3), dtype=np.float32)
        merged_n = np.zeros((max_pos + 1, 3), dtype=np.float32)
        merged_c = np.zeros((max_pos + 1, 3), dtype=np.float32)
        merged_scalars = {k: np.zeros(max_pos + 1, dtype=np.float32) for k in SCALAR_KEYS}

        for center, cr, d in frag_feats:
            for idx, rpos in enumerate(cr):
                if rpos < 1 or rpos > max_pos:
                    continue
                dist_c = abs(float(rpos) - center)
                if dist_c < best_dist[rpos]:
                    best_dist[rpos] = dist_c
                    filled[rpos] = True
                    merged_ca[rpos] = d["CA"][idx]
                    merged_cb[rpos] = d["CB"][idx]
                    merged_n[rpos] = d["N"][idx]
                    merged_c[rpos] = d["C"][idx]
                    for k in SCALAR_KEYS:
                        merged_scalars[k][rpos] = d[k][idx]

        valid_res = np.where(filled)[0].astype(np.int32)
        save_dict = {
            "resnums": valid_res,
            "CA": merged_ca[valid_res].astype(np.float16),
            "CB": merged_cb[valid_res].astype(np.float16),
            "N": merged_n[valid_res].astype(np.float16),
            "C": merged_c[valid_res].astype(np.float16),
        }
        for k in SCALAR_KEYS:
            save_dict[k] = merged_scalars[k][valid_res]
        save_dict["protein_len"] = np.full(len(valid_res), float(seq_len), dtype=np.float32)

    # compute gene-invariant within-protein robust z-scores and percentile ranks
    for k in NORM_KEYS:
        z, pct = within_protein_normalize(save_dict[k])
        save_dict[f"{k}_z"] = z
        save_dict[f"{k}_pct"] = pct

    # also store protein-level structural summary statistics (strictly separated for gene-context branch)
    summary = {
        "prot_len": float(seq_len),
        "prot_plddt_mean": float(np.mean(save_dict["plddt"])),
        "prot_plddt_std": float(np.std(save_dict["plddt"])),
        "prot_frac_disordered": float(np.mean(save_dict["plddt"] < 50.0)),
        "prot_frac_high_conf": float(np.mean(save_dict["plddt"] > 90.0)),
        "prot_rsa_mean": float(np.mean(save_dict["rsa"])),
        "prot_frac_buried": float(np.mean(save_dict["rsa"] < 0.15)),
        "prot_cn8_mean": float(np.mean(save_dict["cn8"])),
        "prot_helix_frac": float(np.mean(save_dict["is_helix"])),
        "prot_sheet_frac": float(np.mean(save_dict["is_sheet"])),
        "prot_coil_frac": float(np.mean(save_dict["is_coil"])),
        "prot_gnm_msf_mean": float(np.mean(save_dict["gnm_msf_slow"])),
        "prot_gnm_hinge_std": float(np.std(save_dict["gnm_hinge_strain"])),
        "prot_betweenness_max": float(np.max(save_dict["graph_betweenness"])),
        "prot_long_range_mean": float(np.mean(save_dict["graph_long_range_ratio"])),
    }
    save_dict["prot_summary_keys"] = np.array(list(summary.keys()))
    save_dict["prot_summary_vals"] = np.array(list(summary.values()), dtype=np.float32)

    np.savez_compressed(out_npz, **save_dict)
    return uid, True, "ok"


def map_variants_to_3d(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """join variant table against cached per-protein 3d biophysics and aa deltas."""
    print(f"  mapping {name} ({len(df):,} variants) to 3d biophysics...", flush=True)
    # group by uniprot_id so each npz is loaded exactly once
    all_keys = SCALAR_KEYS + [f"{k}_z" for k in NORM_KEYS] + [f"{k}_pct" for k in NORM_KEYS]
    out_rows = []

    for uid, grp in tqdm(df.groupby("uniprot_id", sort=False), desc=f"map {name}"):
        npz_path = PROT_3D_DIR / f"{uid}.npz"
        if not uid or not npz_path.exists():
            continue
        z = np.load(npz_path, allow_pickle=False)
        resnums = z["resnums"]
        res_to_idx = {int(r): i for i, r in enumerate(resnums)}
        p_keys = [str(k) for k in z["prot_summary_keys"]]
        p_vals = z["prot_summary_vals"].astype(np.float32)
        p_dict = dict(zip(p_keys, p_vals))

        # preload arrays once per protein
        arrs = {k: z[k] for k in all_keys}

        for row_idx, pos, ref_aa, alt_aa in zip(
            grp.index, grp["AA_POSITION"], grp["PROTEIN_REF"], grp["PROTEIN_ALT"]
        ):
            ridx = res_to_idx.get(int(pos))
            if ridx is None:
                continue
            rec = {"row_idx": int(row_idx)}
            for k in all_keys:
                rec[k] = float(arrs[k][ridx])
            # amino acid substitution physics
            aa_f = compute_aa_substitution_features(str(ref_aa), str(alt_aa))
            rec.update(aa_f)
            # physically motivated structure x chemistry interaction terms
            rsa_v = rec["rsa"]
            cn8_v = rec["cn8"]
            rec["inter_steric_clash"] = aa_f["aa_vol_delta"] * cn8_v
            rec["inter_core_to_polar"] = float(rsa_v < 0.15) * max(0.0, -aa_f["aa_hydro_delta"])
            rec["inter_core_charge_gain"] = float(rsa_v < 0.15) * aa_f["aa_charge_gain"]
            rec["inter_surface_charge_rev"] = float(rsa_v > 0.25) * aa_f["aa_charge_reversal"]
            rec["inter_pro_in_helix"] = aa_f["aa_to_pro"] * rec["is_helix"]
            rec["inter_gly_in_helix"] = aa_f["aa_to_gly"] * rec["is_helix"]
            rec["inter_surf_cys_change"] = float(rsa_v > 0.20) * (aa_f["aa_to_cys"] + aa_f["aa_from_cys"])
            rec["inter_hinge_charge_change"] = rec["gnm_hinge_strain_pct"] * aa_f["aa_charge_abs_delta"]
            rec["inter_pocket_vol_change"] = rec["pocket_concavity_pct"] * aa_f["aa_vol_abs_delta"]
            rec.update(p_dict)
            out_rows.append(rec)

    feat_df = pd.DataFrame(out_rows)
    out_path = FEAT_DIR / f"struct3d_{name}.parquet"
    feat_df.to_parquet(out_path, index=False)
    print(f"  wrote {out_path} ({len(feat_df):,} rows, {feat_df.shape[1]} cols)", flush=True)
    return feat_df


def main() -> None:
    prots = pd.read_parquet(DATA / "proteins.parquet")
    prots_with_pdb = prots[prots["has_pdb"]].copy()
    tasks = [
        (r["uniprot_id"], json.loads(r["pdb_files"]), int(r["seq_len"]))
        for r in prots_with_pdb.to_dict("records")
    ]
    print(f"[3d biophysics] processing {len(tasks):,} alphafold2 proteins on {os.cpu_count()} cores...", flush=True)

    ok_n, fail_n = 0, 0
    n_workers = min(10, max(2, (os.cpu_count() or 4) - 1))
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(process_one_protein, t) for t in tasks]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="3D biophysics"):
            _, ok, _ = fut.result()
            if ok:
                ok_n += 1
            else:
                fail_n += 1
    print(f"  3d extraction done: ok={ok_n:,}, fail={fail_n:,}", flush=True)

    glof = pd.read_parquet(DATA / "glof_aligned.parquet")
    gera = pd.read_parquet(DATA / "gerasimavicius_aligned.parquet")
    map_variants_to_3d(glof[glof["seq_match"] & glof["has_pdb"]], "glof")
    map_variants_to_3d(gera[gera["seq_match"] & gera["has_pdb"]], "gera")

    dms_path = DATA / "dms_aligned.parquet"
    if dms_path.exists():
        dms = pd.read_parquet(dms_path)
        map_variants_to_3d(dms, "dms")


if __name__ == "__main__":
    main()
