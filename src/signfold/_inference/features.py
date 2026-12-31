"""prepare the site and protein inputs used by the v3 checkpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from signfold._inference.backends import FeatureExtractor, normalized_structure
from signfold._inference.sources import (
    _compute_uniprot_3d_site_features,
    fetch_uniprot_physical_sites,
)
from signfold.biophysics import (
    AA_TO_IDX,
    compute_aa_substitution_features,
    within_protein_normalize,
)


def extract_v3_features(
    models: FeatureExtractor,
    pdb_file: Path,
    sequence: str,
    ref_aa: str,
    pos: int,
    alt_aa: str,
    uniprot_id: str,
) -> dict[str, Any]:
    """assemble keyword arguments for predict_v3_from_features."""
    d3d = normalized_structure(pdb_file)
    phys = fetch_uniprot_physical_sites(uniprot_id, cache_dir=models.cache_dir)
    up_site, up_prot = _compute_uniprot_3d_site_features(d3d["resnums"], d3d["CA"], phys)
    d3d.update(up_site)

    r3_map = {int(r): i for i, r in enumerate(d3d["resnums"])}
    if pos not in r3_map:
        raise ValueError(f"residue {pos} not present in pdb '{pdb_file}'")
    i3 = r3_map[pos]

    # align interface scores to the structure.
    pesto_s, pesto_p = models._run_pesto_on_pdb(pdb_file, d3d["resnums"], d3d["CA"])

    # collect the same profile used by earlier checkpoints.
    profile = models._protein_profile(pdb_file)
    mpnn_map, wt_i_arr = profile.alphabet, profile.indices
    ddg_mat, logp_bb, logp_ctx = profile.ddg, profile.backbone, profile.context
    L_pdb = len(wt_i_arr)
    ddg_site_mean = np.array([np.delete(ddg_mat[i], wt_i_arr[i]).mean() for i in range(L_pdb)], dtype=np.float32)
    ddg_site_fd = np.array(
        [(np.delete(ddg_mat[i], wt_i_arr[i]) > 1.0).mean() for i in range(L_pdb)], dtype=np.float32
    )
    p_bb = np.exp(logp_bb - np.logaddexp.reduce(logp_bb, axis=1, keepdims=True))
    p_ctx = np.exp(logp_ctx - np.logaddexp.reduce(logp_ctx, axis=1, keepdims=True))
    bb_ent = -(p_bb * np.log(np.clip(p_bb, 1e-12, 1.0))).sum(axis=1).astype(np.float32)
    ctx_ent = -(p_ctx * np.log(np.clip(p_ctx, 1e-12, 1.0))).sum(axis=1).astype(np.float32)
    ctx_wt_lp = logp_ctx[np.arange(L_pdb), wt_i_arr].astype(np.float32)

    tree_ca = cKDTree(d3d["CA"])
    ddg_shell8 = ddg_site_mean.copy()
    for i, js in enumerate(tree_ca.query_ball_tree(tree_ca, r=8.0)):
        oth = [j for j in js if j != i and j < L_pdb]
        if oth and i < L_pdb:
            ddg_shell8[i] = float(ddg_site_mean[oth].mean())

    dsm_z, dsm_pct = within_protein_normalize(ddg_site_mean)
    ds8_z, _ = within_protein_normalize(ddg_shell8)
    bbe_z, _ = within_protein_normalize(bb_ent)
    ctxe_z, _ = within_protein_normalize(ctx_ent)
    all_ddg = ddg_mat.ravel()
    ddg_med = float(np.median(all_ddg))
    q75, q25 = np.percentile(all_ddg, [75, 25])
    ddg_sc = max((q75 - q25) / 1.349, float(np.std(all_ddg)), 0.1)
    ctx_all = (logp_ctx - ctx_wt_lp[:, None]).ravel()
    ctx_med, ctx_std = float(np.median(ctx_all)), max(float(np.std(ctx_all)), 0.1)

    # full-length tiled esm-2 650m wt profile + protein mean/std embeddings
    L_seq = len(sequence)
    win, stride = 512, 384
    starts = [0] if L_seq <= win else list(range(0, max(1, L_seq - win + 1), stride))
    if L_seq > win and starts[-1] + win < L_seq:
        starts.append(L_seq - win)
    lp_sum = np.zeros((L_seq, 20), dtype=np.float32)
    h_sum = np.zeros((L_seq, 1280), dtype=np.float32)
    cnt = np.zeros(L_seq, dtype=np.float32)
    with torch.inference_mode():
        for st in starts:
            en = min(L_seq, st + win)
            enc = models._esm_tok([sequence[st:en]], return_tensors="pt", add_special_tokens=True)
            enc = {k: v.to(models.device) for k, v in enc.items()}
            out = models._esm_model(**enc, output_hidden_states=True)
            Lw = en - st
            h_sum[st:en] += out.hidden_states[-1][0, 1 : 1 + Lw].float().cpu().numpy()
            lp_sum[st:en] += (
                F.log_softmax(out.logits[0, 1 : 1 + Lw].index_select(-1, models._esm_aa_ids).float(), dim=-1)
                .cpu()
                .numpy()
            )
            cnt[st:en] += 1.0
    h_full = h_sum / np.maximum(cnt[:, None], 1.0)
    esm_lp = lp_sum / np.maximum(cnt[:, None], 1.0)
    h_prot_mean = h_full.mean(axis=0).astype(np.float32)
    h_prot_std = h_full.std(axis=0).astype(np.float32)

    wt_e_arr = np.clip([AA_TO_IDX.get(a, 0) for a in sequence], 0, 19)
    wt_e_lp = esm_lp[np.arange(L_seq), wt_e_arr]
    esm_ent = -(np.exp(esm_lp) * esm_lp).sum(axis=1).astype(np.float32)
    esm_sm = (((esm_lp.sum(axis=1) - wt_e_lp) / 19.0) - wt_e_lp).astype(np.float32)
    esm_ent_z, _ = within_protein_normalize(esm_ent)
    esm_sm_z, _ = within_protein_normalize(esm_sm)
    esm_med, esm_std = float(np.median(esm_sm)), max(float(np.std(esm_sm)), 0.2)

    esm_on_3d = np.array(
        [esm_sm[int(r) - 1] if 1 <= int(r) <= L_seq else esm_med for r in d3d["resnums"]], dtype=np.float32
    )
    esm_sh8 = esm_on_3d.copy()
    for i, js in enumerate(tree_ca.query_ball_tree(tree_ca, r=8.0)):
        oth = [j for j in js if j != i]
        if oth:
            esm_sh8[i] = float(esm_on_3d[oth].mean())
    esm_sh8_z, _ = within_protein_normalize(esm_sh8)

    # foldseek 3di + saprot 650m af2 (if foldseek binary available; graceful esm-2 fallback otherwise)
    sa_pack = models._run_saprot_on_pdb(pdb_file, d3d["resnums"], d3d["plddt"])

    # assemble exact site_feat & prot_feat dicts matching v3_02 schema
    ri_e, ai_e = AA_TO_IDX[ref_aa], AA_TO_IDX[alt_aa]
    ri_m, ai_m = mpnn_map[ref_aa], mpnn_map[alt_aa]
    ie = pos - 1
    is_ = min(i3, L_pdb - 1)

    site_feat: dict[str, float] = {}
    for k, arr in d3d.items():
        if (
            isinstance(arr, np.ndarray)
            and arr.ndim == 1
            and len(arr) == len(d3d["resnums"])
            and np.issubdtype(arr.dtype, np.number)
        ):
            site_feat[k] = float(arr[i3])
    site_feat["contrast_plddt_minus_shell8"] = site_feat["plddt"] - site_feat.get(
        "plddt_shell8_mean", site_feat["plddt"]
    )
    site_feat["contrast_rsa_minus_shell8"] = site_feat["rsa"] - site_feat.get("rsa_shell8_mean", site_feat["rsa"])
    for k, arr in pesto_s.items():
        site_feat[k] = float(arr[i3])

    ddg_v = float(ddg_mat[is_, ai_m])
    ddg_z = float(np.clip((ddg_v - ddg_med) / ddg_sc, -6.0, 6.0))
    bb_llr = float(logp_bb[is_, ai_m] - logp_bb[is_, ri_m])
    ctx_llr = float(logp_ctx[is_, ai_m] - logp_ctx[is_, ri_m])
    ctx_z = float(np.clip((ctx_llr - ctx_med) / ctx_std, -6.0, 6.0))
    site_feat.update(
        {
            "ddg_pred": ddg_v,
            "ddg_abs": abs(ddg_v),
            "ddg_z_prot": ddg_z,
            "ddg_rel_site": ddg_v - float(ddg_site_mean[is_]),
            "ddg_site_mean": float(ddg_site_mean[is_]),
            "ddg_site_mean_z": float(dsm_z[is_]),
            "ddg_site_mean_pct": float(dsm_pct[is_]),
            "ddg_site_fd": float(ddg_site_fd[is_]),
            "ddg_shell8_z": float(ds8_z[is_]),
            "contrast_ddg_minus_shell8": float(ddg_site_mean[is_] - ddg_shell8[is_]),
            "mpnn_bb_llr": bb_llr,
            "mpnn_ctx_llr": ctx_llr,
            "mpnn_ctx_llr_z_prot": ctx_z,
            "mpnn_ctx_minus_bb": ctx_llr - bb_llr,
            "bb_ent_z": float(bbe_z[is_]),
            "ctx_ent_z": float(ctxe_z[is_]),
        }
    )

    esm_llr = float(esm_lp[ie, ai_e] - esm_lp[ie, ri_e])
    esm_z = float(np.clip((esm_llr - esm_med) / esm_std, -6.0, 6.0))
    site_feat.update(
        {
            "esm2_wt_llr": esm_llr,
            "esm2_llr_z_prot": esm_z,
            "esm2_site_mean_llr": float(esm_sm[ie]),
            "esm2_site_mean_z": float(esm_sm_z[ie]),
            "esm2_llr_rel_site": esm_llr - float(esm_sm[ie]),
            "esm2_ent": float(esm_ent[ie]),
            "esm2_ent_z": float(esm_ent_z[ie]),
            "esm2_shell8_z": float(esm_sh8_z[i3]),
            "esm2_site_minus_shell8": float(esm_sm[ie] - esm_sh8[i3]),
        }
    )

    sa_prot_meta = {"prot_saprot_ent_mean": float(esm_ent.mean()), "prot_saprot_llr_mean": float(esm_sm.mean())}
    if sa_pack is not None and i3 < len(sa_pack[0]):
        sa_mlp, sa_flp, sa_ent, sa_sm = sa_pack
        sa_ent_z, _ = within_protein_normalize(sa_ent)
        sa_sm_z, _ = within_protein_normalize(sa_sm)
        sa_med, sa_std = float(np.median(sa_sm)), max(float(np.std(sa_sm)), 0.2)
        sa_on_3d = np.array(
            [sa_sm[k] if k < len(sa_sm) else sa_med for k in range(len(d3d["resnums"]))], dtype=np.float32
        )
        sa_sh8 = sa_on_3d.copy()
        for i, js in enumerate(tree_ca.query_ball_tree(tree_ca, r=8.0)):
            oth = [j for j in js if j != i]
            if oth:
                sa_sh8[i] = float(sa_on_3d[oth].mean())
        sa_sh8_z, _ = within_protein_normalize(sa_sh8)
        sa_llr = float(sa_mlp[i3, ai_e] - sa_mlp[i3, ri_e])
        sa_fllr = float(sa_flp[i3, ai_e] - sa_flp[i3, ri_e])
        sa_z = float(np.clip((sa_llr - sa_med) / sa_std, -6.0, 6.0))
        site_feat.update(
            {
                "saprot_llr": sa_llr,
                "saprot_fixed3di_llr": sa_fllr,
                "saprot_llr_z_prot": sa_z,
                "saprot_site_mean_z": float(sa_sm_z[i3]),
                "saprot_llr_rel_site": sa_llr - float(sa_sm[i3]),
                "saprot_ent_z": float(sa_ent_z[i3]),
                "saprot_3di_shift": sa_llr - sa_fllr,
                "saprot_shell8_z": float(sa_sh8_z[i3]),
                "saprot_site_minus_shell8": float(sa_sm[i3] - sa_sh8[i3]),
            }
        )
        sa_prot_meta = {"prot_saprot_ent_mean": float(sa_ent.mean()), "prot_saprot_llr_mean": float(sa_sm.mean())}
    else:
        site_feat.update(
            {
                "saprot_llr": esm_llr,
                "saprot_fixed3di_llr": esm_llr,
                "saprot_llr_z_prot": esm_z,
                "saprot_site_mean_z": float(esm_sm_z[ie]),
                "saprot_llr_rel_site": 0.0,
                "saprot_ent_z": float(esm_ent_z[ie]),
                "saprot_3di_shift": 0.0,
                "saprot_shell8_z": float(esm_sh8_z[i3]),
                "saprot_site_minus_shell8": float(esm_sm[ie] - esm_sh8[i3]),
            }
        )

    aa_f = compute_aa_substitution_features(ref_aa, alt_aa)
    site_feat.update(aa_f)
    mild = float(np.exp(-0.5 * (max(ddg_v, 0.0) / 1.2) ** 2))
    ev_neg = max(0.0, -esm_llr)
    sa_neg = max(0.0, -site_feat["saprot_llr"])
    site_feat.update(
        {
            "inter_steric_clash": aa_f["aa_vol_delta"] * site_feat["cn8"],
            "inter_pro_in_helix": aa_f["aa_to_pro"] * site_feat["is_helix"],
            "inter_surf_cys_change": float(site_feat["rsa"] > 0.20) * (aa_f["aa_to_cys"] + aa_f["aa_from_cys"]),
            "inter_charge_rev_mild": aa_f["aa_charge_reversal"] * mild,
            "contrast_esm_minus_mpnn_z": esm_z - ctx_z,
            "contrast_saprot_minus_mpnn_z": site_feat["saprot_llr_z_prot"] - ctx_z,
            "contrast_esm_minus_saprot_z": esm_z - site_feat["saprot_llr_z_prot"],
            "contrast_ev_minus_ddg_z": (-esm_z) - ddg_z,
            "contrast_saprot_ev_minus_ddg_z": (-site_feat["saprot_llr_z_prot"]) - ddg_z,
            "inter_pesto_prot_x_mild": site_feat["pesto_prot"] * mild,
            "inter_pesto_ion_x_mild": site_feat["pesto_ion"] * mild,
            "inter_pesto_lig_x_mild": site_feat["pesto_lig"] * mild,
            "inter_pesto_dna_x_mild": site_feat["pesto_dna"] * mild,
            "inter_pesto_lip_x_mild": site_feat["pesto_lip"] * mild,
            "inter_pesto_any_x_mild_x_ev": site_feat["pesto_any_max"] * mild * ev_neg,
            "inter_pesto_any_x_mild_x_sa": site_feat["pesto_any_max"] * mild * sa_neg,
            "inter_func_prox_x_mild": float(np.exp(-site_feat["up_dist3d_any_func"] / 8.0)) * mild,
            "inter_bind_prox_x_mild": float(np.exp(-site_feat["up_dist3d_bind"] / 8.0)) * mild,
            "inter_disulf_prox_x_mild": float(np.exp(-site_feat["up_dist3d_disulf"] / 6.0)) * mild,
            "inter_tm_x_mild": site_feat["up_is_tm"] * mild,
            "inter_hinge_x_mild": site_feat["gnm_hinge_strain_pct"] * mild,
            "zs_3d_struct_index": (
                0.30 * ctx_z
                - 0.25 * ddg_z
                - 0.25 * site_feat["plddt_z"]
                + 0.10 * site_feat["rsa_z"]
                - 0.10 * site_feat["cn8_z"]
                + 0.10 * site_feat["bb_ent_z"]
            ),
        }
    )

    prot_feat = {
        "prot_len": float(L_seq),
        "prot_esm2_ent_mean": float(esm_ent.mean()),
        "prot_esm2_llr_mean": float(esm_sm.mean()),
        "prot_plddt_mean": float(np.mean(d3d["plddt"])),
        "prot_plddt_std": float(np.std(d3d["plddt"])),
        "prot_frac_disordered": float(np.mean(d3d["plddt"] < 50.0)),
        "prot_frac_high_conf": float(np.mean(d3d["plddt"] > 90.0)),
        "prot_rsa_mean": float(np.mean(d3d["rsa"])),
        "prot_frac_buried": float(np.mean(d3d["rsa"] < 0.15)),
        "prot_cn8_mean": float(np.mean(d3d["cn8"])),
        "prot_helix_frac": float(np.mean(d3d["is_helix"])),
        "prot_sheet_frac": float(np.mean(d3d["is_sheet"])),
        "prot_coil_frac": float(np.mean(d3d["is_coil"])),
        "prot_gnm_msf_mean": float(np.mean(d3d["gnm_msf_slow"])),
        "prot_gnm_hinge_std": float(np.std(d3d["gnm_hinge_strain"])),
        "prot_betweenness_max": float(np.max(d3d["graph_betweenness"])),
        "prot_long_range_mean": float(np.mean(d3d["graph_long_range_ratio"])),
        "prot_ddg_mean": float(ddg_site_mean.mean()),
        "prot_ddg_frac_destab": float(ddg_site_fd.mean()),
        "prot_bb_ent_mean": float(bb_ent.mean()),
        "prot_ctx_ent_mean": float(ctx_ent.mean()),
        **up_prot,
        **pesto_p,
        **sa_prot_meta,
    }

    return {
        "site_feat_dict": site_feat,
        "prot_feat_dict": prot_feat,
        "h_prot_mean": h_prot_mean,
        "h_prot_std": h_prot_std,
    }
