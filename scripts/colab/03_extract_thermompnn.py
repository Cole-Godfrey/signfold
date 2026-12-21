"""extract thermompnn ddg stability and proteinmpnn 3d inverse-folding features on colab gpu.

for every alphafold2 pdb (including multi-fragment tiles for long proteins), runs:
  1. exact vectorized thermompnn site-saturation ddg matrix [L, 21] (kcal/mol),
     cross-checked against thermompnn's reference forward on the first protein.
  2. pure 3d-backbone proteinmpnn inverse-folding log-probs (zero sequence leak).
  3. 3d-microenvironment proteinmpnn log-probs (3d neighbors visible, self masked).
  4. 128-dim proteinmpnn 3d backbone encoder node embeddings (saved float16).

computes both raw and within-protein gene-invariant normalized stability profiles
and maps all glof, gerasimavicius hgmd, and proteingym dms variants.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from scipy.spatial import cKDTree
from tqdm import tqdm

# add thermompnn and signfold to path
THERMO_DIR = Path("/content/ThermoMPNN")
if str(THERMO_DIR) not in sys.path:
    sys.path.insert(0, str(THERMO_DIR))
for cand in ["/content/project/src", str(Path(__file__).resolve().parents[2] / "src")]:
    if os.path.isdir(cand) and cand not in sys.path:
        sys.path.insert(0, cand)

from datasets import Mutation
from protein_mpnn_utils import (
    alt_parse_PDB,
    cat_neighbors_nodes,
    gather_nodes,
    tied_featurize,
)
from transfer_model import ALPHABET, TransferModel
from signfold.biophysics import within_protein_normalize

WORK = Path("/content/work")
DATA = WORK / "data"
PDB_DIR = DATA / "af2_pdb"
FEAT_DIR = WORK / "features"
PROT_STAB_DIR = FEAT_DIR / "prot_stab"
PROT_STAB_DIR.mkdir(parents=True, exist_ok=True)

AA20 = ALPHABET[:20]
AA_TO_MPNN = {a: i for i, a in enumerate(ALPHABET)}


def load_thermompnn(device: torch.device) -> TransferModel:
    """load pretrained thermompnn weights cleanly without lightning overhead."""
    cfg = OmegaConf.create({
        "platform": {"thermompnn_dir": str(THERMO_DIR)},
        "model": {
            "hidden_dims": [64, 32],
            "subtract_mut": True,
            "num_final_layers": 2,
            "freeze_weights": True,
            "load_pretrained": True,
            "lightattn": True,
            "lr_schedule": True,
        },
        "decoding_order": "left-to-right",
    })
    model = TransferModel(cfg)
    ckpt_path = THERMO_DIR / "models" / "thermoMPNN_default.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    # strip lightning 'model.' prefix if present
    clean_sd = {}
    for k, v in sd.items():
        nk = k[6:] if k.startswith("model.") else k
        clean_sd[nk] = v
    missing, unexpected = model.load_state_dict(clean_sd, strict=False)
    print(f"loaded thermompnn: missing={len(missing)}, unexpected={len(unexpected)}", flush=True)
    model = model.to(device).eval()
    return model


@torch.inference_mode()
def run_vectorized_thermompnn_and_mpnn(
    model: TransferModel,
    pdb_path: Path,
    device: torch.device,
    verify_exact: bool = False,
) -> Dict[str, np.ndarray]:
    """compute exact [L, 21] thermompnn ddg + pure-backbone & masked-self mpnn log_probs + 3d emb."""
    mut_pdb = alt_parse_PDB(str(pdb_path), "A")
    if not mut_pdb or len(mut_pdb[0].get("seq", "")) == 0:
        # fallback to first chain present
        from Bio.PDB import PDBParser
        st = PDBParser(QUIET=True).get_structure("p", str(pdb_path))
        chain_id = next(next(st.get_models()).get_chains()).id
        mut_pdb = alt_parse_PDB(str(pdb_path), chain_id)

    pdb_dict = mut_pdb[0]
    seq_str = pdb_dict["seq"]
    L = len(seq_str)
    if L == 0:
        return {}

    # parse exact residue numbers from pdb ca atoms so numbering matches canonical coordinates
    resnums = []
    ca_coords = []
    with open(pdb_path, "r") as fh:
        for line in fh:
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                resnums.append(int(line[22:26].strip()))
                ca_coords.append([
                    float(line[30:38]),
                    float(line[38:46]),
                    float(line[46:54]),
                ])
    resnums_arr = np.array(resnums[:L], dtype=np.int32)
    ca_arr = np.array(ca_coords[:L], dtype=np.float32)

    (
        X, S, mask, lengths, chain_M, chain_encoding_all,
        *_rest,
    ) = tied_featurize([pdb_dict], device, None, None, None, None, None, None, ca_only=False)

    # retrieve residue_idx from tied_featurize tuple (index 12)
    residue_idx = tied_featurize([pdb_dict], device, None, None, None, None, None, None, ca_only=False)[12]

    pm = model.prot_mpnn

    # --- 1. exact thermompnn forward (vectorized over all L positions) ---
    all_mpnn_hid, mpnn_embed, _ = pm(X, S, mask, chain_M, residue_idx, chain_encoding_all, None)
    mpnn_hid = torch.cat(all_mpnn_hid[:model.num_final_layers], dim=-1)  # [1, L, 256]
    lin_all = torch.cat([mpnn_hid[0], mpnn_embed[0]], dim=-1)  # [L, 384]

    if model.lightattn:
        # replicate exact per-residue [1, 384, 1] conv1d call in one vectorized batch [L, 384, 1]
        x_in = lin_all.unsqueeze(-1)  # [L, 384, 1]
        o = model.light_attention.feature_convolution(x_in)
        o = model.light_attention.dropout(o)
        att = model.light_attention.attention_convolution(x_in)
        lin_all = (o * model.light_attention.softmax(att)).squeeze(-1)  # [L, 384]

    both_all = model.both_out(lin_all).unsqueeze(-1)  # [L, 21, 1]
    raw_ddg = model.ddg_out(both_all).squeeze(-1)  # [L, 21]

    wt_idx = S[0].long()  # [L]
    if model.subtract_mut:
        wt_vals = raw_ddg[torch.arange(L, device=device), wt_idx].unsqueeze(-1)
        ddg_mat = raw_ddg - wt_vals  # [L, 21], 0 on wild-type diagonal
    else:
        ddg_mat = raw_ddg

    # sanity check numerical equivalence against original reference loop on first protein
    if verify_exact and L >= 5:
        test_muts = []
        for p in [0, L // 4, L // 2, min(L - 1, 3 * L // 4)]:
            wt_a = seq_str[p]
            alt_a = "A" if wt_a != "A" else "G"
            if wt_a in AA_TO_MPNN:
                test_muts.append(Mutation(position=p, wildtype=wt_a, mutation=alt_a, ddG=None, pdb=pdb_dict["name"]))
        ref_out, _ = model(mut_pdb, test_muts)
        max_err = 0.0
        for m_obj, r_dict in zip(test_muts, ref_out):
            v_ref = float(r_dict["ddG"].cpu().item())
            v_fast = float(ddg_mat[m_obj.position, AA_TO_MPNN[m_obj.mutation]].cpu().item())
            max_err = max(max_err, abs(v_ref - v_fast))
        print(f"  [verify] vectorized thermompnn max_abs_err = {max_err:.2e}", flush=True)
        assert max_err < 1e-3, f"thermompnn vectorization mismatch: {max_err}"

    # --- 2. pure 3d-backbone encoder + zero-leakage inverse-folding log-probs ---
    E, E_idx = pm.features(X, mask, residue_idx, chain_encoding_all)
    h_V_enc = torch.zeros((E.shape[0], E.shape[1], E.shape[-1]), device=device)
    h_E = pm.W_e(E)
    mask_attend = gather_nodes(mask.unsqueeze(-1), E_idx).squeeze(-1)
    mask_attend = mask.unsqueeze(-1) * mask_attend
    for layer in pm.encoder_layers:
        h_V_enc, h_E = layer(h_V_enc, h_E, E_idx, mask, mask_attend)

    # 2a. pure backbone-only inverse folding (h_S = 0 everywhere, pure 3d geometry!)
    h_S_zero = torch.zeros_like(h_V_enc)
    h_EX_zero = cat_neighbors_nodes(h_S_zero, h_E, E_idx)
    h_EXV_zero = cat_neighbors_nodes(h_V_enc, h_EX_zero, E_idx)
    h_V_bb = h_V_enc
    for layer in pm.decoder_layers:
        h_V_bb = layer(h_V_bb, h_EXV_zero, mask)
    logp_bb = F.log_softmax(pm.W_out(h_V_bb)[0], dim=-1)  # [L, 21]

    # 2b. 3d-microenvironment inverse folding (all 3d neighbors' sequence visible, SELF strictly masked!)
    h_S = pm.W_s(S)
    h_ES = cat_neighbors_nodes(h_S, h_E, E_idx)
    # mask_not_self is 0 where neighbor index == self residue index, 1 otherwise
    self_idx = torch.arange(L, device=device).view(1, L, 1)
    mask_not_self = (E_idx != self_idx).float().unsqueeze(-1)
    mask_1d = mask.view(1, L, 1, 1)
    mask_bw = mask_1d * mask_not_self
    mask_fw = mask_1d * (1.0 - mask_not_self)
    h_EXV_fw = mask_fw * h_EXV_zero

    h_V_ctx = h_V_enc
    for layer in pm.decoder_layers:
        h_ESV = cat_neighbors_nodes(h_V_ctx, h_ES, E_idx)
        h_ESV = mask_bw * h_ESV + h_EXV_fw
        h_V_ctx = layer(h_V_ctx, h_ESV, mask)
    logp_ctx = F.log_softmax(pm.W_out(h_V_ctx)[0], dim=-1)  # [L, 21]

    return {
        "resnums": resnums_arr,
        "ca": ca_arr,
        "seq": seq_str,
        "ddg_mat": ddg_mat[:, :20].float().cpu().numpy(),       # [L, 20] kcal/mol
        "logp_bb": logp_bb[:, :20].float().cpu().numpy(),       # [L, 20] pure 3d backbone
        "logp_ctx": logp_ctx[:, :20].float().cpu().numpy(),     # [L, 20] 3d neighbors (self masked)
        "mpnn_emb": h_V_enc[0].half().cpu().numpy(),            # [L, 128] pure 3d geometry emb
    }


def _frag_offset(pdb_fname: str) -> int:
    m = re.search(r"-F(\d+)-", pdb_fname)
    return (int(m.group(1)) - 1) * 200 if m else 0


def summarize_protein_stability(merged: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """derive site-level and 3d-shell stability profiles + within-protein normalized ranks."""
    ddg = merged["ddg_mat"]        # [L, 20]
    logp_bb = merged["logp_bb"]    # [L, 20]
    logp_ctx = merged["logp_ctx"]  # [L, 20]
    ca = merged["ca"]
    L = len(ddg)

    # mask out wild-type diagonal when computing site-level averages over the 19 substitutions
    wt_idx = np.array([AA_TO_MPNN.get(a, 0) for a in merged["seq"]], dtype=np.int32)
    wt_idx = np.clip(wt_idx, 0, 19)

    ddg_site_mean = np.zeros(L, dtype=np.float32)
    ddg_site_std = np.zeros(L, dtype=np.float32)
    ddg_site_max = np.zeros(L, dtype=np.float32)
    ddg_site_min = np.zeros(L, dtype=np.float32)
    ddg_site_frac_destab = np.zeros(L, dtype=np.float32)
    ddg_site_frac_stab = np.zeros(L, dtype=np.float32)

    bb_wt_logp = np.zeros(L, dtype=np.float32)
    bb_entropy = np.zeros(L, dtype=np.float32)
    ctx_wt_logp = np.zeros(L, dtype=np.float32)
    ctx_entropy = np.zeros(L, dtype=np.float32)

    # normalize probabilities over 20 canonical amino acids
    p_bb = np.exp(logp_bb - np.logaddexp.reduce(logp_bb, axis=1, keepdims=True))
    p_ctx = np.exp(logp_ctx - np.logaddexp.reduce(logp_ctx, axis=1, keepdims=True))
    bb_entropy = -(p_bb * np.log(np.clip(p_bb, 1e-12, 1.0))).sum(axis=1).astype(np.float32)
    ctx_entropy = -(p_ctx * np.log(np.clip(p_ctx, 1e-12, 1.0))).sum(axis=1).astype(np.float32)

    for i in range(L):
        w = wt_idx[i]
        row = np.delete(ddg[i], w)
        ddg_site_mean[i] = float(row.mean())
        ddg_site_std[i] = float(row.std())
        ddg_site_max[i] = float(row.max())
        ddg_site_min[i] = float(row.min())
        ddg_site_frac_destab[i] = float((row > 1.0).mean())
        ddg_site_frac_stab[i] = float((row < -0.5).mean())
        bb_wt_logp[i] = float(logp_bb[i, w])
        ctx_wt_logp[i] = float(logp_ctx[i, w])

    # 3d 8-angstrom shell average stability sensitivity (identifies folding core nucleus!)
    ddg_shell8_mean = ddg_site_mean.copy()
    if L > 2 and len(ca) == L:
        tree = cKDTree(ca)
        nbrs = tree.query_ball_tree(tree, r=8.0)
        for i, js in enumerate(nbrs):
            other = [j for j in js if j != i]
            if other:
                ddg_shell8_mean[i] = float(ddg_site_mean[other].mean())

    # gene-invariant within-protein z-scores and percentiles
    ddg_site_mean_z, ddg_site_mean_pct = within_protein_normalize(ddg_site_mean)
    ddg_shell8_z, ddg_shell8_pct = within_protein_normalize(ddg_shell8_mean)
    bb_ent_z, bb_ent_pct = within_protein_normalize(bb_entropy)
    ctx_ent_z, ctx_ent_pct = within_protein_normalize(ctx_entropy)

    merged.update({
        "ddg_site_mean": ddg_site_mean,
        "ddg_site_std": ddg_site_std,
        "ddg_site_max": ddg_site_max,
        "ddg_site_min": ddg_site_min,
        "ddg_site_frac_destab": ddg_site_frac_destab,
        "ddg_site_frac_stab": ddg_site_frac_stab,
        "ddg_shell8_mean": ddg_shell8_mean,
        "ddg_site_mean_z": ddg_site_mean_z,
        "ddg_site_mean_pct": ddg_site_mean_pct,
        "ddg_shell8_z": ddg_shell8_z,
        "ddg_shell8_pct": ddg_shell8_pct,
        "bb_wt_logp": bb_wt_logp,
        "bb_entropy": bb_entropy,
        "bb_ent_z": bb_ent_z,
        "bb_ent_pct": bb_ent_pct,
        "ctx_wt_logp": ctx_wt_logp,
        "ctx_entropy": ctx_entropy,
        "ctx_ent_z": ctx_ent_z,
        "ctx_ent_pct": ctx_ent_pct,
    })
    return merged


def process_all_proteins(prots: pd.DataFrame, model: TransferModel, device: torch.device) -> None:
    """run vectorized thermompnn + proteinmpnn across all alphafold2 proteins."""
    prots_pdb = prots[prots["has_pdb"]].reset_index(drop=True)
    verified = False
    ok_n, fail_n = 0, 0

    for row in tqdm(prots_pdb.to_dict("records"), desc="ThermoMPNN+MPNN"):
        uid = row["uniprot_id"]
        out_npz = PROT_STAB_DIR / f"{uid}.npz"
        if out_npz.exists() and out_npz.stat().st_size > 200:
            ok_n += 1
            continue

        pdb_files = json.loads(row["pdb_files"])
        seq_len = int(row["seq_len"])
        frags = []
        for fn in pdb_files:
            p = PDB_DIR / fn
            if not p.exists():
                continue
            try:
                res = run_vectorized_thermompnn_and_mpnn(model, p, device, verify_exact=(not verified))
                if not res:
                    continue
                verified = True
                off = _frag_offset(fn)
                canon_res = res["resnums"] + off
                center = float(canon_res.min() + canon_res.max()) / 2.0
                frags.append((center, canon_res, res))
            except Exception as exc:
                print(f"  warn {uid}/{fn}: {exc}", flush=True)

        if not frags:
            fail_n += 1
            continue

        if len(frags) == 1:
            _, canon_res, res = frags[0]
            merged = {
                "resnums": canon_res.astype(np.int32),
                "ca": res["ca"],
                "seq": res["seq"],
                "ddg_mat": res["ddg_mat"],
                "logp_bb": res["logp_bb"],
                "logp_ctx": res["logp_ctx"],
                "mpnn_emb": res["mpnn_emb"],
            }
        else:
            max_pos = max(seq_len, max(int(cr.max()) for _, cr, _ in frags))
            best_d = np.full(max_pos + 1, 1e9, dtype=np.float32)
            filled = np.zeros(max_pos + 1, dtype=bool)
            m_ca = np.zeros((max_pos + 1, 3), dtype=np.float32)
            m_ddg = np.zeros((max_pos + 1, 20), dtype=np.float32)
            m_bb = np.zeros((max_pos + 1, 20), dtype=np.float32)
            m_ctx = np.zeros((max_pos + 1, 20), dtype=np.float32)
            m_emb = np.zeros((max_pos + 1, 128), dtype=np.float16)
            m_seq = ["A"] * (max_pos + 1)

            for center, cr, res in frags:
                for idx, rpos in enumerate(cr):
                    if rpos < 1 or rpos > max_pos:
                        continue
                    dc = abs(float(rpos) - center)
                    if dc < best_d[rpos]:
                        best_d[rpos] = dc
                        filled[rpos] = True
                        m_ca[rpos] = res["ca"][idx]
                        m_ddg[rpos] = res["ddg_mat"][idx]
                        m_bb[rpos] = res["logp_bb"][idx]
                        m_ctx[rpos] = res["logp_ctx"][idx]
                        m_emb[rpos] = res["mpnn_emb"][idx]
                        if idx < len(res["seq"]):
                            m_seq[rpos] = res["seq"][idx]

            valid = np.where(filled)[0].astype(np.int32)
            merged = {
                "resnums": valid,
                "ca": m_ca[valid],
                "seq": "".join(m_seq[int(r)] for r in valid),
                "ddg_mat": m_ddg[valid],
                "logp_bb": m_bb[valid],
                "logp_ctx": m_ctx[valid],
                "mpnn_emb": m_emb[valid],
            }

        merged = summarize_protein_stability(merged)
        # save compactly (float16 for matrices/embeddings, float32 for site summaries)
        np.savez_compressed(
            out_npz,
            resnums=merged["resnums"],
            ddg_mat=merged["ddg_mat"].astype(np.float16),
            logp_bb=merged["logp_bb"].astype(np.float16),
            logp_ctx=merged["logp_ctx"].astype(np.float16),
            mpnn_emb=merged["mpnn_emb"].astype(np.float16),
            ddg_site_mean=merged["ddg_site_mean"],
            ddg_site_std=merged["ddg_site_std"],
            ddg_site_max=merged["ddg_site_max"],
            ddg_site_min=merged["ddg_site_min"],
            ddg_site_frac_destab=merged["ddg_site_frac_destab"],
            ddg_site_frac_stab=merged["ddg_site_frac_stab"],
            ddg_shell8_mean=merged["ddg_shell8_mean"],
            ddg_site_mean_z=merged["ddg_site_mean_z"],
            ddg_site_mean_pct=merged["ddg_site_mean_pct"],
            ddg_shell8_z=merged["ddg_shell8_z"],
            ddg_shell8_pct=merged["ddg_shell8_pct"],
            bb_wt_logp=merged["bb_wt_logp"],
            bb_entropy=merged["bb_entropy"],
            bb_ent_z=merged["bb_ent_z"],
            bb_ent_pct=merged["bb_ent_pct"],
            ctx_wt_logp=merged["ctx_wt_logp"],
            ctx_entropy=merged["ctx_entropy"],
            ctx_ent_z=merged["ctx_ent_z"],
            ctx_ent_pct=merged["ctx_ent_pct"],
        )
        ok_n += 1

    print(f"thermompnn+mpnn done: ok={ok_n:,}, fail={fail_n:,}", flush=True)


def map_variants_to_stability(df: pd.DataFrame, name: str) -> None:
    """map variant table onto cached per-protein thermompnn ddg and proteinmpnn features."""
    print(f"  mapping {name} ({len(df):,} variants) to stability features...", flush=True)
    out_rows = []
    for uid, grp in tqdm(df.groupby("uniprot_id", sort=False), desc=f"stab {name}"):
        npz_path = PROT_STAB_DIR / f"{uid}.npz"
        if not uid or not npz_path.exists():
            continue
        z = np.load(npz_path, allow_pickle=False)
        resnums = z["resnums"]
        res_to_idx = {int(r): i for i, r in enumerate(resnums)}
        ddg_mat = z["ddg_mat"].astype(np.float32)
        logp_bb = z["logp_bb"].astype(np.float32)
        logp_ctx = z["logp_ctx"].astype(np.float32)

        # protein-wide distribution of all 19xL single-mutant ddg values for gene-invariant ranking
        all_ddg_flat = ddg_mat.ravel()
        prot_ddg_med = float(np.median(all_ddg_flat))
        q75, q25 = np.percentile(all_ddg_flat, [75, 25])
        prot_ddg_scale = max((q75 - q25) / 1.349, float(np.std(all_ddg_flat)), 0.1)

        # protein-wide distribution of context mpnn llr (logp_ctx - wt_logp)
        ctx_wt_all = z["ctx_wt_logp"]
        bb_wt_all = z["bb_wt_logp"]
        ctx_llr_flat = (logp_ctx - ctx_wt_all[:, None]).ravel()
        prot_ctx_med = float(np.median(ctx_llr_flat))
        prot_ctx_std = max(float(np.std(ctx_llr_flat)), 0.1)

        site_keys = [
            "ddg_site_mean", "ddg_site_std", "ddg_site_max", "ddg_site_min",
            "ddg_site_frac_destab", "ddg_site_frac_stab", "ddg_shell8_mean",
            "ddg_site_mean_z", "ddg_site_mean_pct", "ddg_shell8_z", "ddg_shell8_pct",
            "bb_wt_logp", "bb_entropy", "bb_ent_z", "bb_ent_pct",
            "ctx_wt_logp", "ctx_entropy", "ctx_ent_z", "ctx_ent_pct",
        ]
        s_arrs = {k: z[k] for k in site_keys}

        # protein-level stability summary (for separate gene-prior branch)
        prot_ddg_mean = float(s_arrs["ddg_site_mean"].mean())
        prot_ddg_frac_destab = float(s_arrs["ddg_site_frac_destab"].mean())
        prot_bb_ent_mean = float(s_arrs["bb_entropy"].mean())

        for row_idx, pos, ref_aa, alt_aa in zip(
            grp.index, grp["AA_POSITION"], grp["PROTEIN_REF"], grp["PROTEIN_ALT"]
        ):
            ridx = res_to_idx.get(int(pos))
            ai = AA_TO_MPNN.get(str(alt_aa), -1)
            ri = AA_TO_MPNN.get(str(ref_aa), -1)
            if ridx is None or ai < 0 or ai >= 20 or ri < 0 or ri >= 20:
                continue

            ddg_v = float(ddg_mat[ridx, ai])
            row_ddg = ddg_mat[ridx]
            ddg_rank_site = float((row_ddg < ddg_v).mean())
            ddg_rel_site = ddg_v - float(s_arrs["ddg_site_mean"][ridx])
            ddg_z_prot = float(np.clip((ddg_v - prot_ddg_med) / prot_ddg_scale, -6.0, 6.0))

            bb_llr = float(logp_bb[ridx, ai] - logp_bb[ridx, ri])
            ctx_llr = float(logp_ctx[ridx, ai] - logp_ctx[ridx, ri])
            bb_alt_p = float(np.exp(logp_bb[ridx, ai]))
            ctx_alt_p = float(np.exp(logp_ctx[ridx, ai]))
            ctx_llr_z_prot = float(np.clip((ctx_llr - prot_ctx_med) / prot_ctx_std, -6.0, 6.0))

            rec = {
                "row_idx": int(row_idx),
                "ddg_pred": ddg_v,
                "ddg_abs": abs(ddg_v),
                "ddg_is_destab": float(ddg_v > 1.0),
                "ddg_is_mild": float(abs(ddg_v) <= 0.75),
                "ddg_rel_site": ddg_rel_site,
                "ddg_rank_site": ddg_rank_site,
                "ddg_z_prot": ddg_z_prot,
                "mpnn_bb_llr": bb_llr,
                "mpnn_ctx_llr": ctx_llr,
                "mpnn_ctx_llr_z_prot": ctx_llr_z_prot,
                "mpnn_bb_alt_prob": bb_alt_p,
                "mpnn_ctx_alt_prob": ctx_alt_p,
                "mpnn_ctx_minus_bb_llr": ctx_llr - bb_llr,
                "prot_ddg_mean": prot_ddg_mean,
                "prot_ddg_frac_destab": prot_ddg_frac_destab,
                "prot_bb_ent_mean": prot_bb_ent_mean,
            }
            for k in site_keys:
                rec[k] = float(s_arrs[k][ridx])
            out_rows.append(rec)

    out_df = pd.DataFrame(out_rows)
    out_path = FEAT_DIR / f"stab_{name}.parquet"
    out_df.to_parquet(out_path, index=False)
    print(f"  wrote {out_path} ({len(out_df):,} rows, {out_df.shape[1]} cols)", flush=True)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[thermompnn] running on {device}", flush=True)
    prots = pd.read_parquet(DATA / "proteins.parquet")
    model = load_thermompnn(device)
    process_all_proteins(prots, model, device)

    glof = pd.read_parquet(DATA / "glof_aligned.parquet")
    gera = pd.read_parquet(DATA / "gerasimavicius_aligned.parquet")
    map_variants_to_stability(glof[glof["seq_match"] & glof["has_pdb"]], "glof")
    map_variants_to_stability(gera[gera["seq_match"] & gera["has_pdb"]], "gera")

    dms_path = DATA / "dms_aligned.parquet"
    if dms_path.exists():
        dms = pd.read_parquet(dms_path)
        map_variants_to_stability(dms, "dms")


if __name__ == "__main__":
    main()
