"""extract esm-2 650m evolutionary profiles and 3d-coupled allosteric perturbations (alloperturb-3d).

covers 100% of protein lengths (no 1022-aa truncation!) using snapped 512-aa
windows so every mutation sits deep inside bidirectional sequence context and
shares its wild-type forward pass with neighboring variants.

for every variant (glof, gerasimavicius hgmd, and proteingym dms), computes:
  - exact wt evolutionary logits, llr, site conservation, entropy, wt rank
  - exact mutant-vs-wt site perturbation vector dh_site = h_mut[i] - h_wt[i]
  - 3d-contact-shell perturbation magnitudes, distal propagation ratios, and
    mean 3d-contact perturbation vector dh_3d_shell8_vec
  - 3d-coupled epistatic kl-divergence shifts across direct 3d contacts (<8a),
    mid-range 3d shell (8-16a), and distal residues (>=16a)
  - whole-protein mean-pooled wt embeddings (saved separately for gene-prior
    branch and exact jennie baseline reproduction)
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForMaskedLM, AutoTokenizer

for cand in ["/content/project/src", str(Path(__file__).resolve().parents[2] / "src")]:
    if os.path.isdir(cand) and cand not in sys.path:
        sys.path.insert(0, cand)

from signfold.biophysics import AA_LIST, within_protein_normalize

WORK = Path("/content/work")
DATA = WORK / "data"
FEAT_DIR = WORK / "features"
PROT_3D_DIR = FEAT_DIR / "prot_3d"
EMB_DIR = FEAT_DIR / "esm2_emb"
EMB_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "facebook/esm2_t33_650M_UR50D"
WIN_LEN = 512
STRIDE = 256
AA_TO_IDX = {a: i for i, a in enumerate(AA_LIST)}


def snapped_window(pos_1based: int, seq_len: int, win_len: int = WIN_LEN, stride: int = STRIDE) -> Tuple[int, int]:
    """return 0-based [w0, w1) window centered near pos_1based snapped to stride grid."""
    if seq_len <= win_len:
        return 0, seq_len
    p0 = pos_1based - 1
    ideal_start = p0 - win_len // 2
    max_start = seq_len - win_len
    # snap to multiples of stride so nearby variants share the exact same wt window pass
    snapped = int(round(ideal_start / stride) * stride)
    w0 = max(0, min(max_start, snapped))
    return w0, w0 + win_len


@torch.inference_mode()
def run_esm_batch(
    model,
    tokenizer,
    seqs: List[str],
    aa_token_ids: torch.Tensor,
    device: torch.device,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """run esm-2 in bf16 on a batch of sequences, returning per-seq (hidden [L,1280], logp20 [L,20])."""
    enc = tokenizer(
        seqs,
        return_tensors="pt",
        padding=True,
        truncation=False,
        add_special_tokens=True,
    )
    enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
    out = model(**enc, output_hidden_states=True)
    h_all = out.hidden_states[-1]  # [B, T, 1280] bf16
    logits_20 = out.logits.index_select(-1, aa_token_ids).float()  # [B, T, 20] fp32
    logp_20 = F.log_softmax(logits_20, dim=-1)

    h_list, lp_list = [], []
    for i, s in enumerate(seqs):
        L = len(s)
        # strip BOS (index 0) and EOS (index L+1)
        h_list.append(h_all[i, 1:1 + L].float())
        lp_list.append(logp_20[i, 1:1 + L])
    return h_list, lp_list


def compute_protein_wt_summaries(
    prots: pd.DataFrame,
    model,
    tokenizer,
    aa_token_ids: torch.Tensor,
    device: torch.device,
) -> Dict[str, Dict[str, np.ndarray]]:
    """compute full-length wt evolutionary profiles and protein-mean embeddings for all proteins."""
    cache_prot_emb = EMB_DIR / "protein_mean_esm2.npz"
    cache_wt_stats = EMB_DIR / "protein_wt_evol_stats.npz"

    uids_done = set()
    prot_means: Dict[str, np.ndarray] = {}
    prot_stds: Dict[str, np.ndarray] = {}
    if cache_prot_emb.exists():
        z = np.load(cache_prot_emb, allow_pickle=False)
        for u, m, s in zip(z["uids"], z["mean_emb"], z["std_emb"]):
            prot_means[str(u)] = m
            prot_stds[str(u)] = s
            uids_done.add(str(u))

    print(f"[esm2 pass 1] computing full-length wt profiles for {len(prots):,} proteins ({len(uids_done)} cached)...", flush=True)

    # collect tiling jobs for all proteins
    wt_evol_summary: Dict[str, Dict[str, float]] = {}
    if cache_wt_stats.exists():
        z2 = np.load(cache_wt_stats, allow_pickle=True)
        wt_evol_summary = z2["summary"].item()

    todo = prots[~prots["uniprot_id"].isin(uids_done)].reset_index(drop=True)
    # tile each protein in 1022-aa windows with 512-aa stride for full-length protein summary
    tile_jobs: List[Tuple[str, int, int, str]] = []
    for r in todo.to_dict("records"):
        uid = r["uniprot_id"]
        seq = r["sequence"]
        L = len(seq)
        if L <= 1022:
            tile_jobs.append((uid, 0, L, seq))
        else:
            pos = 0
            while pos < L:
                end = min(L, pos + 1022)
                start = max(0, end - 1022)
                tile_jobs.append((uid, start, end, seq[start:end]))
                if end == L:
                    break
                pos += 512

    # sort by tile length for minimal padding waste
    tile_jobs.sort(key=lambda x: len(x[3]))
    acc_sum: Dict[str, np.ndarray] = {}
    acc_sq: Dict[str, np.ndarray] = {}
    acc_cnt: Dict[str, int] = {}
    acc_ent: Dict[str, List[float]] = {}
    acc_llr: Dict[str, List[float]] = {}

    idx = 0
    pbar = tqdm(total=len(tile_jobs), desc="ESM2 WT full-prot")
    while idx < len(tile_jobs):
        # dynamic token budget (~10k tokens per batch on 24gb L4)
        batch_jobs = []
        max_l = 0
        while idx < len(tile_jobs):
            cand_l = len(tile_jobs[idx][3])
            new_max = max(max_l, cand_l)
            if batch_jobs and new_max * (len(batch_jobs) + 1) > 10240:
                break
            batch_jobs.append(tile_jobs[idx])
            max_l = new_max
            idx += 1

        seqs = [j[3] for j in batch_jobs]
        h_list, lp_list = run_esm_batch(model, tokenizer, seqs, aa_token_ids, device)

        for (uid, s0, s1, subseq), h, lp in zip(batch_jobs, h_list, lp_list):
            h_np = h.cpu().numpy()  # [L_tile, 1280]
            lp_np = lp.cpu().numpy()  # [L_tile, 20]
            if uid not in acc_sum:
                acc_sum[uid] = h_np.sum(axis=0, dtype=np.float64)
                acc_sq[uid] = (h_np.astype(np.float64) ** 2).sum(axis=0)
                acc_cnt[uid] = len(subseq)
                acc_ent[uid] = []
                acc_llr[uid] = []
            else:
                acc_sum[uid] += h_np.sum(axis=0, dtype=np.float64)
                acc_sq[uid] += (h_np.astype(np.float64) ** 2).sum(axis=0)
                acc_cnt[uid] += len(subseq)

            # evolutionary entropy and mean site llr across tile
            probs = np.exp(lp_np)
            ent = -(probs * lp_np).sum(axis=1)
            wt_ids = np.array([AA_TO_IDX.get(a, 0) for a in subseq], dtype=np.int32)
            wt_lp = lp_np[np.arange(len(subseq)), wt_ids]
            mean_llr = (lp_np.sum(axis=1) - wt_lp) / 19.0 - wt_lp
            acc_ent[uid].append(float(ent.mean()))
            acc_llr[uid].append(float(mean_llr.mean()))

        pbar.update(len(batch_jobs))
    pbar.close()

    for uid in acc_sum:
        cnt = max(acc_cnt[uid], 1)
        m = (acc_sum[uid] / cnt).astype(np.float16)
        v = np.maximum(acc_sq[uid] / cnt - (acc_sum[uid] / cnt) ** 2, 1e-8)
        prot_means[uid] = m
        prot_stds[uid] = np.sqrt(v).astype(np.float16)
        wt_evol_summary[uid] = {
            "prot_esm2_ent_mean": float(np.mean(acc_ent[uid])),
            "prot_esm2_llr_mean": float(np.mean(acc_llr[uid])),
        }

    uids_sorted = sorted(prot_means.keys())
    np.savez_compressed(
        cache_prot_emb,
        uids=np.array(uids_sorted),
        mean_emb=np.stack([prot_means[u] for u in uids_sorted], axis=0),
        std_emb=np.stack([prot_stds[u] for u in uids_sorted], axis=0),
    )
    np.savez_compressed(cache_wt_stats, summary=wt_evol_summary)
    print(f"  saved full-length wt embeddings for {len(uids_sorted):,} proteins", flush=True)
    return wt_evol_summary


def extract_dataset_alloperturb(
    df: pd.DataFrame,
    uid_to_seq: Dict[str, str],
    wt_evol_summary: Dict[str, Dict[str, float]],
    model,
    tokenizer,
    aa_token_ids: torch.Tensor,
    device: torch.device,
    name: str,
    save_vectors: bool = True,
) -> None:
    """run matched-context mutant-vs-wt esm2 + 3d allosteric perturbation for one dataset."""
    out_parquet = FEAT_DIR / f"esm2_allo_{name}.parquet"
    out_vec_npz = EMB_DIR / f"esm2_vecs_{name}.npz"
    if out_parquet.exists() and (not save_vectors or out_vec_npz.exists()):
        print(f"  [skip] {out_parquet} already exists", flush=True)
        return

    print(f"[esm2 pass 2] extracting alloperturb-3d for {name} ({len(df):,} variants)...", flush=True)

    # pre-assign snapped 512-aa windows so variants in the same window share 1 wt forward pass
    work_df = df[["uniprot_id", "AA_POSITION", "PROTEIN_REF", "PROTEIN_ALT"]].copy()
    work_df["orig_idx"] = df.index.to_numpy(dtype=np.int64)
    w0s, w1s = [], []
    valid_mask = []
    for uid, pos, ref_aa, alt_aa in zip(
        work_df["uniprot_id"], work_df["AA_POSITION"], work_df["PROTEIN_REF"], work_df["PROTEIN_ALT"]
    ):
        seq = uid_to_seq.get(str(uid), "")
        pos_i = int(pos)
        ok = (
            bool(seq)
            and 1 <= pos_i <= len(seq)
            and seq[pos_i - 1] == str(ref_aa)
            and str(ref_aa) in AA_TO_IDX
            and str(alt_aa) in AA_TO_IDX
        )
        valid_mask.append(ok)
        if ok:
            a, b = snapped_window(pos_i, len(seq))
            w0s.append(a)
            w1s.append(b)
        else:
            w0s.append(0)
            w1s.append(0)

    work_df["w0"] = w0s
    work_df["w1"] = w1s
    work_df = work_df[valid_mask].reset_index(drop=True)
    n_valid = len(work_df)
    print(f"  valid aligned variants for {name}: {n_valid:,}", flush=True)

    # allocate compact vector arrays if requested (float16)
    row_indices_out = np.zeros(n_valid, dtype=np.int64)
    h_wt_site_out = np.zeros((n_valid, 1280), dtype=np.float16) if save_vectors else None
    dh_site_out = np.zeros((n_valid, 1280), dtype=np.float16) if save_vectors else None
    dh_3d_out = np.zeros((n_valid, 1280), dtype=np.float16) if save_vectors else None
    scalar_rows: List[dict] = []

    # group by uniprot_id so 3d ca coords are loaded once per protein
    cursor = 0
    uid_groups = list(work_df.groupby("uniprot_id", sort=False))
    t0 = time.time()

    for uid, ugrp in tqdm(uid_groups, desc=f"AlloPerturb {name}"):
        seq = uid_to_seq[str(uid)]
        # load 3d ca coordinates for 3d shell distance matrix
        ca_by_res: Dict[int, np.ndarray] = {}
        npz3d = PROT_3D_DIR / f"{uid}.npz"
        if npz3d.exists():
            z3 = np.load(npz3d, allow_pickle=False)
            for rnum, xyz in zip(z3["resnums"], z3["CA"].astype(np.float32)):
                ca_by_res[int(rnum)] = xyz

        p_sum = wt_evol_summary.get(str(uid), {"prot_esm2_ent_mean": 1.5, "prot_esm2_llr_mean": -4.0})

        # process each snapped window within this protein
        for (w0, w1), wgrp in ugrp.groupby(["w0", "w1"], sort=False):
            w0_i, w1_i = int(w0), int(w1)
            wt_subseq = seq[w0_i:w1_i]
            Lw = len(wt_subseq)

            # 1. single wt forward pass for this window
            h_wt_list, lp_wt_list = run_esm_batch(model, tokenizer, [wt_subseq], aa_token_ids, device)
            h_wt = h_wt_list[0]    # [Lw, 1280] fp32 on gpu
            lp_wt = lp_wt_list[0]  # [Lw, 20] fp32 on gpu
            p_wt = torch.exp(lp_wt)
            h_wt_norm = torch.linalg.norm(h_wt, dim=-1)  # [Lw]

            # compute per-residue wt evolutionary stats across window for within-window/protein norm
            ent_wt = -(p_wt * lp_wt).sum(dim=-1)  # [Lw]
            wt_aa_ids = torch.tensor([AA_TO_IDX.get(a, 0) for a in wt_subseq], device=device, dtype=torch.long)
            wt_lp_self = lp_wt[torch.arange(Lw, device=device), wt_aa_ids]  # [Lw]
            # mean llr across 19 non-wt substitutions at each position (site evolutionary constraint)
            site_mean_llr_all = ((lp_wt.sum(dim=-1) - wt_lp_self) / 19.0) - wt_lp_self  # [Lw]
            all_llr_mat = lp_wt - wt_lp_self.unsqueeze(-1)  # [Lw, 20]
            win_llr_med = float(all_llr_mat.median().item())
            win_llr_std = max(float(all_llr_mat.std().item()), 0.1)

            site_mean_np = site_mean_llr_all.cpu().numpy()
            ent_np = ent_wt.cpu().numpy()
            site_mean_z, site_mean_pct = within_protein_normalize(site_mean_np)
            ent_z, ent_pct = within_protein_normalize(ent_np)

            # build [Lw, Lw] 3d distance matrix on gpu if 3d coords exist
            has_3d = len(ca_by_res) > 0
            if has_3d:
                coords = np.full((Lw, 3), np.nan, dtype=np.float32)
                for k in range(Lw):
                    c = ca_by_res.get(w0_i + k + 1)
                    if c is not None:
                        coords[k] = c
                valid_c = ~np.isnan(coords[:, 0])
                coords_t = torch.tensor(np.nan_to_num(coords, nan=0.0), device=device)
                valid_t = torch.tensor(valid_c, device=device)
                dist_mat = torch.cdist(coords_t, coords_t)  # [Lw, Lw]
                # invalidate missing coordinates with large distance
                valid_pair = valid_t.unsqueeze(0) & valid_t.unsqueeze(1)
                dist_mat = torch.where(valid_pair, dist_mat, torch.full_like(dist_mat, 1e6))
            else:
                dist_mat = None

            seq_idx_t = torch.arange(Lw, device=device)

            # 2. batch all mutant sequences in this window
            rows_list = wgrp.to_dict("records")
            # dynamic batch size based on window length (fits easily on 24gb L4)
            bs = max(8, min(32, int(12288 // max(Lw, 64))))
            for start in range(0, len(rows_list), bs):
                chunk = rows_list[start:start + bs]
                mut_seqs = []
                local_pos_list = []
                for r in chunk:
                    lp_i = int(r["AA_POSITION"]) - 1 - w0_i
                    local_pos_list.append(lp_i)
                    mut_seqs.append(wt_subseq[:lp_i] + str(r["PROTEIN_ALT"]) + wt_subseq[lp_i + 1:])

                h_mut_list, lp_mut_list = run_esm_batch(model, tokenizer, mut_seqs, aa_token_ids, device)

                for r, lp_i, h_mut, lp_mut in zip(chunk, local_pos_list, h_mut_list, lp_mut_list):
                    ri = AA_TO_IDX[str(r["PROTEIN_REF"])]
                    ai = AA_TO_IDX[str(r["PROTEIN_ALT"])]

                    # exact evolutionary llr features at mutation site
                    wt_lp_v = float(lp_wt[lp_i, ri].item())
                    alt_lp_v = float(lp_wt[lp_i, ai].item())
                    wt_llr = alt_lp_v - wt_lp_v
                    mut_ctx_llr = float((lp_mut[lp_i, ai] - lp_mut[lp_i, ri]).item())
                    site_row_lp = lp_wt[lp_i]
                    wt_rank = float((site_row_lp > lp_wt[lp_i, ri]).sum().item() + 1)
                    alt_rank = float((site_row_lp > lp_wt[lp_i, ai]).sum().item() + 1)
                    top1_prob = float(p_wt[lp_i].max().item())
                    wt_prob = float(p_wt[lp_i, ri].item())
                    alt_prob = float(p_wt[lp_i, ai].item())

                    s_mean = float(site_mean_np[lp_i])
                    llr_rel_site = wt_llr - s_mean
                    llr_z_prot = float(np.clip((wt_llr - win_llr_med) / win_llr_std, -6.0, 6.0))

                    # representation perturbation dh = h_mut - h_wt across entire window
                    dh = h_mut - h_wt  # [Lw, 1280]
                    dh_norms = torch.linalg.norm(dh, dim=-1)  # [Lw]
                    dh_site_vec = dh[lp_i]
                    dh_site_norm = float(dh_norms[lp_i].item())
                    dh_site_rel = dh_site_norm / max(float(h_wt_norm[lp_i].item()), 1e-6)
                    site_cos = float(F.cosine_similarity(h_wt[lp_i].unsqueeze(0), h_mut[lp_i].unsqueeze(0)).item())

                    # per-residue epistatic kl-divergence shift: KL(P_wt(.|j) || P_mut(.|j))
                    kl_vec = (p_wt * (lp_wt - lp_mut)).sum(dim=-1).clamp(min=0.0)  # [Lw]
                    kl_site = float(kl_vec[lp_i].item())

                    seq_sep = (seq_idx_t - lp_i).abs()
                    m_seq_local = (seq_sep >= 1) & (seq_sep <= 5)
                    m_seq_far = seq_sep > 5

                    def safe_mean(t: torch.Tensor, m: torch.Tensor) -> float:
                        return float(t[m].mean().item()) if bool(m.any().item()) else 0.0

                    def safe_max(t: torch.Tensor, m: torch.Tensor) -> float:
                        return float(t[m].max().item()) if bool(m.any().item()) else 0.0

                    dh_seq_local = safe_mean(dh_norms, m_seq_local)
                    kl_seq_local = safe_mean(kl_vec, m_seq_local)

                    if dist_mat is not None:
                        d_row = dist_mat[lp_i]
                        m_3d8 = (d_row < 8.0) & m_seq_far
                        m_3d10_all = (d_row < 10.0) & (seq_sep >= 1)
                        m_3d16 = (d_row >= 8.0) & (d_row < 16.0) & (seq_sep >= 1)
                        m_distal = (d_row >= 16.0) & (d_row < 1e5)

                        dh_3d8 = safe_mean(dh_norms, m_3d8)
                        dh_3d8_max = safe_max(dh_norms, m_3d8)
                        dh_3d16 = safe_mean(dh_norms, m_3d16)
                        dh_distal = safe_mean(dh_norms, m_distal)
                        dh_distal_max = safe_max(dh_norms, m_distal)

                        kl_3d8 = safe_mean(kl_vec, m_3d8)
                        kl_3d16 = safe_mean(kl_vec, m_3d16)
                        kl_distal = safe_mean(kl_vec, m_distal)

                        # evolutionary conservation of direct 3d structural neighborhood
                        m_3d8_any = (d_row < 8.0) & (seq_sep >= 1)
                        evol_shell8_mean = safe_mean(site_mean_llr_all, m_3d8_any)
                        ent_shell8_mean = safe_mean(ent_wt, m_3d8_any)

                        if bool(m_3d10_all.any().item()):
                            dh_3d_vec = dh[m_3d10_all].mean(dim=0)
                        else:
                            dh_3d_vec = dh[m_seq_local].mean(dim=0) if bool(m_seq_local.any().item()) else dh_site_vec
                    else:
                        dh_3d8 = dh_seq_local
                        dh_3d8_max = safe_max(dh_norms, m_seq_local)
                        dh_3d16 = safe_mean(dh_norms, (seq_sep > 5) & (seq_sep <= 20))
                        dh_distal = safe_mean(dh_norms, seq_sep > 20)
                        dh_distal_max = safe_max(dh_norms, seq_sep > 20)
                        kl_3d8 = kl_seq_local
                        kl_3d16 = safe_mean(kl_vec, (seq_sep > 5) & (seq_sep <= 20))
                        kl_distal = safe_mean(kl_vec, seq_sep > 20)
                        evol_shell8_mean = s_mean
                        ent_shell8_mean = float(ent_np[lp_i])
                        dh_3d_vec = dh[m_seq_local].mean(dim=0) if bool(m_seq_local.any().item()) else dh_site_vec

                    kl_non_self_sum = float((kl_vec.sum() - kl_vec[lp_i]).item())
                    dh_win_mean = float(dh_norms.mean().item())

                    rec = {
                        "row_idx": int(r["orig_idx"]),
                        "esm2_wt_llr": wt_llr,
                        "esm2_mut_ctx_llr": mut_ctx_llr,
                        "esm2_llr_asym": mut_ctx_llr - wt_llr,
                        "esm2_wt_logp": wt_lp_v,
                        "esm2_alt_logp": alt_lp_v,
                        "esm2_wt_prob": wt_prob,
                        "esm2_alt_prob": alt_prob,
                        "esm2_top1_prob": top1_prob,
                        "esm2_wt_rank": wt_rank,
                        "esm2_alt_rank": alt_rank,
                        "esm2_is_wt_consensus": float(wt_rank == 1.0),
                        "esm2_to_consensus": float(alt_rank == 1.0),
                        "esm2_entropy": float(ent_np[lp_i]),
                        "esm2_ent_z": float(ent_z[lp_i]),
                        "esm2_ent_pct": float(ent_pct[lp_i]),
                        "esm2_site_mean_llr": s_mean,
                        "esm2_site_mean_z": float(site_mean_z[lp_i]),
                        "esm2_site_mean_pct": float(site_mean_pct[lp_i]),
                        "esm2_llr_rel_site": llr_rel_site,
                        "esm2_llr_z_prot": llr_z_prot,
                        "esm2_evol_shell8_mean": evol_shell8_mean,
                        "esm2_ent_shell8_mean": ent_shell8_mean,
                        "esm2_evol_site_minus_shell": s_mean - evol_shell8_mean,
                        # alloperturb-3d perturbation & epistatic coupling features
                        "allo_dh_site_norm": dh_site_norm,
                        "allo_dh_site_rel": dh_site_rel,
                        "allo_site_cos": site_cos,
                        "allo_dh_seq_local": dh_seq_local,
                        "allo_dh_3d8": dh_3d8,
                        "allo_dh_3d8_max": dh_3d8_max,
                        "allo_dh_3d16": dh_3d16,
                        "allo_dh_distal": dh_distal,
                        "allo_dh_distal_max": dh_distal_max,
                        "allo_dh_win_mean": dh_win_mean,
                        "allo_prop_3d8_vs_site": dh_3d8 / (dh_site_norm + 1e-6),
                        "allo_prop_distal_vs_site": dh_distal / (dh_site_norm + 1e-6),
                        "allo_prop_3d8_vs_seq": dh_3d8 / (dh_seq_local + 1e-6),
                        "allo_prop_distal_vs_seq": dh_distal / (dh_seq_local + 1e-6),
                        "allo_kl_site": kl_site,
                        "allo_kl_seq_local": kl_seq_local,
                        "allo_kl_3d8": kl_3d8,
                        "allo_kl_3d16": kl_3d16,
                        "allo_kl_distal": kl_distal,
                        "allo_kl_total_other": kl_non_self_sum,
                        "allo_kl_distal_ratio": kl_distal / (kl_seq_local + 1e-6),
                        "prot_esm2_ent_mean": p_sum["prot_esm2_ent_mean"],
                        "prot_esm2_llr_mean": p_sum["prot_esm2_llr_mean"],
                    }
                    scalar_rows.append(rec)

                    row_indices_out[cursor] = int(r["orig_idx"])
                    if save_vectors:
                        h_wt_site_out[cursor] = h_wt[lp_i].half().cpu().numpy()
                        dh_site_out[cursor] = dh_site_vec.half().cpu().numpy()
                        dh_3d_out[cursor] = dh_3d_vec.half().cpu().numpy()
                    cursor += 1

    elapsed = time.time() - t0
    out_df = pd.DataFrame(scalar_rows)
    out_df.to_parquet(out_parquet, index=False)
    print(f"  wrote {out_parquet} ({len(out_df):,} rows, {out_df.shape[1]} cols) in {elapsed:.1f}s", flush=True)

    if save_vectors:
        np.savez(
            out_vec_npz,
            row_idx=row_indices_out[:cursor],
            h_wt_site=h_wt_site_out[:cursor],
            dh_site=dh_site_out[:cursor],
            dh_3d=dh_3d_out[:cursor],
        )
        print(f"  wrote {out_vec_npz} ({cursor:,} x 1280 float16 vectors)", flush=True)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[esm2 alloperturb-3d] loading {MODEL_NAME} on {device} (bf16)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForMaskedLM.from_pretrained(MODEL_NAME, torch_dtype=torch.bfloat16).to(device).eval()

    aa_token_ids = torch.tensor(
        [tokenizer.convert_tokens_to_ids(a) for a in AA_LIST],
        device=device,
        dtype=torch.long,
    )

    prots = pd.read_parquet(DATA / "proteins.parquet")
    uid_to_seq = dict(zip(prots["uniprot_id"], prots["sequence"]))

    # pass 1: whole-protein wt summaries (for gene-prior branch & jennie baseline reproduction)
    wt_evol_summary = compute_protein_wt_summaries(prots, model, tokenizer, aa_token_ids, device)

    # pass 2: full matched-context alloperturb-3d on glof, gerasimavicius hgmd, and key dms assays
    glof = pd.read_parquet(DATA / "glof_aligned.parquet")
    gera = pd.read_parquet(DATA / "gerasimavicius_aligned.parquet")

    extract_dataset_alloperturb(
        glof[glof["seq_match"] & glof["has_pdb"]],
        uid_to_seq, wt_evol_summary, model, tokenizer, aa_token_ids, device,
        name="glof", save_vectors=True,
    )
    extract_dataset_alloperturb(
        gera[gera["seq_match"] & gera["has_pdb"]],
        uid_to_seq, wt_evol_summary, model, tokenizer, aa_token_ids, device,
        name="gera", save_vectors=True,
    )

    dms_path = DATA / "dms_aligned.parquet"
    if dms_path.exists():
        dms = pd.read_parquet(dms_path)
        # run full alloperturb-3d on key experimental gof/lof dms assays (gck, mapk1, src, pten, scn5a)
        key_assays = {
            "HXK4_HUMAN_Gersing_2022_activity",
            "MK01_HUMAN_Brenan_2016",
            "SRC_HUMAN_Ahler_2019",
            "PTEN_HUMAN_Mighell_2018",
            "SCN5A_HUMAN_Glazer_2019",
        }
        dms_sub = dms[dms["assay"].isin(key_assays)]
        extract_dataset_alloperturb(
            dms_sub,
            uid_to_seq, wt_evol_summary, model, tokenizer, aa_token_ids, device,
            name="dms", save_vectors=True,
        )


if __name__ == "__main__":
    main()
