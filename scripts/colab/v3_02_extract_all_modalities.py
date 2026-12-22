"""signfold v3.0 step 2: extract all 6 biophysical modalities across glof and all
untouched external benchmarks (hgmd, premode ckb/cancer/heyne, 8 proteingym dms)
plus official published jennie (glof_clf.pkl) scores on all external variants.

modalities extracted (each cached cleanly to /content/work_v3/features/):
  1. 3d geometry + shrake-rupley rsa + gnm dynamics + contact graph + uniprot 3d
     physical functional-site distances (zero disease/variant labels)
  2. pesto 5-channel 3d interfaceome (protein, dna/rna, ion, ligand, lipid)
  3. vectorized thermompnn ddg + strictly masked-self proteinmpnn inverse folding
  4. foldseek 3di + saprot 650m af2 full-length structure-aware log-likelihoods
  5. full-length tiled esm-2 650m wt profiles + protein mean/std embeddings (all 2,809+ genes)
  6. official published jennie (glof_clf.pkl) on all untouched external validation tables
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from tqdm import tqdm

warnings.filterwarnings("ignore")

for cand in ["/content/project/src", str(Path(__file__).resolve().parents[2] / "src")]:
    if os.path.isdir(cand) and cand not in sys.path:
        sys.path.insert(0, cand)

from signfold.biophysics import (
    AA_LIST,
    AA_TO_IDX,
    compute_aa_substitution_features,
    extract_protein_3d_features,
    within_protein_normalize,
)

WORK = Path("/content/work_v3")
DATA = WORK / "data"
PDB_DIR = DATA / "af2_pdb"
FEAT = WORK / "features"
PROT_3D = FEAT / "prot_3d"
PROT_PESTO = FEAT / "prot_pesto"
PROT_STAB = FEAT / "prot_stab"
PROT_SAPROT = FEAT / "prot_saprot"
PROT_ESM2 = FEAT / "prot_esm2"
for d in [FEAT, PROT_3D, PROT_PESTO, PROT_STAB, PROT_SAPROT, PROT_ESM2]:
    d.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 1. 3D GEOMETRY + GNM + UNIPROT 3D PHYSICAL FUNCTIONAL-SITE DISTANCES (CPU)
# =============================================================================
def _compute_uniprot_3d_site_features(resnums: np.ndarray, ca: np.ndarray, phys_json: str) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """compute per-residue flags and exact 3d euclidean distances to wild-type physical sites."""
    L = len(resnums)
    r_to_i = {int(r): i for i, r in enumerate(resnums)}
    phys = json.loads(phys_json) if phys_json and phys_json != "nan" else {}

    def range_indices(types: List[str]) -> np.ndarray:
        idxs = set()
        for t in types:
            for s, e in phys.get(t, []):
                for pos in range(int(s), int(e) + 1):
                    if pos in r_to_i:
                        idxs.add(r_to_i[pos])
        return np.array(sorted(idxs), dtype=np.int32)

    def dist_and_flag(idxs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        flag = np.zeros(L, dtype=np.float32)
        if len(idxs) == 0:
            return flag, np.full(L, 40.0, dtype=np.float32), np.zeros(L, dtype=np.float32)
        flag[idxs] = 1.0
        tree = cKDTree(ca[idxs])
        d, _ = tree.query(ca, k=1)
        d = np.clip(d.astype(np.float32), 0.0, 40.0)
        near8 = (d <= 8.0).astype(np.float32)
        return flag, d, near8

    act_i = range_indices(["Active site"])
    bind_i = range_indices(["Binding site"])
    dis_i = range_indices(["Disulfide bond"])
    ptm_i = range_indices(["Modified residue", "Glycosylation", "Lipidation"])
    tm_i = range_indices(["Transmembrane", "Intramembrane"])
    ext_i = range_indices(["Topo_Extracellular"])
    cyt_i = range_indices(["Topo_Cytoplasmic"])
    dna_i = range_indices(["DNA binding", "Zinc finger"])
    coil_i = range_indices(["Coiled coil"])
    dom_i = range_indices(["Domain"])
    sig_i = range_indices(["Signal", "Propeptide"])
    mot_i = range_indices(["Motif", "Region"])

    is_act, d_act, n8_act = dist_and_flag(act_i)
    is_bind, d_bind, n8_bind = dist_and_flag(bind_i)
    is_dis, d_dis, n8_dis = dist_and_flag(dis_i)
    is_ptm, d_ptm, n8_ptm = dist_and_flag(ptm_i)
    is_tm, d_tm, _ = dist_and_flag(tm_i)
    is_dna, d_dna, _ = dist_and_flag(dna_i)
    is_ext = np.zeros(L, dtype=np.float32); is_ext[ext_i] = 1.0
    is_cyt = np.zeros(L, dtype=np.float32); is_cyt[cyt_i] = 1.0
    is_coil = np.zeros(L, dtype=np.float32); is_coil[coil_i] = 1.0
    is_dom = np.zeros(L, dtype=np.float32); is_dom[dom_i] = 1.0
    is_sig = np.zeros(L, dtype=np.float32); is_sig[sig_i] = 1.0
    is_mot = np.zeros(L, dtype=np.float32); is_mot[mot_i] = 1.0

    # 3d distance to any annotated functional switch (active, binding, disulfide, ptm, dna)
    any_func = np.unique(np.concatenate([act_i, bind_i, dis_i, ptm_i, dna_i])) if any(len(a) > 0 for a in [act_i, bind_i, dis_i, ptm_i, dna_i]) else np.array([], dtype=np.int32)
    _, d_any_func, n8_any_func = dist_and_flag(any_func)

    # sequence distance to nearest domain boundary (hinge/linker enrichment)
    bounds = []
    for s, e in phys.get("Domain", []):
        bounds.extend([int(s), int(e)])
    if bounds:
        b_arr = np.array(bounds, dtype=np.float32)
        d_dom_b = np.min(np.abs(resnums[:, None].astype(np.float32) - b_arr[None, :]), axis=1)
        d_dom_b = np.clip(d_dom_b, 0.0, 200.0).astype(np.float32)
    else:
        d_dom_b = np.full(L, 200.0, dtype=np.float32)

    site_dict = {
        "up_is_act": is_act, "up_dist3d_act": d_act, "up_near8_act": n8_act,
        "up_is_bind": is_bind, "up_dist3d_bind": d_bind, "up_near8_bind": n8_bind,
        "up_is_disulf": is_dis, "up_dist3d_disulf": d_dis, "up_near8_disulf": n8_dis,
        "up_is_ptm": is_ptm, "up_dist3d_ptm": d_ptm, "up_near8_ptm": n8_ptm,
        "up_is_tm": is_tm, "up_dist3d_tm": d_tm,
        "up_is_dna_znf": is_dna, "up_dist3d_dna_znf": d_dna,
        "up_is_extracell": is_ext, "up_is_cytoplasm": is_cyt,
        "up_is_coiled": is_coil, "up_is_domain": is_dom,
        "up_is_sig_propep": is_sig, "up_is_motif_reg": is_mot,
        "up_dist3d_any_func": d_any_func, "up_near8_any_func": n8_any_func,
        "up_dist1d_dom_bound": d_dom_b,
    }
    prot_sum = {
        "prot_up_n_act": float(len(act_i)),
        "prot_up_n_bind": float(len(bind_i)),
        "prot_up_n_disulf": float(len(phys.get("Disulfide bond", []))),
        "prot_up_n_ptm": float(len(ptm_i)),
        "prot_up_frac_tm": float(is_tm.mean()),
        "prot_up_n_tm_helices": float(len(phys.get("Transmembrane", []))),
        "prot_up_frac_extracell": float(is_ext.mean()),
        "prot_up_frac_cytoplasm": float(is_cyt.mean()),
        "prot_up_frac_dna_znf": float(is_dna.mean()),
        "prot_up_frac_coiled": float(is_coil.mean()),
        "prot_up_frac_domain": float(is_dom.mean()),
        "prot_up_has_signal": float(len(phys.get("Signal", [])) > 0),
    }
    return site_dict, prot_sum


def _worker_3d_one(args: Tuple[str, str, str]) -> Tuple[str, Optional[dict]]:
    uid, pdb_fn, phys_json = args
    out_p = PROT_3D / f"{uid}.npz"
    meta_p = PROT_3D / f"{uid}.json"
    if out_p.exists() and meta_p.exists():
        return uid, json.loads(meta_p.read_text())
    try:
        d3d = extract_protein_3d_features(PDB_DIR / pdb_fn)
        norm_keys = [
            "plddt", "plddt_grad", "rsa", "rsa_shell8_mean", "cn8", "cn12", "cn8_long",
            "hse_ratio", "dir_occlusion", "depth_to_surface", "dist_centroid_norm", "pocket_concavity",
            "gnm_msf_slow", "gnm_hinge_strain", "gnm_prs_eff", "gnm_prs_sens",
            "graph_clustering", "graph_closeness", "graph_betweenness", "graph_pagerank", "graph_long_range_ratio",
        ]
        for k in norm_keys:
            z, pct = within_protein_normalize(d3d[k])
            d3d[f"{k}_z"] = z
            d3d[f"{k}_pct"] = pct

        up_site, up_prot = _compute_uniprot_3d_site_features(d3d["resnums"], d3d["CA"], phys_json)
        d3d.update(up_site)

        save_dict = {k: v for k, v in d3d.items() if isinstance(v, np.ndarray)}
        np.savez_compressed(out_p, **save_dict)

        prot_meta = {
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
            **up_prot,
        }
        meta_p.write_text(json.dumps(prot_meta))
        return uid, prot_meta
    except Exception:
        return uid, None


def step1_extract_3d_and_uniprot(prots: pd.DataFrame) -> Dict[str, dict]:
    print("\n[MODALITY 1/6] extracting 3D geometry, GNM dynamics & UniProt 3D functional distances...", flush=True)
    sub = prots[prots["has_pdb"]]
    tasks = list(zip(sub["uniprot_id"], sub["pdb_file"], sub["phys_features_json"]))
    prot_3d_meta: Dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=min(10, os.cpu_count() or 4)) as ex:
        futs = [ex.submit(_worker_3d_one, t) for t in tasks]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="3D+GNM+UniProt"):
            uid, m = fut.result()
            if m is not None:
                prot_3d_meta[uid] = m
    print(f"  extracted 3D+UniProt features for {len(prot_3d_meta):,} / {len(sub):,} proteins", flush=True)
    return prot_3d_meta


# =============================================================================
# 2. PESTO 5-CHANNEL 3D QUATERNARY INTERFACEOME (GPU)
# =============================================================================
@torch.inference_mode()
def step2_extract_pesto(prots: pd.DataFrame, device: torch.device) -> Dict[str, dict]:
    print("\n[MODALITY 2/6] running PeSTo 5-channel 3D interfaceome (protein/DNA/ion/ligand/lipid)...", flush=True)
    pesto_root = Path("/content/PeSTo")
    if not pesto_root.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/LBM-EPFL/PeSTo.git", str(pesto_root)], check=True)
    save_path = pesto_root / "model" / "save" / "i_v4_1_2021-09-07_11-21"
    for p in (str(pesto_root), str(save_path)):
        if p not in sys.path:
            sys.path.insert(0, p)

    for _a, _t in [("object", object), ("float", float), ("int", int), ("bool", bool)]:
        if not hasattr(np, _a):
            setattr(np, _a, _t)

    from config import config_model
    from model import Model as PeSToModel
    from src.data_encoding import encode_features, encode_structure, extract_topology
    from src.dataset import StructuresDataset
    from src.structure import concatenate_chains

    model = PeSToModel(config_model)
    model.load_state_dict(torch.load(save_path / "model_ckpt.pt", map_location="cpu", weights_only=False))
    model = model.to(device).eval()

    ch_names = ["prot", "dna", "ion", "lig", "lip"]
    pesto_meta: Dict[str, dict] = {}
    sub = prots[prots["has_pdb"]]

    for uid, pdb_fn in tqdm(list(zip(sub["uniprot_id"], sub["pdb_file"])), desc="PeSTo 5-ch"):
        out_p = PROT_PESTO / f"{uid}.npz"
        meta_p = PROT_PESTO / f"{uid}.json"
        if out_p.exists() and meta_p.exists():
            pesto_meta[uid] = json.loads(meta_p.read_text())
            continue
        p3d_path = PROT_3D / f"{uid}.npz"
        if not p3d_path.exists():
            continue
        try:
            d3d = np.load(p3d_path)
            resnums_3d = d3d["resnums"]
            ca_3d = d3d["CA"]
            L3 = len(resnums_3d)

            # run PeSTo on PDB directly via StructuresDataset
            ds = StructuresDataset([str(PDB_DIR / pdb_fn)], with_preprocessing=True)
            subunits, _ = ds[0]
            structure = concatenate_chains(subunits)

            # skip giant >20,000-atom structures (>~2,400 aa) where PeSTo O(N^2) pairwise topology exceeds RAM
            if structure["xyz"].shape[0] > 20000:
                continue
            X, M = encode_structure(structure)
            q = encode_features(structure)[0]
            if device.type != "cuda":
                ids_topk, _, _, _, _ = extract_topology(X, 64)
                z = model(X, ids_topk, q, M.float())
                probs = torch.sigmoid(z.float()).cpu().numpy().astype(np.float32)
            else:
                Xg = X.to(device)
                ids_topk, _, _, _, _ = extract_topology(Xg, 64)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z = model(Xg, ids_topk, q.to(device), M.float().to(device))
                probs = torch.sigmoid(z.float()).cpu().numpy().astype(np.float32)  # [L_res, 5]
                del Xg, ids_topk, z
                if len(pesto_meta) % 100 == 0:
                    torch.cuda.empty_cache()

            # align PeSTo residue order (unique resids in structure) to d3d resnums
            # M has shape [N_atoms, L_res]; get residue number for each column of M
            resids_atom = structure["resid"]
            M_np = M.numpy() if torch.is_tensor(M) else np.asarray(M)
            # first atom index per residue column
            first_atoms = np.argmax(M_np, axis=0)
            pesto_resnums = resids_atom[first_atoms].astype(np.int32)
            pr_map = {int(r): i for i, r in enumerate(pesto_resnums)}

            aligned = np.zeros((L3, 5), dtype=np.float32)
            for i, r in enumerate(resnums_3d):
                if int(r) in pr_map and pr_map[int(r)] < len(probs):
                    aligned[i] = probs[pr_map[int(r)]]

            # 8A 3D contact-shell mean of PeSTo probabilities
            tree_ca = cKDTree(ca_3d)
            shell8 = aligned.copy()
            for i, js in enumerate(tree_ca.query_ball_tree(tree_ca, r=8.0)):
                oth = [j for j in js if j != i]
                if oth:
                    shell8[i] = aligned[oth].mean(axis=0)

            save_d = {"resnums": resnums_3d}
            p_any = aligned.max(axis=1)
            p_nonprot = aligned[:, 1:].max(axis=1)
            save_d["pesto_any_max"] = p_any
            save_d["pesto_nonprot_max"] = p_nonprot
            save_d["pesto_any_shell8"] = shell8.max(axis=1)
            az, ap = within_protein_normalize(p_any)
            save_d["pesto_any_z"] = az; save_d["pesto_any_pct"] = ap
            nz, npct = within_protein_normalize(p_nonprot)
            save_d["pesto_nonprot_z"] = nz; save_d["pesto_nonprot_pct"] = npct

            pmeta = {"prot_pesto_any_mean": float(p_any.mean()), "prot_pesto_any_frac50": float((p_any >= 0.5).mean())}
            for ci, cname in enumerate(ch_names):
                v = aligned[:, ci]
                z, pct = within_protein_normalize(v)
                save_d[f"pesto_{cname}"] = v
                save_d[f"pesto_{cname}_z"] = z
                save_d[f"pesto_{cname}_pct"] = pct
                save_d[f"pesto_{cname}_shell8"] = shell8[:, ci]
                pmeta[f"prot_pesto_{cname}_mean"] = float(v.mean())
                pmeta[f"prot_pesto_{cname}_p90"] = float(np.percentile(v, 90))
                pmeta[f"prot_pesto_{cname}_frac50"] = float((v >= 0.5).mean())

            np.savez_compressed(out_p, **save_d)
            meta_p.write_text(json.dumps(pmeta))
            pesto_meta[uid] = pmeta
        except Exception as exc:
            if len(pesto_meta) < 3:
                print(f"  PeSTo warn {uid}: {exc}", flush=True)
            continue

    del model
    torch.cuda.empty_cache()
    print(f"  extracted PeSTo 5-ch interfaces for {len(pesto_meta):,} / {len(sub):,} proteins", flush=True)
    assert len(pesto_meta) > 2500, f"PeSTo extraction failed: only {len(pesto_meta)} proteins succeeded!"
    return pesto_meta


# =============================================================================
# 3. THERMOMPNN ddG + STRICTLY MASKED-SELF PROTEINMPNN (GPU)
# =============================================================================
@torch.inference_mode()
def step3_extract_thermompnn(prots: pd.DataFrame, device: torch.device) -> Dict[str, dict]:
    print("\n[MODALITY 3/6] running vectorized ThermoMPNN ddG + masked-self ProteinMPNN...", flush=True)
    tdir = Path("/content/ThermoMPNN")
    if not tdir.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/Kuhlman-Lab/ThermoMPNN.git", str(tdir)], check=True)
    if str(tdir) not in sys.path:
        sys.path.insert(0, str(tdir))

    from omegaconf import OmegaConf
    from protein_mpnn_utils import alt_parse_PDB, cat_neighbors_nodes, gather_nodes, tied_featurize
    if "/content/ThermoMPNN" not in sys.path:
        sys.path.insert(0, "/content/ThermoMPNN")
    from transfer_model import ALPHABET, TransferModel

    cfg = OmegaConf.create({
        "platform": {"thermompnn_dir": str(tdir)},
        "model": {
            "hidden_dims": [64, 32], "subtract_mut": True, "num_final_layers": 2,
            "freeze_weights": True, "load_pretrained": True, "lightattn": True, "lr_schedule": True,
        },
        "decoding_order": "left-to-right",
    })
    tm = TransferModel(cfg)
    ckpt = torch.load(tdir / "models" / "thermoMPNN_default.pt", map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    tm.load_state_dict({(k[6:] if k.startswith("model.") else k): v for k, v in sd.items()}, strict=False)
    tm = tm.to(device).eval()
    pm = tm.prot_mpnn
    mpnn_map = {a: i for i, a in enumerate(ALPHABET[:20])}

    stab_meta: Dict[str, dict] = {}
    sub = prots[prots["has_pdb"]]
    for uid, pdb_fn in tqdm(list(zip(sub["uniprot_id"], sub["pdb_file"])), desc="Thermo+MPNN"):
        out_p = PROT_STAB / f"{uid}.npz"
        meta_p = PROT_STAB / f"{uid}.json"
        if out_p.exists() and meta_p.exists():
            stab_meta[uid] = json.loads(meta_p.read_text())
            continue
        p3d_path = PROT_3D / f"{uid}.npz"
        if not p3d_path.exists():
            continue
        try:
            d3d = np.load(p3d_path)
            pdb_dict = alt_parse_PDB(str(PDB_DIR / pdb_fn), "A")[0]
            L_pdb = len(pdb_dict["seq"])
            tf_out = tied_featurize([pdb_dict], device, None, None, None, None, None, None, ca_only=False)
            X, S, mask, _, chain_M, chain_enc = tf_out[0], tf_out[1], tf_out[2], tf_out[3], tf_out[4], tf_out[5]
            residue_idx = tf_out[12]

            all_hid, mpnn_emb_s, _ = pm(X, S, mask, chain_M, residue_idx, chain_enc, None)
            mpnn_hid = torch.cat(all_hid[:tm.num_final_layers], dim=-1)
            lin_all = torch.cat([mpnn_hid[0], mpnn_emb_s[0]], dim=-1)
            if tm.lightattn:
                x_in = lin_all.unsqueeze(-1)
                o = tm.light_attention.dropout(tm.light_attention.feature_convolution(x_in))
                att = tm.light_attention.attention_convolution(x_in)
                lin_all = (o * tm.light_attention.softmax(att)).squeeze(-1)
            raw_ddg = tm.ddg_out(tm.both_out(lin_all).unsqueeze(-1)).squeeze(-1)
            wt_idx_t = S[0].long()
            ddg_mat = (raw_ddg - raw_ddg[torch.arange(L_pdb, device=device), wt_idx_t].unsqueeze(-1))[:, :20].float().cpu().numpy()

            E, E_idx = pm.features(X, mask, residue_idx, chain_enc)
            h_V_enc = torch.zeros((E.shape[0], E.shape[1], E.shape[-1]), device=device)
            h_E = pm.W_e(E)
            m_att = mask.unsqueeze(-1) * gather_nodes(mask.unsqueeze(-1), E_idx).squeeze(-1)
            for layer in pm.encoder_layers:
                h_V_enc, h_E = layer(h_V_enc, h_E, E_idx, mask, m_att)

            h_EXV_zero = cat_neighbors_nodes(h_V_enc, cat_neighbors_nodes(torch.zeros_like(h_V_enc), h_E, E_idx), E_idx)
            h_bb = h_V_enc
            for layer in pm.decoder_layers:
                h_bb = layer(h_bb, h_EXV_zero, mask)
            logp_bb = F.log_softmax(pm.W_out(h_bb)[0], dim=-1)[:, :20].float().cpu().numpy()

            h_ES = cat_neighbors_nodes(pm.W_s(S), h_E, E_idx)
            self_i = torch.arange(L_pdb, device=device).view(1, L_pdb, 1)
            m_ns = (E_idx != self_i).float().unsqueeze(-1)
            m_1d = mask.view(1, L_pdb, 1, 1)
            h_ctx = h_V_enc
            for layer in pm.decoder_layers:
                h_ESV = (m_1d * m_ns) * cat_neighbors_nodes(h_ctx, h_ES, E_idx) + (m_1d * (1.0 - m_ns)) * h_EXV_zero
                h_ctx = layer(h_ctx, h_ESV, mask)
            logp_ctx = F.log_softmax(pm.W_out(h_ctx)[0], dim=-1)[:, :20].float().cpu().numpy()

            wt_i_arr = np.clip([mpnn_map.get(a, 0) for a in pdb_dict["seq"]], 0, 19)
            ddg_site_mean = np.array([np.delete(ddg_mat[i], wt_i_arr[i]).mean() for i in range(L_pdb)], dtype=np.float32)
            ddg_site_fd = np.array([(np.delete(ddg_mat[i], wt_i_arr[i]) > 1.0).mean() for i in range(L_pdb)], dtype=np.float32)
            p_bb = np.exp(logp_bb - np.logaddexp.reduce(logp_bb, axis=1, keepdims=True))
            p_ctx = np.exp(logp_ctx - np.logaddexp.reduce(logp_ctx, axis=1, keepdims=True))
            bb_ent = -(p_bb * np.log(np.clip(p_bb, 1e-12, 1.0))).sum(axis=1).astype(np.float32)
            ctx_ent = -(p_ctx * np.log(np.clip(p_ctx, 1e-12, 1.0))).sum(axis=1).astype(np.float32)
            ctx_wt_lp = logp_ctx[np.arange(L_pdb), wt_i_arr].astype(np.float32)

            ddg_shell8 = ddg_site_mean.copy()
            ca_3d = d3d["CA"][:L_pdb]
            if len(ca_3d) == L_pdb:
                tree_ca = cKDTree(ca_3d)
                for i, js in enumerate(tree_ca.query_ball_tree(tree_ca, r=8.0)):
                    oth = [j for j in js if j != i]
                    if oth:
                        ddg_shell8[i] = float(ddg_site_mean[oth].mean())

            np.savez_compressed(
                out_p,
                resnums=d3d["resnums"][:L_pdb],
                ddg_mat=ddg_mat.astype(np.float16),
                logp_bb=logp_bb.astype(np.float16),
                logp_ctx=logp_ctx.astype(np.float16),
                ddg_site_mean=ddg_site_mean,
                ddg_site_fd=ddg_site_fd,
                ddg_shell8=ddg_shell8,
                bb_ent=bb_ent,
                ctx_ent=ctx_ent,
                ctx_wt_lp=ctx_wt_lp,
            )
            pm_d = {
                "prot_ddg_mean": float(ddg_site_mean.mean()),
                "prot_ddg_frac_destab": float(ddg_site_fd.mean()),
                "prot_bb_ent_mean": float(bb_ent.mean()),
                "prot_ctx_ent_mean": float(ctx_ent.mean()),
            }
            meta_p.write_text(json.dumps(pm_d))
            stab_meta[uid] = pm_d
        except Exception:
            continue

    del tm
    torch.cuda.empty_cache()
    print(f"  extracted ThermoMPNN + ProteinMPNN for {len(stab_meta):,} / {len(sub):,} proteins", flush=True)
    return stab_meta


# =============================================================================
# 4. FOLDSEEK 3Di + SAPROT 650M AF2 STRUCTURE-AWARE PLM (GPU)
# =============================================================================
@torch.inference_mode()
def step4_extract_saprot(prots: pd.DataFrame, device: torch.device) -> Dict[str, dict]:
    print("\n[MODALITY 4/6] running Foldseek 3Di + SaProt_650M_AF2 structure-aware PLM...", flush=True)
    fs_bin = Path("/content/foldseek/bin/foldseek")
    if not fs_bin.exists():
        subprocess.run(
            "wget -q https://mmseqs.com/foldseek/foldseek-linux-avx2.tar.gz -O /tmp/fs.tar.gz && tar -xzf /tmp/fs.tar.gz -C /content && rm -f /tmp/fs.tar.gz",
            shell=True, check=True,
        )

    # extract 3Di strings for ALL PDBs in one fast foldseek batch call!
    tsv_3di = FEAT / "foldseek_3di.tsv"
    if not tsv_3di.exists():
        subprocess.run(
            [str(fs_bin), "structureto3didescriptor", str(PDB_DIR), str(tsv_3di), "--threads", "12", "-v", "0"],
            check=True,
        )

    # parse foldseek tsv: col0=filename, col1=AA seq, col2=3Di uppercase seq
    uid_to_3di: Dict[str, Tuple[str, str]] = {}
    with open(tsv_3di) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            fname = os.path.basename(parts[0])
            toks = fname.split("-")
            if len(toks) >= 2:
                uid = toks[1]
                uid_to_3di[uid] = (parts[1], parts[2].lower())
    print(f"  foldseek extracted 3Di descriptors for {len(uid_to_3di):,} proteins", flush=True)

    from transformers import AutoModelForMaskedLM, AutoTokenizer
    saprot_name = "westlake-repl/SaProt_650M_AF2"
    tok = AutoTokenizer.from_pretrained(saprot_name)
    model = AutoModelForMaskedLM.from_pretrained(saprot_name, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32).to(device).eval()

    # build exact [20, 21] token-id matrix mapping each AA to its 21 (AA + 3Di/#) vocab IDs!
    vocab = tok.get_vocab()
    s3di_chars = list("acdefghiklmnpqrstvwy#")
    aa_3di_ids = torch.zeros((20, len(s3di_chars)), dtype=torch.long, device=device)
    s3di_to_col = {c: j for j, c in enumerate(s3di_chars)}
    for ai, aa in enumerate(AA_LIST):
        for sj, sc in enumerate(s3di_chars):
            aa_3di_ids[ai, sj] = vocab.get(f"{aa}{sc}", tok.unk_token_id)

    def run_saprot_protein(aa_seq: str, s3di: str, plddt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """return marginal [L, 20] and fixed-3Di [L, 20] AA log-probs across full length (tiled)."""
        L = len(aa_seq)
        # mask 3Di to '#' where pLDDT < 70 per official SaProt AF2 protocol; map rare non-20 AAs to 'A'
        masked_3di = [s3di[i] if (i < len(plddt) and plddt[i] >= 70.0 and s3di[i] in s3di_to_col) else "#" for i in range(L)]
        sa_tokens = [f"{(aa_seq[i] if aa_seq[i] in AA_TO_IDX else 'A')}{masked_3di[i]}" for i in range(L)]

        marg_lp = np.zeros((L, 20), dtype=np.float32)
        fix_lp = np.zeros((L, 20), dtype=np.float32)
        counts = np.zeros(L, dtype=np.float32)

        win, stride = 512, 384
        starts = [0] if L <= win else list(range(0, max(1, L - win + 1), stride))
        if L > win and starts[-1] + win < L:
            starts.append(L - win)

        for st in starts:
            en = min(L, st + win)
            sub_str = "".join(sa_tokens[st:en])
            enc = tok(sub_str, return_tensors="pt", add_special_tokens=True)
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits[0, 1:1 + (en - st)].float()  # [Lw, V]
            lp_v = F.log_softmax(logits, dim=-1)
            # gather [Lw, 20, 21] -> marginal over 3Di via logsumexp -> renorm over 20 AAs
            sub_lp = lp_v[:, aa_3di_ids]  # [Lw, 20, 21]
            m_lp = F.log_softmax(torch.logsumexp(sub_lp, dim=-1), dim=-1).cpu().numpy()
            # fixed-WT-3Di log-probs across 20 AAs
            s_cols = torch.tensor([s3di_to_col[masked_3di[st + k]] for k in range(en - st)], device=device)
            f_raw = sub_lp[torch.arange(en - st, device=device), :, s_cols]  # [Lw, 20]
            f_lp = F.log_softmax(f_raw, dim=-1).cpu().numpy()

            marg_lp[st:en] += m_lp
            fix_lp[st:en] += f_lp
            counts[st:en] += 1.0

        marg_lp /= np.maximum(counts[:, None], 1.0)
        fix_lp /= np.maximum(counts[:, None], 1.0)
        return marg_lp, fix_lp

    saprot_meta: Dict[str, dict] = {}
    sub = prots[prots["has_pdb"]]
    for uid, seq in tqdm(list(zip(sub["uniprot_id"], sub["sequence"])), desc="SaProt 650M"):
        out_p = PROT_SAPROT / f"{uid}.npz"
        meta_p = PROT_SAPROT / f"{uid}.json"
        if out_p.exists() and meta_p.exists():
            saprot_meta[uid] = json.loads(meta_p.read_text())
            continue
        p3d_path = PROT_3D / f"{uid}.npz"
        if uid not in uid_to_3di or not p3d_path.exists():
            continue
        try:
            d3d = np.load(p3d_path)
            resnums = d3d["resnums"]
            plddt = d3d["plddt"]
            fs_aa, fs_3di = uid_to_3di[uid]
            L = min(len(fs_aa), len(fs_3di), len(resnums))
            marg_lp, fix_lp = run_saprot_protein(fs_aa[:L], fs_3di[:L], plddt[:L])
            wt_i = np.clip([AA_TO_IDX.get(a, 0) for a in fs_aa[:L]], 0, 19)
            wt_m = marg_lp[np.arange(L), wt_i]
            p_m = np.exp(marg_lp)
            ent = -(p_m * marg_lp).sum(axis=1).astype(np.float32)
            site_mean = (((marg_lp.sum(axis=1) - wt_m) / 19.0) - wt_m).astype(np.float32)

            np.savez_compressed(
                out_p,
                resnums=resnums[:L],
                marg_lp=marg_lp.astype(np.float16),
                fix_lp=fix_lp.astype(np.float16),
                ent=ent,
                site_mean_llr=site_mean,
            )
            sm = {"prot_saprot_ent_mean": float(ent.mean()), "prot_saprot_llr_mean": float(site_mean.mean())}
            meta_p.write_text(json.dumps(sm))
            saprot_meta[uid] = sm
        except Exception:
            continue

    del model
    torch.cuda.empty_cache()
    print(f"  extracted SaProt 650M profiles for {len(saprot_meta):,} / {len(sub):,} proteins", flush=True)
    return saprot_meta


# =============================================================================
# 5. FULL-LENGTH ESM-2 650M WT PROFILES + PROTEIN MEAN/STD EMBEDDINGS (ALL GENES!)
# =============================================================================
@torch.inference_mode()
def step5_extract_esm2_full(prots: pd.DataFrame, device: torch.device) -> None:
    print("\n[MODALITY 5/6] running full-length tiled ESM-2 650M on ALL unique proteins (zero truncation)...", flush=True)
    emb_npz_p = FEAT / "protein_mean_std_esm2.npz"
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    esm_name = "facebook/esm2_t33_650M_UR50D"
    tok = AutoTokenizer.from_pretrained(esm_name)
    model = AutoModelForMaskedLM.from_pretrained(esm_name, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32).to(device).eval()
    aa_ids = torch.tensor([tok.convert_tokens_to_ids(a) for a in AA_LIST], device=device, dtype=torch.long)

    # load existing cache if partially run
    uids_list = prots["uniprot_id"].tolist()
    seqs_list = prots["sequence"].tolist()
    mean_embs = np.zeros((len(uids_list), 1280), dtype=np.float16)
    std_embs = np.zeros((len(uids_list), 1280), dtype=np.float16)
    prot_ent = np.zeros(len(uids_list), dtype=np.float32)
    prot_llr = np.zeros(len(uids_list), dtype=np.float32)

    existing_embs = {}
    if emb_npz_p.exists():
        z = np.load(emb_npz_p, allow_pickle=False)
        for i, u in enumerate(z["uids"]):
            existing_embs[str(u)] = (z["mean_emb"][i], z["std_emb"][i], float(z["prot_ent"][i]), float(z["prot_llr"][i]))

    for idx, (uid, seq) in enumerate(tqdm(list(zip(uids_list, seqs_list)), desc="ESM-2 650M WT")):
        out_p = PROT_ESM2 / f"{uid}.npz"
        if uid in existing_embs and out_p.exists():
            mean_embs[idx], std_embs[idx], prot_ent[idx], prot_llr[idx] = existing_embs[uid]
            continue

        L = len(seq)
        win, stride = 512, 384
        starts = [0] if L <= win else list(range(0, max(1, L - win + 1), stride))
        if L > win and starts[-1] + win < L:
            starts.append(L - win)

        lp_sum = np.zeros((L, 20), dtype=np.float32)
        h_sum = np.zeros((L, 1280), dtype=np.float32)
        cnt = np.zeros(L, dtype=np.float32)

        for st in starts:
            en = min(L, st + win)
            sub_s = seq[st:en]
            enc = tok([sub_s], return_tensors="pt", add_special_tokens=True)
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc, output_hidden_states=True)
            Lw = en - st
            h_w = out.hidden_states[-1][0, 1:1 + Lw].float().cpu().numpy()
            lp_w = F.log_softmax(out.logits[0, 1:1 + Lw].index_select(-1, aa_ids).float(), dim=-1).cpu().numpy()
            h_sum[st:en] += h_w
            lp_sum[st:en] += lp_w
            cnt[st:en] += 1.0

        h_full = h_sum / np.maximum(cnt[:, None], 1.0)
        lp_full = lp_sum / np.maximum(cnt[:, None], 1.0)

        mean_embs[idx] = h_full.mean(axis=0).astype(np.float16)
        std_embs[idx] = h_full.std(axis=0).astype(np.float16)

        wt_i = np.clip([AA_TO_IDX.get(a, 0) for a in seq], 0, 19)
        wt_lp = lp_full[np.arange(L), wt_i]
        p_wt = np.exp(lp_full)
        ent = -(p_wt * lp_full).sum(axis=1).astype(np.float32)
        site_mean = (((lp_full.sum(axis=1) - wt_lp) / 19.0) - wt_lp).astype(np.float32)
        prot_ent[idx] = float(ent.mean())
        prot_llr[idx] = float(site_mean.mean())

        np.savez_compressed(
            out_p,
            lp=lp_full.astype(np.float16),
            ent=ent,
            site_mean_llr=site_mean,
        )

    np.savez_compressed(
        emb_npz_p,
        uids=np.array(uids_list),
        mean_emb=mean_embs,
        std_emb=std_embs,
        prot_ent=prot_ent,
        prot_llr=prot_llr,
    )
    del model
    torch.cuda.empty_cache()
    print(f"  saved full-length ESM-2 WT profiles & embeddings for {len(uids_list):,} proteins", flush=True)


# =============================================================================
# 6. OFFICIAL PUBLISHED ACTUAL JENNIE (glof_clf.pkl) ON ALL EXTERNAL DATASETS
# =============================================================================
@torch.inference_mode()
def step6_score_actual_jennie_external(
    prots: pd.DataFrame,
    hgmd_dir: pd.DataFrame,
    hgmd_path: pd.DataFrame,
    premode: pd.DataFrame,
    dms: pd.DataFrame,
    device: torch.device,
) -> pd.DataFrame:
    """score every unique external validation variant with official victormaricato/glof-lof-gof-classifier."""
    cache_p = FEAT / "actual_jennie_external_scores.parquet"
    if cache_p.exists():
        print("\n[MODALITY 6/6] loaded cached official JENNIE external scores.", flush=True)
        return pd.read_parquet(cache_p)

    print("\n[MODALITY 6/6] scoring ALL external untouched variants with ACTUAL JENNIE (glof_clf.pkl)...", flush=True)
    seqs = dict(zip(prots["uniprot_id"], prots["sequence"]))

    parts = []
    for df in (hgmd_dir, hgmd_path, premode, dms):
        sub = df[df["has_pdb"] & (df["seq_match"] if "seq_match" in df.columns else True)].copy()
        parts.append(sub[["uniprot_id", "ref_aa", "pos", "alt_aa"]])
    uniq = pd.concat(parts, ignore_index=True).drop_duplicates().reset_index(drop=True)
    uniq = uniq[uniq["uniprot_id"].isin(seqs)].reset_index(drop=True)
    print(f"  unique external variants to score with JENNIE: {len(uniq):,}", flush=True)

    from transformers import AutoModel, AutoTokenizer
    esm_name = "facebook/esm2_t33_650M_UR50D"
    tok = AutoTokenizer.from_pretrained(esm_name)
    model = AutoModel.from_pretrained(esm_name, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32).to(device).eval()

    def embed_batch(seq_list: List[str]) -> np.ndarray:
        enc = tok(seq_list, return_tensors="pt", padding=True, truncation=True, max_length=1022)
        attn = enc["attention_mask"].to(device)
        enc = {k: v.to(device) for k, v in enc.items()}
        h = model(**enc).last_hidden_state.float()
        mask = attn.unsqueeze(-1).float()
        return ((h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)).cpu().numpy().astype(np.float32)

    u_uids = sorted(uniq["uniprot_id"].unique())
    wt_map: Dict[str, np.ndarray] = {}
    for s in tqdm(range(0, len(u_uids), 32), desc="JENNIE WT"):
        bu = u_uids[s:s + 32]
        em = embed_batch([seqs[u] for u in bu])
        for u, vec in zip(bu, em):
            wt_map[u] = vec

    keys = list(zip(uniq["uniprot_id"], uniq["pos"].astype(int), uniq["alt_aa"]))
    mut_map: Dict[Tuple[str, int, str], np.ndarray] = {}
    to_run = []
    for u, p, a in sorted(set(keys)):
        if p > 1020:
            mut_map[(u, p, a)] = wt_map[u]
        else:
            to_run.append((u, p, a))
    to_run.sort(key=lambda x: min(len(seqs[x[0]]), 1022))

    for s in tqdm(range(0, len(to_run), 32), desc="JENNIE MUT"):
        ch = to_run[s:s + 32]
        mseqs = [seqs[u][:p - 1] + a + seqs[u][p:] for u, p, a in ch]
        em = embed_batch(mseqs)
        for k, vec in zip(ch, em):
            mut_map[k] = vec

    X_2560 = np.empty((len(uniq), 2560), dtype=np.float32)
    for i, (u, p, a) in enumerate(keys):
        X_2560[i, :1280] = wt_map[u]
        X_2560[i, 1280:] = mut_map[(u, p, a)]

    del model
    torch.cuda.empty_cache()

    # run official victormaricato/glof-lof-gof-classifier/glof_clf.pkl
    import requests
    pkl_p = WORK / "glof_clf.pkl"
    if not pkl_p.exists():
        r = requests.get("https://huggingface.co/victormaricato/glof-lof-gof-classifier/resolve/main/glof_clf.pkl", timeout=180)
        r.raise_for_status()
        pkl_p.write_bytes(r.content)

    x_p = WORK / "jennie_X.npy"
    out_p = WORK / "jennie_probs.npy"
    np.save(x_p, X_2560)
    helper = WORK / "run_jennie.py"
    helper.write_text(f"""
import joblib, numpy as np
X = np.load("{x_p}")
clf = joblib.load("{pkl_p}")
np.save("{out_p}", clf.predict_proba(X).astype(np.float64))
""")
    res = subprocess.run([sys.executable, str(helper)], capture_output=True, text=True)
    if res.returncode != 0:
        venv_dir = WORK / "jennie_venv"
        if not (venv_dir / "bin" / "python").exists():
            subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)
            subprocess.run([str(venv_dir / "bin" / "pip"), "install", "-q", "numpy==1.26.4", "scikit-learn==1.6.1", "joblib"], check=True)
        res2 = subprocess.run([str(venv_dir / "bin" / "python"), str(helper)], capture_output=True, text=True)
        if res2.returncode != 0:
            raise RuntimeError(res2.stderr)

    probs = np.load(out_p)
    uniq["jennie_p_neu"] = probs[:, 0]
    uniq["jennie_p_lof"] = probs[:, 1]
    uniq["jennie_p_gof"] = probs[:, 2]
    uniq["jennie_path"] = 1.0 - probs[:, 0]
    uniq["jennie_dir"] = np.where((probs[:, 1] + probs[:, 2]) > 0, probs[:, 2] / np.maximum(probs[:, 1] + probs[:, 2], 1e-12), 0.5)
    uniq.to_parquet(cache_p, index=False)
    print(f"  saved official JENNIE scores for {len(uniq):,} external variants", flush=True)
    return uniq


# =============================================================================
# 7. ASSEMBLE CLEAN MASTER FEATURE TABLES (SITE + GENE + GNOMAD)
# =============================================================================
def build_variant_feature_table(
    df: pd.DataFrame,
    ref_col: str,
    pos_col: str,
    alt_col: str,
    gene_col: str,
    gnomad_map: Dict[str, dict],
    prot_meta_map: Dict[str, dict],
    name: str,
) -> pd.DataFrame:
    """join all 6 cached per-protein biophysical arrays into one clean variant feature table."""
    print(f"  building v3 master feature table for {name} ({len(df):,} rows)...", flush=True)
    if "/content/ThermoMPNN" not in sys.path:
        sys.path.insert(0, "/content/ThermoMPNN")
    from transfer_model import ALPHABET
    mpnn_map = {a: i for i, a in enumerate(ALPHABET[:20])}

    # group by uniprot_id so each compressed npz is loaded ONCE
    rows_out: List[dict] = []
    keep_indices: List[int] = []

    for uid, grp in tqdm(df.groupby("uniprot_id", sort=False), desc=f"join {name}"):
        p3d_p = PROT_3D / f"{uid}.npz"
        pst_p = PROT_STAB / f"{uid}.npz"
        pes_p = PROT_ESM2 / f"{uid}.npz"
        if not (p3d_p.exists() and pst_p.exists() and pes_p.exists()):
            continue
        d3 = np.load(p3d_p)
        ds = np.load(pst_p)
        de = np.load(pes_p)
        dp = np.load(PROT_PESTO / f"{uid}.npz") if (PROT_PESTO / f"{uid}.npz").exists() else None
        dsa = np.load(PROT_SAPROT / f"{uid}.npz") if (PROT_SAPROT / f"{uid}.npz").exists() else None

        r3_map = {int(r): i for i, r in enumerate(d3["resnums"])}
        rs_map = {int(r): i for i, r in enumerate(ds["resnums"])}
        rp_map = {int(r): i for i, r in enumerate(dp["resnums"])} if dp is not None else {}
        rsa_map = {int(r): i for i, r in enumerate(dsa["resnums"])} if dsa is not None else {}

        # protein-level normalization scales for ddg, mpnn_ctx, esm2, saprot
        ddg_mat = ds["ddg_mat"].astype(np.float32)
        lp_bb = ds["logp_bb"].astype(np.float32)
        lp_ctx = ds["logp_ctx"].astype(np.float32)
        ctx_wt_lp = ds["ctx_wt_lp"].astype(np.float32)
        all_ddg = ddg_mat.ravel()
        ddg_med = float(np.median(all_ddg))
        q75, q25 = np.percentile(all_ddg, [75, 25])
        ddg_sc = max((q75 - q25) / 1.349, float(np.std(all_ddg)), 0.1)
        ctx_all = (lp_ctx - ctx_wt_lp[:, None]).ravel()
        ctx_med, ctx_std = float(np.median(ctx_all)), max(float(np.std(ctx_all)), 0.1)

        dsm_z, dsm_pct = within_protein_normalize(ds["ddg_site_mean"])
        ds8_z, _ = within_protein_normalize(ds["ddg_shell8"])
        bbe_z, _ = within_protein_normalize(ds["bb_ent"])
        ctxe_z, _ = within_protein_normalize(ds["ctx_ent"])

        esm_lp = de["lp"].astype(np.float32)
        esm_ent = de["ent"].astype(np.float32)
        esm_sm = de["site_mean_llr"].astype(np.float32)
        esm_ent_z, _ = within_protein_normalize(esm_ent)
        esm_sm_z, _ = within_protein_normalize(esm_sm)
        esm_all_med = float(np.median(esm_sm))
        esm_all_std = max(float(np.std(esm_sm)), 0.2)

        # 8A 3D evolutionary shell mean from esm_sm
        ca3 = d3["CA"]
        L3 = len(d3["resnums"])
        esm_on_3d = np.array([esm_sm[int(r) - 1] if 1 <= int(r) <= len(esm_sm) else esm_all_med for r in d3["resnums"]], dtype=np.float32)
        tree_ca = cKDTree(ca3)
        esm_sh8 = esm_on_3d.copy()
        for i, js in enumerate(tree_ca.query_ball_tree(tree_ca, r=8.0)):
            oth = [j for j in js if j != i]
            if oth:
                esm_sh8[i] = float(esm_on_3d[oth].mean())
        esm_sh8_z, _ = within_protein_normalize(esm_sh8)

        if dsa is not None:
            sa_mlp = dsa["marg_lp"].astype(np.float32)
            sa_flp = dsa["fix_lp"].astype(np.float32)
            sa_ent = dsa["ent"].astype(np.float32)
            sa_sm = dsa["site_mean_llr"].astype(np.float32)
            sa_ent_z, _ = within_protein_normalize(sa_ent)
            sa_sm_z, _ = within_protein_normalize(sa_sm)
            sa_med = float(np.median(sa_sm))
            sa_std = max(float(np.std(sa_sm)), 0.2)
            # 8A 3D structural conservation shell from SaProt site-mean LLR
            sa_on_3d = np.array([sa_sm[rsa_map[int(r)]] if int(r) in rsa_map else sa_med for r in d3["resnums"]], dtype=np.float32)
            sa_sh8 = sa_on_3d.copy()
            for i, js in enumerate(tree_ca.query_ball_tree(tree_ca, r=8.0)):
                oth = [j for j in js if j != i]
                if oth:
                    sa_sh8[i] = float(sa_on_3d[oth].mean())
            sa_sh8_z, _ = within_protein_normalize(sa_sh8)
        else:
            sa_mlp = sa_flp = sa_ent = sa_sm = sa_ent_z = sa_sm_z = sa_sh8 = sa_sh8_z = None
            sa_med, sa_std = 0.0, 1.0

        pmeta = prot_meta_map.get(uid, {})

        for row_idx in grp.index:
            pos = int(df.at[row_idx, pos_col])
            ref_aa = str(df.at[row_idx, ref_col])
            alt_aa = str(df.at[row_idx, alt_col])
            if pos not in r3_map or pos not in rs_map or pos < 1 or pos > len(esm_lp):
                continue
            if ref_aa not in AA_TO_IDX or alt_aa not in AA_TO_IDX or ref_aa == alt_aa:
                continue

            i3 = r3_map[pos]
            is_ = rs_map[pos]
            ie = pos - 1
            ri_e, ai_e = AA_TO_IDX[ref_aa], AA_TO_IDX[alt_aa]
            ri_m, ai_m = mpnn_map[ref_aa], mpnn_map[alt_aa]

            rec: Dict[str, float] = {}
            # 1. 3D geometry + GNM + contact graph + UniProt 3D functional distances
            for k in (
                "plddt", "plddt_z", "plddt_pct", "plddt_grad_z", "plddt_shell8_mean",
                "rsa", "rsa_z", "rsa_pct", "rsa_shell8_mean", "rsa_shell8_mean_z",
                "cn8", "cn8_z", "cn12_z", "cn8_long_z", "hse_ratio_z", "dir_occlusion_z",
                "depth_to_surface_z", "dist_centroid_norm_z", "pocket_concavity_z", "pocket_concavity_pct",
                "is_helix", "is_sheet", "is_coil",
                "gnm_msf_slow_z", "gnm_hinge_strain_z", "gnm_hinge_strain_pct",
                "gnm_prs_eff_z", "gnm_prs_eff_pct", "gnm_prs_sens_z",
                "graph_clustering_z", "graph_closeness_z", "graph_betweenness_z", "graph_betweenness_pct",
                "graph_pagerank_z", "graph_long_range_ratio_z",
                "up_is_act", "up_dist3d_act", "up_near8_act",
                "up_is_bind", "up_dist3d_bind", "up_near8_bind",
                "up_is_disulf", "up_dist3d_disulf", "up_near8_disulf",
                "up_is_ptm", "up_dist3d_ptm", "up_near8_ptm",
                "up_is_tm", "up_dist3d_tm", "up_is_dna_znf", "up_dist3d_dna_znf",
                "up_is_extracell", "up_is_cytoplasm", "up_is_coiled", "up_is_domain",
                "up_is_sig_propep", "up_is_motif_reg", "up_dist3d_any_func", "up_near8_any_func",
                "up_dist1d_dom_bound",
            ):
                if k in d3:
                    rec[k] = float(d3[k][i3])

            rec["contrast_plddt_minus_shell8"] = rec["plddt"] - rec.get("plddt_shell8_mean", rec["plddt"])
            rec["contrast_rsa_minus_shell8"] = rec["rsa"] - rec.get("rsa_shell8_mean", rec["rsa"])

            # 2. PeSTo 5-channel 3D interfaces
            if dp is not None and pos in rp_map:
                ip = rp_map[pos]
                for k in (
                    "pesto_prot", "pesto_prot_z", "pesto_prot_pct", "pesto_prot_shell8",
                    "pesto_dna", "pesto_dna_z", "pesto_dna_shell8",
                    "pesto_ion", "pesto_ion_z", "pesto_ion_shell8",
                    "pesto_lig", "pesto_lig_z", "pesto_lig_shell8",
                    "pesto_lip", "pesto_lip_z", "pesto_lip_shell8",
                    "pesto_any_max", "pesto_any_z", "pesto_any_pct", "pesto_any_shell8",
                    "pesto_nonprot_max", "pesto_nonprot_z",
                ):
                    rec[k] = float(dp[k][ip])
            else:
                for k in (
                    "pesto_prot", "pesto_prot_z", "pesto_prot_pct", "pesto_prot_shell8",
                    "pesto_dna", "pesto_dna_z", "pesto_dna_shell8",
                    "pesto_ion", "pesto_ion_z", "pesto_ion_shell8",
                    "pesto_lig", "pesto_lig_z", "pesto_lig_shell8",
                    "pesto_lip", "pesto_lip_z", "pesto_lip_shell8",
                    "pesto_any_max", "pesto_any_z", "pesto_any_pct", "pesto_any_shell8",
                    "pesto_nonprot_max", "pesto_nonprot_z",
                ):
                    rec[k] = 0.0

            # 3. ThermoMPNN ddG & ProteinMPNN masked-self inverse folding
            ddg_v = float(ddg_mat[is_, ai_m])
            ddg_z = float(np.clip((ddg_v - ddg_med) / ddg_sc, -6.0, 6.0))
            bb_llr = float(lp_bb[is_, ai_m] - lp_bb[is_, ri_m])
            ctx_llr = float(lp_ctx[is_, ai_m] - lp_ctx[is_, ri_m])
            ctx_z = float(np.clip((ctx_llr - ctx_med) / ctx_std, -6.0, 6.0))
            rec.update({
                "ddg_pred": ddg_v,
                "ddg_abs": abs(ddg_v),
                "ddg_z_prot": ddg_z,
                "ddg_rel_site": ddg_v - float(ds["ddg_site_mean"][is_]),
                "ddg_site_mean": float(ds["ddg_site_mean"][is_]),
                "ddg_site_mean_z": float(dsm_z[is_]),
                "ddg_site_mean_pct": float(dsm_pct[is_]),
                "ddg_site_fd": float(ds["ddg_site_fd"][is_]),
                "ddg_shell8_z": float(ds8_z[is_]),
                "contrast_ddg_minus_shell8": float(ds["ddg_site_mean"][is_] - ds["ddg_shell8"][is_]),
                "mpnn_bb_llr": bb_llr,
                "mpnn_ctx_llr": ctx_llr,
                "mpnn_ctx_llr_z_prot": ctx_z,
                "mpnn_ctx_minus_bb": ctx_llr - bb_llr,
                "bb_ent_z": float(bbe_z[is_]),
                "ctx_ent_z": float(ctxe_z[is_]),
            })

            # 4. Full-length ESM-2 650M WT
            esm_llr = float(esm_lp[ie, ai_e] - esm_lp[ie, ri_e])
            esm_z = float(np.clip((esm_llr - esm_all_med) / esm_all_std, -6.0, 6.0))
            rec.update({
                "esm2_wt_llr": esm_llr,
                "esm2_llr_z_prot": esm_z,
                "esm2_site_mean_llr": float(esm_sm[ie]),
                "esm2_site_mean_z": float(esm_sm_z[ie]),
                "esm2_llr_rel_site": esm_llr - float(esm_sm[ie]),
                "esm2_ent": float(esm_ent[ie]),
                "esm2_ent_z": float(esm_ent_z[ie]),
                "esm2_shell8_z": float(esm_sh8_z[i3]),
                "esm2_site_minus_shell8": float(esm_sm[ie] - esm_sh8[i3]),
            })

            # 5. SaProt 650M AF2 structure-aware PLM
            if sa_mlp is not None and pos in rsa_map:
                isa = rsa_map[pos]
                sa_llr = float(sa_mlp[isa, ai_e] - sa_mlp[isa, ri_e])
                sa_fllr = float(sa_flp[isa, ai_e] - sa_flp[isa, ri_e])
                sa_z = float(np.clip((sa_llr - sa_med) / sa_std, -6.0, 6.0))
                rec.update({
                    "saprot_llr": sa_llr,
                    "saprot_fixed3di_llr": sa_fllr,
                    "saprot_llr_z_prot": sa_z,
                    "saprot_site_mean_z": float(sa_sm_z[isa]),
                    "saprot_llr_rel_site": sa_llr - float(sa_sm[isa]),
                    "saprot_ent_z": float(sa_ent_z[isa]),
                    "saprot_3di_shift": sa_llr - sa_fllr,
                    "saprot_shell8_z": float(sa_sh8_z[i3]),
                    "saprot_site_minus_shell8": float(sa_sm[isa] - sa_sh8[i3]),
                })
            else:
                rec.update({
                    "saprot_llr": esm_llr, "saprot_fixed3di_llr": esm_llr, "saprot_llr_z_prot": esm_z,
                    "saprot_site_mean_z": float(esm_sm_z[ie]), "saprot_llr_rel_site": 0.0,
                    "saprot_ent_z": float(esm_ent_z[ie]), "saprot_3di_shift": 0.0,
                    "saprot_shell8_z": float(esm_sh8_z[i3]), "saprot_site_minus_shell8": float(esm_sm[ie] - esm_sh8[i3]),
                })

            # 6. AA chemistry & physics-grounded 4-way fold-vs-function + interface interactions
            aa_f = compute_aa_substitution_features(ref_aa, alt_aa)
            rec.update(aa_f)
            mild = float(np.exp(-0.5 * (max(ddg_v, 0.0) / 1.2) ** 2))
            ev_neg = max(0.0, -esm_llr)
            sa_neg = max(0.0, -rec["saprot_llr"])
            rec.update({
                "inter_steric_clash": aa_f["aa_vol_delta"] * rec["cn8"],
                "inter_pro_in_helix": aa_f["aa_to_pro"] * rec["is_helix"],
                "inter_surf_cys_change": float(rec["rsa"] > 0.20) * (aa_f["aa_to_cys"] + aa_f["aa_from_cys"]),
                "inter_charge_rev_mild": aa_f["aa_charge_reversal"] * mild,
                # 4-foundation-model orthogonal fold-vs-function contrasts
                "contrast_esm_minus_mpnn_z": esm_z - ctx_z,
                "contrast_saprot_minus_mpnn_z": rec["saprot_llr_z_prot"] - ctx_z,
                "contrast_esm_minus_saprot_z": esm_z - rec["saprot_llr_z_prot"],
                "contrast_ev_minus_ddg_z": (-esm_z) - ddg_z,
                "contrast_saprot_ev_minus_ddg_z": (-rec["saprot_llr_z_prot"]) - ddg_z,
                # PeSTo 3D interface x mild-fold-intact x evolutionary constraint (GOF switch signature!)
                "inter_pesto_prot_x_mild": rec["pesto_prot"] * mild,
                "inter_pesto_ion_x_mild": rec["pesto_ion"] * mild,
                "inter_pesto_lig_x_mild": rec["pesto_lig"] * mild,
                "inter_pesto_dna_x_mild": rec["pesto_dna"] * mild,
                "inter_pesto_lip_x_mild": rec["pesto_lip"] * mild,
                "inter_pesto_any_x_mild_x_ev": rec["pesto_any_max"] * mild * ev_neg,
                "inter_pesto_any_x_mild_x_sa": rec["pesto_any_max"] * mild * sa_neg,
                # UniProt 3D functional-site proximity x mild-fold-intact
                "inter_func_prox_x_mild": float(np.exp(-rec["up_dist3d_any_func"] / 8.0)) * mild,
                "inter_bind_prox_x_mild": float(np.exp(-rec["up_dist3d_bind"] / 8.0)) * mild,
                "inter_disulf_prox_x_mild": float(np.exp(-rec["up_dist3d_disulf"] / 6.0)) * mild,
                "inter_tm_x_mild": rec["up_is_tm"] * mild,
                "inter_hinge_x_mild": rec["gnm_hinge_strain_pct"] * mild,
                # zero-shot 3d-struct index (kept for ablation reference)
                "zs_3d_struct_index": (
                    0.30 * ctx_z - 0.25 * ddg_z - 0.25 * rec["plddt_z"]
                    + 0.10 * rec["rsa_z"] - 0.10 * rec["cn8_z"] + 0.10 * rec["bb_ent_z"]
                ),
            })

            # 7. protein-level summaries + gnomAD v4.1 unsupervised constraint
            rec.update(pmeta)
            g_sym = str(df.at[row_idx, gene_col])
            gn = gnomad_map.get(g_sym, {})
            for gk in (
                "gnomad_lof_oe", "gnomad_lof_oe_ci_upper", "gnomad_lof_pLI", "gnomad_lof_pNull",
                "gnomad_lof_pRec", "gnomad_lof_z_score", "gnomad_mis_oe", "gnomad_mis_oe_ci_upper",
                "gnomad_mis_z_score", "gnomad_syn_z_score", "gnomad_mis_minus_lof_z",
                "gnomad_log_oe_lof_over_mis", "gnomad_lof_tolerant_mis_constrained",
            ):
                rec[gk] = float(gn.get(gk, np.nan))

            rows_out.append(rec)
            keep_indices.append(row_idx)

    feat_df = pd.DataFrame(rows_out)
    base_df = df.loc[keep_indices].reset_index(drop=True)
    # drop duplicate columns if any
    dup_cols = [c for c in feat_df.columns if c in base_df.columns]
    if dup_cols:
        feat_df = feat_df.drop(columns=dup_cols)
    out = pd.concat([base_df, feat_df], axis=1)
    print(f"  built {name}: {len(out):,} aligned variants, {out.shape[1]} columns", flush=True)
    return out


def _load_cached_meta(folder: Path) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for p in folder.glob("*.json"):
        out[p.stem] = json.loads(p.read_text())
    return out


def main() -> None:
    join_only = "--join-only" in sys.argv
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[signfold v3 extraction] running on {device} (join_only={join_only})", flush=True)

    prots = pd.read_parquet(DATA / "proteins.parquet")
    glof = pd.read_parquet(DATA / "glof_all.parquet")
    hgmd_dir = pd.read_parquet(DATA / "hgmd_dir.parquet")
    hgmd_path = pd.read_parquet(DATA / "hgmd_path.parquet")
    premode = pd.read_parquet(DATA / "premode_all.parquet")
    dms = pd.read_parquet(DATA / "dms_all.parquet")
    gnomad = pd.read_parquet(DATA / "gnomad_v4_constraint.parquet")

    if join_only:
        m_3d = _load_cached_meta(PROT_3D)
        m_pesto = _load_cached_meta(PROT_PESTO)
        m_stab = _load_cached_meta(PROT_STAB)
        m_sa = _load_cached_meta(PROT_SAPROT)
        jennie_ext = pd.read_parquet(FEAT / "actual_jennie_external_scores.parquet")
        print(
            f"  loaded cached metadata: 3D={len(m_3d)}, PeSTo={len(m_pesto)}, Stab={len(m_stab)}, SaProt={len(m_sa)}, JENNIE={len(jennie_ext)}",
            flush=True,
        )
        assert len(m_pesto) > 2500, f"expected >2500 PeSTo caches, found {len(m_pesto)}"
    else:
        m_3d = step1_extract_3d_and_uniprot(prots)
        m_pesto = step2_extract_pesto(prots, device)
        m_stab = step3_extract_thermompnn(prots, device)
        m_sa = step4_extract_saprot(prots, device)
        step5_extract_esm2_full(prots, device)
        jennie_ext = step6_score_actual_jennie_external(prots, hgmd_dir, hgmd_path, premode, dms, device)

    # merge protein-level metadata across all modalities for ALL proteins (even those without PDB!)
    ez = np.load(FEAT / "protein_mean_std_esm2.npz", allow_pickle=False)
    e_map = {str(u): (float(pe), float(pl)) for u, pe, pl in zip(ez["uids"], ez["prot_ent"], ez["prot_llr"])}
    prot_meta_map: Dict[str, dict] = {}
    for _, row in prots.iterrows():
        u = str(row["uniprot_id"])
        d: Dict[str, float] = {"prot_len": float(row["seq_len"])}
        if u in e_map:
            d["prot_esm2_ent_mean"], d["prot_esm2_llr_mean"] = e_map[u]
        d.update(m_3d.get(u, {}))
        d.update(m_pesto.get(u, {}))
        d.update(m_stab.get(u, {}))
        d.update(m_sa.get(u, {}))
        prot_meta_map[u] = d

    gnomad_map = gnomad.set_index("gene").to_dict("index")

    # save unified gene-level table for ALL 2,809 GLOF genes + external genes (enables full 2,809-gene prior!)
    gene_rows = []
    for _, row in prots.iterrows():
        u = str(row["uniprot_id"])
        g = str(row["gene_symbol"])
        rec = {"uniprot_id": u, "gene_symbol": g, "family_cluster": str(row["family_cluster"]), "has_pdb": bool(row["has_pdb"])}
        rec.update(prot_meta_map.get(u, {}))
        gn = gnomad_map.get(g, {})
        for gk, gv in gn.items():
            rec[gk] = float(gv) if pd.notna(gv) else np.nan
        gene_rows.append(rec)
    pd.DataFrame(gene_rows).to_parquet(FEAT / "v3_protein_gene_features.parquet", index=False)

    # build variant master tables
    glof_aligned = glof[glof["seq_match"] & glof["has_pdb"]].reset_index(drop=True)
    v3_glof = build_variant_feature_table(glof_aligned, "PROTEIN_REF", "AA_POSITION", "PROTEIN_ALT", "GENE_SYMBOL", gnomad_map, prot_meta_map, "glof")
    v3_glof.to_parquet(FEAT / "v3_master_glof.parquet", index=False)

    j_cols = ["uniprot_id", "ref_aa", "pos", "alt_aa", "jennie_path", "jennie_dir", "jennie_p_neu", "jennie_p_lof", "jennie_p_gof"]
    for tname, tdf in [("hgmd_dir", hgmd_dir), ("hgmd_path", hgmd_path), ("premode", premode), ("dms", dms)]:
        sub = tdf[tdf["has_pdb"] & (tdf["seq_match"] if "seq_match" in tdf.columns else True)].reset_index(drop=True)
        built = build_variant_feature_table(sub, "ref_aa", "pos", "alt_aa", "gene", gnomad_map, prot_meta_map, tname)
        built = built.merge(jennie_ext[j_cols], on=["uniprot_id", "ref_aa", "pos", "alt_aa"], how="left")
        built.to_parquet(FEAT / f"v3_master_{tname}.parquet", index=False)

    print("\nALL 6 V3 MODALITIES EXTRACTED AND MERGED CLEANLY!", flush=True)


if __name__ == "__main__":
    main()
