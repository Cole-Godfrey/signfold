"""signfold v4.0 step 2: validate the exact final shipped production model on a
100% fresh, never-before-touched 3-domain independent validation suite with zero
refitting and zero tuning:
  1. uniprotkb human reviewed experimental site-directed mutagenesis (ft_mutagen)
     strictly restricted to genes absent from all 2,923 previously seen genes in
     glof, hgmd, and premode (plus non-alanine / non-phosphomimetic controlled
     subset and brand-new unseen bidirectional genes). zero feature leakage since
     signfold never queries ft_mutagen or any variant/disease fields.
  2. civic live nightly clinical oncology functional evidence (gain vs loss of
     function), strictly deduplicated against glof, hgmd, and premode.
  3. 14 untouched proteingym v1.3 human functional dms assays across 13 new
     proteins (6 completely unseen genes plus explicit paired wet-lab gof and lof
     deep mutational scans in CARD11).

compares the exact shipped SignFoldPredictor against official actual jennie
(glof_clf.pkl), proteinmpnn, thermompnn, saprot 650m, esm-2 650m, and af2 -plddt
using whole-gene cluster bootstraps, equal-gene weighting, paired per-gene
wilcoxon tests, calibration metrics, and selective precision verification.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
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
from signfold.metrics import (
    evaluate_within_gene_bidirectional,
    expected_calibration_error,
    paired_gene_cluster_bootstrap_auc_diff,
    paired_gene_cluster_bootstrap_metric_diff,
    paired_within_gene_comparison,
    safe_auc,
    safe_auprc,
)
from signfold.predictor import (
    SignFoldPredictor,
    _compute_uniprot_3d_site_features,
    fetch_alphafold_pdb,
    fetch_uniprot_physical_sites,
)

WORK = Path("/content/work_v4")
INP = WORK / "inputs"
FRESH = WORK / "fresh"
PDB_DIR = FRESH / "pdb"
DMS_DIR = FRESH / "dms"
FEAT = FRESH / "features"
PROT_3D = FEAT / "prot_3d"
PROT_PESTO = FEAT / "prot_pesto"
PROT_STAB = FEAT / "prot_stab"
PROT_SAPROT = FEAT / "prot_saprot"
PROT_ESM2 = FEAT / "prot_esm2"
OUT = WORK / "results"
ARTIFACT_DIR = Path("/content/project/artifacts/models")

for d in (WORK, INP, FRESH, PDB_DIR, DMS_DIR, FEAT, PROT_3D, PROT_PESTO, PROT_STAB, PROT_SAPROT, PROT_ESM2, OUT):
    d.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 1. ASSEMBLE FRESH 3-DOMAIN BENCHMARK TABLES & DOWNLOAD AF2 PDBS + SEQUENCES
# =============================================================================
def fetch_sequences_and_uniprot_ids(genes_or_uids: List[Tuple[str, str]], cache_p: Path) -> Tuple[Dict[str, str], Dict[str, str]]:
    """resolve missing uniprot accessions for civic genes and fetch canonical sequences."""
    cache = json.loads(cache_p.read_text()) if cache_p.exists() else {"g2u": {}, "u2seq": {}}
    g2u: Dict[str, str] = cache["g2u"]
    u2seq: Dict[str, str] = cache["u2seq"]

    need_genes = sorted({g for g, u in genes_or_uids if not u and g and g not in g2u})
    for g in need_genes:
        try:
            r = requests.get(
                "https://rest.uniprot.org/uniprotkb/search",
                params={"query": f"gene_exact:{g} AND organism_id:9606 AND reviewed:true", "format": "tsv", "fields": "accession,sequence", "size": 3},
                timeout=20,
            )
            lines = r.text.strip().splitlines()
            if len(lines) >= 2:
                parts = lines[1].split("\t")
                g2u[g] = parts[0].strip()
                if len(parts) >= 2 and parts[1].strip():
                    u2seq[parts[0].strip()] = parts[1].strip()
        except Exception:
            pass

    all_uids = sorted({u for _, u in genes_or_uids if u} | set(g2u.values()))
    need_seqs = [u for u in all_uids if u not in u2seq]
    if need_seqs:
        print(f"  fetching {len(need_seqs)} canonical sequences from uniprot...", flush=True)

        def _fetch_b(batch: List[str]) -> Dict[str, str]:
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
                        p0 = line.split("\t")
                        if len(p0) >= 2 and p0[1].strip():
                            out[p0[0].strip()] = p0[1].strip()
            except Exception:
                pass
            for u in batch:
                if u not in out:
                    try:
                        r2 = requests.get(f"https://rest.uniprot.org/uniprotkb/{u}.fasta", timeout=20)
                        if r2.status_code == 200 and r2.text.startswith(">"):
                            s = "".join(l.strip() for l in r2.text.splitlines()[1:])
                            if s:
                                out[u] = s
                    except Exception:
                        pass
            return out

        batches = [need_seqs[i:i + 40] for i in range(0, len(need_seqs), 40)]
        with ThreadPoolExecutor(max_workers=8) as ex:
            for f in as_completed([ex.submit(_fetch_b, b) for b in batches]):
                u2seq.update(f.result())

    cache_p.write_text(json.dumps({"g2u": g2u, "u2seq": u2seq}))
    return g2u, u2seq


def download_fresh_proteingym_assays(pg_manifest: pd.DataFrame, u2seq: Dict[str, str]) -> pd.DataFrame:
    """download the 14 untouched proteingym v1.3 human functional dms assays."""
    cache_p = FRESH / "fresh_dms_parsed.parquet"
    if cache_p.exists():
        return pd.read_parquet(cache_p)

    want_files = {f"{d}.csv": (g, u, bool(ig), bool(ia)) for d, g, u, ig, ia in zip(
        pg_manifest["DMS_id"], pg_manifest["gene"], pg_manifest["uniprot_acc"],
        pg_manifest["in_glof"], pg_manifest["in_any_prev"],
    )}

    if any(not (DMS_DIR / fn).exists() for fn in want_files):
        zip_p = FRESH / "DMS_ProteinGym_substitutions.zip"
        if not zip_p.exists():
            print("  downloading proteingym v1.3 substitutions zip...", flush=True)
            with requests.get("https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_ProteinGym_substitutions.zip", stream=True, timeout=300) as r:
                r.raise_for_status()
                with open(zip_p, "wb") as fh:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        fh.write(chunk)
        with zipfile.ZipFile(zip_p, "r") as zf:
            for member in zf.namelist():
                bn = os.path.basename(member)
                if bn in want_files:
                    with zf.open(member) as src, open(DMS_DIR / bn, "wb") as dst:
                        dst.write(src.read())
        zip_p.unlink(missing_ok=True)

    parts = []
    for fn, (gene, uid, in_glof, in_prev) in sorted(want_files.items()):
        fp = DMS_DIR / fn
        if not fp.exists() or uid not in u2seq:
            continue
        seq = u2seq[uid]
        df = pd.read_csv(fp)
        rows = []
        for mut, sc, sb in zip(df["mutant"], df["DMS_score"], df["DMS_score_bin"]):
            ms = str(mut).strip()
            if ":" in ms:
                continue  # single missense only
            m = re.match(r"^([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])$", ms)
            if not m:
                continue
            r_aa, pos, a_aa = m.group(1), int(m.group(2)), m.group(3)
            if r_aa == a_aa or pos < 1 or pos > len(seq) or seq[pos - 1] != r_aa:
                continue
            rows.append((r_aa, pos, a_aa, float(sc), int(sb)))
        if not rows:
            continue
        adf = pd.DataFrame(rows, columns=["ref_aa", "pos", "alt_aa", "dms_score", "dms_bin"])
        adf["assay"] = fn[:-4]
        adf["gene"] = gene
        adf["uniprot_id"] = uid
        adf["in_glof_gene"] = in_glof
        adf["in_any_prev_gene"] = in_prev
        parts.append(adf)
        print(f"    dms {fn[:-4]:36s} ({gene:8s}, unseen={not in_prev}): n={len(adf):5d}", flush=True)

    dms_all = pd.concat(parts, ignore_index=True)
    dms_all.to_parquet(cache_p, index=False)
    return dms_all


def download_pdbs_and_uniprot_phys(uids: List[str]) -> Tuple[Dict[str, Path], Dict[str, dict]]:
    """download alphafold2 v6/v4 pdbs (fast proteome tar + polite backoff fallback) and wild-type uniprot sites."""
    pdb_map: Dict[str, Path] = {}
    uid_set = set(uids)
    phys_cache = FRESH / "uniprot_phys_cache"
    phys_cache.mkdir(parents=True, exist_ok=True)

    # check already cached pdbs first
    for u in uids:
        for ver in ("v6", "v4"):
            p = PDB_DIR / f"AF-{u}-F1-model_{ver}.pdb"
            if p.exists() and p.stat().st_size > 500:
                pdb_map[u] = p
                break

    # fast bulk fetch from official ebi human alphafold proteome archive (zero 429 rate limits!)
    missing_uids = uid_set - set(pdb_map.keys())
    if len(missing_uids) > 100:
        for ver in ("v6", "v4"):
            tar_url = f"https://ftp.ebi.ac.uk/pub/databases/alphafold/latest/UP000005640_9606_HUMAN_{ver}.tar"
            print(f"  checking official ebi human proteome archive ({ver}) for {len(missing_uids)} fresh pdbs...", flush=True)
            try:
                head_r = requests.head(tar_url, timeout=20)
                if head_r.status_code != 200:
                    continue
                tar_p = FRESH / f"human_af2_{ver}.tar"
                subprocess.run(["curl", "-sSL", "-o", str(tar_p), tar_url], check=True)
                n_ext = 0
                with tarfile.open(tar_p, "r") as tf:
                    for m in tf:
                        bn = os.path.basename(m.name)
                        if not bn.endswith(".pdb.gz") or "-F1-model_" not in bn:
                            continue
                        parts = bn.split("-")
                        if len(parts) < 3:
                            continue
                        u = parts[1]
                        if u in missing_uids:
                            fobj = tf.extractfile(m)
                            if fobj is not None:
                                raw_pdb = gzip.decompress(fobj.read())
                                out_p = PDB_DIR / bn[:-3]
                                out_p.write_bytes(raw_pdb)
                                pdb_map[u] = out_p
                                n_ext += 1
                tar_p.unlink(missing_ok=True)
                print(f"  extracted {n_ext} fresh human af2 {ver} pdbs directly from proteome archive!", flush=True)
                break
            except Exception as exc:
                print(f"  proteome archive {ver} skipped ({exc}); using polite rest fallback", flush=True)

    # polite pooled rest fallback with persistent session + exponential backoff on 429/5xx
    still_missing = sorted(uid_set - set(pdb_map.keys()))
    if still_missing:
        print(f"  fetching {len(still_missing)} remaining alphafold2 pdbs with polite backoff...", flush=True)
        tls = threading.local()

        def _get_sess() -> requests.Session:
            if not hasattr(tls, "s"):
                s = requests.Session()
                s.headers.update({"User-Agent": "SignFoldV4/0.4 (academic-research)"})
                tls.s = s
            return tls.s

        def _one_pdb(u: str) -> Tuple[str, Optional[Path]]:
            sess = _get_sess()
            for ver in ("v6", "v4"):
                url = f"https://alphafold.ebi.ac.uk/files/AF-{u}-F1-model_{ver}.pdb"
                for attempt in range(6):
                    try:
                        r = sess.get(url, timeout=45)
                        if r.status_code == 200 and len(r.text) > 500 and "\nATOM " in r.text:
                            out = PDB_DIR / f"AF-{u}-F1-model_{ver}.pdb"
                            out.write_text(r.text)
                            return u, out
                        if r.status_code == 404:
                            break
                        if r.status_code == 429 or r.status_code >= 500:
                            time.sleep(min(20.0, 1.2 * (2 ** attempt)))
                            continue
                        break
                    except Exception:
                        time.sleep(min(10.0, 1.2 * (attempt + 1)))
            return u, None

        with ThreadPoolExecutor(max_workers=6) as ex:
            for u, p in tqdm(ex.map(_one_pdb, still_missing), total=len(still_missing), desc="AF2 PDBs fallback"):
                if p is not None:
                    pdb_map[u] = p

    print(f"  resolved alphafold2 pdbs for {len(pdb_map)}/{len(uids)} fresh proteins", flush=True)

    # fetch strictly wild-type physical uniprot sites in fast batches of 40 accessions (zero ft_mutagen/disease!)
    print("  fetching strictly wild-type physical uniprot sites in batches (zero ft_mutagen/disease)...", flush=True)
    phys_map: Dict[str, dict] = {}
    need_up = []
    for u in sorted(pdb_map.keys()):
        cf = phys_cache / f"uniprot_phys_{u}.json"
        if cf.exists():
            phys_map[u] = json.loads(cf.read_text())
        else:
            need_up.append(u)

    if need_up:
        fields = (
            "accession,ft_act_site,ft_binding,ft_disulfid,ft_transmem,ft_intramem,ft_topo_dom,"
            "ft_mod_res,ft_domain,ft_region,ft_coiled,ft_dna_bind,ft_zn_fing,"
            "ft_signal,ft_propep,ft_lipid,ft_carbohyd,ft_motif"
        )

        def _fetch_phys_batch(batch: List[str]) -> Dict[str, dict]:
            out_b: Dict[str, dict] = {}
            q = " OR ".join(f"accession:{u}" for u in batch)
            try:
                r = requests.get(
                    "https://rest.uniprot.org/uniprotkb/search",
                    params={"query": q, "format": "json", "fields": fields, "size": len(batch) + 5},
                    timeout=60,
                )
                if r.status_code == 200:
                    for entry in r.json().get("results", []):
                        acc = entry.get("primaryAccession", "")
                        pf: Dict[str, List[List[int]]] = {}
                        t_ext, t_cyt = [], []
                        for ft in entry.get("features", []):
                            ft_t = ft.get("type", "")
                            loc = ft.get("location", {})
                            sv, ev = loc.get("start", {}).get("value"), loc.get("end", {}).get("value")
                            if sv is None or ev is None:
                                continue
                            si, ei = int(sv), int(ev)
                            if ft_t == "Topological domain":
                                desc = str(ft.get("description", "")).lower()
                                if "extracellular" in desc or "lumenal" in desc:
                                    t_ext.append([si, ei])
                                elif "cytoplasmic" in desc:
                                    t_cyt.append([si, ei])
                            else:
                                pf.setdefault(ft_t, []).append([si, ei])
                        if t_ext:
                            pf["Topo_Extracellular"] = t_ext
                        if t_cyt:
                            pf["Topo_Cytoplasmic"] = t_cyt
                        if acc:
                            out_b[acc] = pf
            except Exception:
                pass
            for u in batch:
                pf = out_b.get(u, {})
                (phys_cache / f"uniprot_phys_{u}.json").write_text(json.dumps(pf))
                out_b[u] = pf
            return out_b

        batches = [need_up[i:i + 40] for i in range(0, len(need_up), 40)]
        with ThreadPoolExecutor(max_workers=8) as ex:
            for f in tqdm(as_completed([ex.submit(_fetch_phys_batch, b) for b in batches]), total=len(batches), desc="UniProt phys"):
                phys_map.update(f.result())

    return pdb_map, phys_map


# =============================================================================
# 2. EXTRACT ALL 6 SIGNFOLD V3 MODALITIES ON ALL FRESH PROTEINS
# =============================================================================
_NORM_3D_KEYS = [
    "plddt", "plddt_grad", "rsa", "rsa_shell8_mean", "cn8", "cn12", "cn8_long",
    "hse_ratio", "dir_occlusion", "depth_to_surface", "dist_centroid_norm", "pocket_concavity",
    "gnm_msf_slow", "gnm_hinge_strain", "gnm_prs_eff", "gnm_prs_sens",
    "graph_clustering", "graph_closeness", "graph_betweenness", "graph_pagerank", "graph_long_range_ratio",
]


def _extract_3d_worker(args: Tuple[str, str, dict, str]) -> Optional[str]:
    u, pdb_str, phys_d, out_str = args
    try:
        d3d = extract_protein_3d_features(Path(pdb_str))
        for k in _NORM_3D_KEYS:
            z, pct = within_protein_normalize(d3d[k])
            d3d[f"{k}_z"] = z
            d3d[f"{k}_pct"] = pct
        up_s, up_p = _compute_uniprot_3d_site_features(d3d["resnums"], d3d["CA"], phys_d)
        d3d.update(up_s)
        for k, v in up_p.items():
            d3d[k] = np.array([v], dtype=np.float32)
        np.savez_compressed(out_str, **d3d)
        return None
    except Exception as exc:
        return f"{u}: {exc}"


def extract_3d_and_uniprot(uids: List[str], pdb_map: Dict[str, Path], phys_map: Dict[str, dict]) -> None:
    print("\n[FRESH MODALITY 1/6] extracting 3d biophysics, gnm dynamics & wild-type uniprot 3d distances...", flush=True)
    todo = [u for u in uids if u in pdb_map and not (PROT_3D / f"{u}.npz").exists()]
    if todo:
        jobs = [(u, str(pdb_map[u]), phys_map.get(u, {}), str(PROT_3D / f"{u}.npz")) for u in todo]
        n_workers = max(1, min(os.cpu_count() or 8, 12))
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            errs = [e for e in tqdm(ex.map(_extract_3d_worker, jobs), total=len(jobs), desc="3D+GNM+UP") if e]
        if errs:
            print(f"  warn: {len(errs)} 3d extractions failed (first: {errs[0]})", flush=True)


@torch.inference_mode()
def extract_pesto(uids: List[str], pdb_map: Dict[str, Path], device: torch.device) -> None:
    print("\n[FRESH MODALITY 2/6] extracting pesto 5-channel 3d quaternary interfaces...", flush=True)
    for _a, _t in [("object", object), ("float", float), ("int", int), ("bool", bool)]:
        if not hasattr(np, _a):
            setattr(np, _a, _t)

    pesto_root = Path("/content/PeSTo")
    if not pesto_root.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/LBM-EPFL/PeSTo.git", str(pesto_root)], check=True)
    save_path = pesto_root / "model" / "save" / "i_v4_1_2021-09-07_11-21"
    for p in (str(pesto_root), str(save_path)):
        if p not in sys.path:
            sys.path.insert(0, p)

    from config import config_model
    from model import Model as PeSToModel
    from src.data_encoding import encode_features, encode_structure, extract_topology
    from src.dataset import StructuresDataset
    from src.structure import concatenate_chains

    pm = PeSToModel(config_model)
    pm.load_state_dict(torch.load(save_path / "model_ckpt.pt", map_location="cpu", weights_only=False))
    pm = pm.to(device).eval()

    ch_names = ["prot", "dna", "ion", "lig", "lip"]
    todo = [u for u in uids if (PROT_3D / f"{u}.npz").exists() and not (PROT_PESTO / f"{u}.npz").exists()]
    n_skip = 0
    for u in tqdm(todo, desc="PeSTo 5-ch"):
        d3 = np.load(PROT_3D / f"{u}.npz", allow_pickle=False)
        resnums_3d = d3["resnums"]
        ca_3d = d3["CA"]
        L3 = len(resnums_3d)
        aligned = np.zeros((L3, 5), dtype=np.float32)
        try:
            ds = StructuresDataset([str(pdb_map[u])], with_preprocessing=True)
            subunits, _ = ds[0]
            st = concatenate_chains(subunits)
            if st["xyz"].shape[0] > 20000:
                n_skip += 1
            else:
                X, M = encode_structure(st)
                q = encode_features(st)[0]
                Xg = X.to(device)
                ids_topk, _, _, _, _ = extract_topology(Xg, 64)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z = pm(Xg, ids_topk, q.to(device), M.float().to(device))
                probs = torch.sigmoid(z.float()).cpu().numpy().astype(np.float32)
                first_atoms = np.argmax(M.numpy(), axis=0)
                pesto_res = st["resid"][first_atoms].astype(np.int32)
                pr_map = {int(r): i for i, r in enumerate(pesto_res)}
                for i, r in enumerate(resnums_3d):
                    if int(r) in pr_map and pr_map[int(r)] < len(probs):
                        aligned[i] = probs[pr_map[int(r)]]
        except Exception:
            n_skip += 1

        tree_ca = cKDTree(ca_3d)
        shell8 = aligned.copy()
        for i, js in enumerate(tree_ca.query_ball_tree(tree_ca, r=8.0)):
            oth = [j for j in js if j != i]
            if oth:
                shell8[i] = aligned[oth].mean(axis=0)

        p_any = aligned.max(axis=1)
        p_nonprot = aligned[:, 1:].max(axis=1)
        az, ap = within_protein_normalize(p_any)
        nz, _ = within_protein_normalize(p_nonprot)
        pack: Dict[str, np.ndarray] = {
            "pesto_any_max": p_any, "pesto_nonprot_max": p_nonprot,
            "pesto_any_shell8": shell8.max(axis=1), "pesto_any_z": az, "pesto_any_pct": ap,
            "pesto_nonprot_z": nz,
            "prot_pesto_any_mean": np.array([float(p_any.mean())], dtype=np.float32),
            "prot_pesto_any_frac50": np.array([float((p_any >= 0.5).mean())], dtype=np.float32),
        }
        for ci, cn in enumerate(ch_names):
            v = aligned[:, ci]
            zv, pv = within_protein_normalize(v)
            pack[f"pesto_{cn}"] = v
            pack[f"pesto_{cn}_z"] = zv
            pack[f"pesto_{cn}_pct"] = pv
            pack[f"pesto_{cn}_shell8"] = shell8[:, ci]
            pack[f"prot_pesto_{cn}_mean"] = np.array([float(v.mean())], dtype=np.float32)
            pack[f"prot_pesto_{cn}_p90"] = np.array([float(np.percentile(v, 90))], dtype=np.float32)
            pack[f"prot_pesto_{cn}_frac50"] = np.array([float((v >= 0.5).mean())], dtype=np.float32)
        np.savez_compressed(PROT_PESTO / f"{u}.npz", **pack)

    del pm
    torch.cuda.empty_cache()
    if n_skip:
        print(f"  pesto skipped/zero-padded {n_skip} oversized (>20k atom) structures", flush=True)


@torch.inference_mode()
def extract_thermompnn_mpnn(uids: List[str], pdb_map: Dict[str, Path], device: torch.device) -> None:
    print("\n[FRESH MODALITY 3/6] extracting thermompnn ddg + masked-self proteinmpnn...", flush=True)
    tdir = Path("/content/ThermoMPNN")
    if not tdir.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/Kuhlman-Lab/ThermoMPNN.git", str(tdir)], check=True)
    if str(tdir) not in sys.path:
        sys.path.insert(0, str(tdir))

    from omegaconf import OmegaConf
    from protein_mpnn_utils import alt_parse_PDB, cat_neighbors_nodes, gather_nodes, tied_featurize
    from transfer_model import ALPHABET, TransferModel

    cfg = OmegaConf.create({
        "platform": {"thermompnn_dir": str(tdir)},
        "model": {"hidden_dims": [64, 32], "subtract_mut": True, "num_final_layers": 2, "freeze_weights": True, "load_pretrained": True, "lightattn": True, "lr_schedule": True},
        "decoding_order": "left-to-right",
    })
    tm = TransferModel(cfg)
    ckpt = torch.load(tdir / "models" / "thermoMPNN_default.pt", map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    tm.load_state_dict({(k[6:] if k.startswith("model.") else k): v for k, v in sd.items()}, strict=False)
    tm = tm.to(device).eval()
    pm = tm.prot_mpnn
    mpnn_map = {a: i for i, a in enumerate(ALPHABET[:20])}

    todo = [u for u in uids if (PROT_3D / f"{u}.npz").exists() and not (PROT_STAB / f"{u}.npz").exists()]
    for u in tqdm(todo, desc="ThermoMPNN+MPNN"):
        try:
            pdb_dict = alt_parse_PDB(str(pdb_map[u]), "A")[0]
            L = len(pdb_dict["seq"])
            tf_out = tied_featurize([pdb_dict], device, None, None, None, None, None, None, ca_only=False)
            X, S, mask, _, chain_M, chain_enc = tf_out[0], tf_out[1], tf_out[2], tf_out[3], tf_out[4], tf_out[5]
            residue_idx = tf_out[12]

            all_hid, mpnn_emb_s, _ = pm(X, S, mask, chain_M, residue_idx, chain_enc, None)
            lin_all = torch.cat([torch.cat(all_hid[:tm.num_final_layers], dim=-1)[0], mpnn_emb_s[0]], dim=-1)
            if tm.lightattn:
                x_in = lin_all.unsqueeze(-1)
                lin_all = (tm.light_attention.dropout(tm.light_attention.feature_convolution(x_in)) * tm.light_attention.softmax(tm.light_attention.attention_convolution(x_in))).squeeze(-1)
            raw_ddg = tm.ddg_out(tm.both_out(lin_all).unsqueeze(-1)).squeeze(-1)
            wt_idx_t = S[0].long()
            ddg_mat = (raw_ddg - raw_ddg[torch.arange(L, device=device), wt_idx_t].unsqueeze(-1))[:, :20].float().cpu().numpy()

            E, E_idx = pm.features(X, mask, residue_idx, chain_enc)
            h_V = torch.zeros((E.shape[0], E.shape[1], E.shape[-1]), device=device)
            h_E = pm.W_e(E)
            m_att = mask.unsqueeze(-1) * gather_nodes(mask.unsqueeze(-1), E_idx).squeeze(-1)
            for layer in pm.encoder_layers:
                h_V, h_E = layer(h_V, h_E, E_idx, mask, m_att)

            h_EXV_zero = cat_neighbors_nodes(h_V, cat_neighbors_nodes(torch.zeros_like(h_V), h_E, E_idx), E_idx)
            h_bb = h_V
            for layer in pm.decoder_layers:
                h_bb = layer(h_bb, h_EXV_zero, mask)
            logp_bb = F.log_softmax(pm.W_out(h_bb)[0], dim=-1)[:, :20].float().cpu().numpy()

            h_ES = cat_neighbors_nodes(pm.W_s(S), h_E, E_idx)
            self_i = torch.arange(L, device=device).view(1, L, 1)
            m_ns = (E_idx != self_i).float().unsqueeze(-1)
            m_1d = mask.view(1, L, 1, 1)
            h_ctx = h_V
            for layer in pm.decoder_layers:
                h_ESV = (m_1d * m_ns) * cat_neighbors_nodes(h_ctx, h_ES, E_idx) + (m_1d * (1.0 - m_ns)) * h_EXV_zero
                h_ctx = layer(h_ctx, h_ESV, mask)
            logp_ctx = F.log_softmax(pm.W_out(h_ctx)[0], dim=-1)[:, :20].float().cpu().numpy()

            wt_i = np.clip([mpnn_map.get(a, 0) for a in pdb_dict["seq"]], 0, 19)
            ddg_sm = np.array([np.delete(ddg_mat[i], wt_i[i]).mean() for i in range(L)], dtype=np.float32)
            ddg_fd = np.array([(np.delete(ddg_mat[i], wt_i[i]) > 1.0).mean() for i in range(L)], dtype=np.float32)
            p_bb = np.exp(logp_bb - np.logaddexp.reduce(logp_bb, axis=1, keepdims=True))
            p_ctx = np.exp(logp_ctx - np.logaddexp.reduce(logp_ctx, axis=1, keepdims=True))
            bb_ent = -(p_bb * np.log(np.clip(p_bb, 1e-12, 1.0))).sum(axis=1).astype(np.float32)
            ctx_ent = -(p_ctx * np.log(np.clip(p_ctx, 1e-12, 1.0))).sum(axis=1).astype(np.float32)
            np.savez_compressed(
                PROT_STAB / f"{u}.npz",
                ddg_mat=ddg_mat.astype(np.float16),
                logp_bb=logp_bb.astype(np.float16),
                logp_ctx=logp_ctx.astype(np.float16),
                ddg_site_mean=ddg_sm,
                ddg_site_fd=ddg_fd,
                bb_ent=bb_ent,
                ctx_ent=ctx_ent,
                seq=np.array([pdb_dict["seq"]]),
            )
        except Exception as exc:
            print(f"  warn stab failed for {u}: {exc}", flush=True)

    del tm
    torch.cuda.empty_cache()


@torch.inference_mode()
def extract_saprot(uids: List[str], pdb_map: Dict[str, Path], device: torch.device) -> None:
    print("\n[FRESH MODALITY 4/6] extracting foldseek 3di + saprot 650m af2...", flush=True)
    fs_bin = shutil.which("foldseek")
    if fs_bin is None:
        fs_cand = Path("/content/foldseek/bin/foldseek")
        if not fs_cand.exists():
            subprocess.run("wget -q https://mmseqs.com/foldseek/foldseek-linux-avx2.tar.gz -O /tmp/fs.tar.gz && tar -xzf /tmp/fs.tar.gz -C /content && rm -f /tmp/fs.tar.gz", shell=True, check=True)
        fs_bin = str(fs_cand)

    todo = [u for u in uids if (PROT_3D / f"{u}.npz").exists() and not (PROT_SAPROT / f"{u}.npz").exists()]
    if not todo:
        return

    # batch foldseek 3di conversion on all pdb files in one shot (ultra-fast!)
    td = Path(tempfile.mkdtemp(prefix="fs_fresh_"))
    fs_map: Dict[str, Tuple[str, str]] = {}
    try:
        link_dir = td / "pdbs"
        link_dir.mkdir()
        for u in todo:
            os.symlink(str(pdb_map[u]), str(link_dir / f"{u}.pdb"))
        out_tsv = td / "all_3di.tsv"
        subprocess.run([fs_bin, "structureto3didescriptor", str(link_dir), str(out_tsv), "-v", "0"], check=True)
        for line in out_tsv.read_text().splitlines():
            parts = line.split("\t")
            if len(parts) >= 3:
                uid_k = os.path.basename(parts[0]).replace(".pdb", "").split("_")[0]
                fs_map[uid_k] = (parts[1].strip(), parts[2].strip().lower())
    finally:
        shutil.rmtree(td, ignore_errors=True)

    from transformers import AutoModelForMaskedLM, AutoTokenizer
    sname = "westlake-repl/SaProt_650M_AF2"
    tok = AutoTokenizer.from_pretrained(sname)
    model = AutoModelForMaskedLM.from_pretrained(sname, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32).to(device).eval()
    vocab = tok.get_vocab()
    s3di_chars = list("acdefghiklmnpqrstvwy#")
    s3di_to_col = {c: j for j, c in enumerate(s3di_chars)}
    aa_3di_ids = torch.zeros((20, len(s3di_chars)), dtype=torch.long, device=device)
    for ai, aa in enumerate(AA_LIST):
        for sj, sc in enumerate(s3di_chars):
            aa_3di_ids[ai, sj] = vocab.get(f"{aa}{sc}", tok.unk_token_id)

    for u in tqdm(todo, desc="SaProt 650M"):
        if u not in fs_map:
            continue
        d3 = np.load(PROT_3D / f"{u}.npz", allow_pickle=False)
        plddt = d3["plddt"]
        fs_aa, fs_3di = fs_map[u]
        L = min(len(fs_aa), len(fs_3di), len(plddt))
        if L == 0:
            continue
        m3di = [fs_3di[i] if (plddt[i] >= 70.0 and fs_3di[i] in s3di_to_col) else "#" for i in range(L)]
        sa_toks = [f"{(fs_aa[i] if fs_aa[i] in AA_TO_IDX else 'A')}{m3di[i]}" for i in range(L)]

        marg_lp = np.zeros((L, 20), dtype=np.float32)
        fix_lp = np.zeros((L, 20), dtype=np.float32)
        cnt = np.zeros(L, dtype=np.float32)
        win, stride = 512, 384
        starts = [0] if L <= win else list(range(0, max(1, L - win + 1), stride))
        if L > win and starts[-1] + win < L:
            starts.append(L - win)
        for st in starts:
            en = min(L, st + win)
            enc = tok("".join(sa_toks[st:en]), return_tensors="pt", add_special_tokens=True)
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits[0, 1:1 + (en - st)].float()
            lp_v = F.log_softmax(logits, dim=-1)
            sub_lp = lp_v[:, aa_3di_ids]
            m_lp = F.log_softmax(torch.logsumexp(sub_lp, dim=-1), dim=-1).cpu().numpy()
            scols = torch.tensor([s3di_to_col[m3di[st + k]] for k in range(en - st)], device=device)
            f_lp = F.log_softmax(sub_lp[torch.arange(en - st, device=device), :, scols], dim=-1).cpu().numpy()
            marg_lp[st:en] += m_lp
            fix_lp[st:en] += f_lp
            cnt[st:en] += 1.0
        marg_lp /= np.maximum(cnt[:, None], 1.0)
        fix_lp /= np.maximum(cnt[:, None], 1.0)
        wt_i = np.clip([AA_TO_IDX.get(a, 0) for a in fs_aa[:L]], 0, 19)
        wt_m = marg_lp[np.arange(L), wt_i]
        ent = -(np.exp(marg_lp) * marg_lp).sum(axis=1).astype(np.float32)
        site_mean = (((marg_lp.sum(axis=1) - wt_m) / 19.0) - wt_m).astype(np.float32)
        np.savez_compressed(
            PROT_SAPROT / f"{u}.npz",
            marg_lp=marg_lp.astype(np.float16),
            fix_lp=fix_lp.astype(np.float16),
            ent=ent,
            site_mean=site_mean,
        )

    del model
    torch.cuda.empty_cache()


@torch.inference_mode()
def extract_esm2_full(uids: List[str], u2seq: Dict[str, str], device: torch.device) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    print("\n[FRESH MODALITY 5/6] extracting full-length tiled esm-2 650m profiles + protein embeddings...", flush=True)
    emb_p = FEAT / "fresh_protein_mean_std_esm2.npz"
    emb_map: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    if emb_p.exists():
        z = np.load(emb_p, allow_pickle=False)
        for i, u in enumerate(z["uids"]):
            emb_map[str(u)] = (z["mean_emb"][i].astype(np.float32), z["std_emb"][i].astype(np.float32))

    todo = [u for u in uids if u in u2seq and (u not in emb_map or not (PROT_ESM2 / f"{u}.npz").exists())]
    if todo:
        from transformers import AutoModelForMaskedLM, AutoTokenizer
        ename = "facebook/esm2_t33_650M_UR50D"
        tok = AutoTokenizer.from_pretrained(ename)
        model = AutoModelForMaskedLM.from_pretrained(ename, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32).to(device).eval()
        aa_ids = torch.tensor([tok.convert_tokens_to_ids(a) for a in AA_LIST], device=device, dtype=torch.long)

        for u in tqdm(todo, desc="ESM-2 650M WT"):
            seq = u2seq[u]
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
                enc = tok([seq[st:en]], return_tensors="pt", add_special_tokens=True)
                enc = {k: v.to(device) for k, v in enc.items()}
                out = model(**enc, output_hidden_states=True)
                Lw = en - st
                h_sum[st:en] += out.hidden_states[-1][0, 1:1 + Lw].float().cpu().numpy()
                lp_sum[st:en] += F.log_softmax(out.logits[0, 1:1 + Lw].index_select(-1, aa_ids).float(), dim=-1).cpu().numpy()
                cnt[st:en] += 1.0
            h_full = h_sum / np.maximum(cnt[:, None], 1.0)
            lp_full = lp_sum / np.maximum(cnt[:, None], 1.0)
            emb_map[u] = (h_full.mean(axis=0).astype(np.float32), h_full.std(axis=0).astype(np.float32))
            wt_i = np.clip([AA_TO_IDX.get(a, 0) for a in seq], 0, 19)
            wt_lp = lp_full[np.arange(L), wt_i]
            ent = -(np.exp(lp_full) * lp_full).sum(axis=1).astype(np.float32)
            sm = (((lp_full.sum(axis=1) - wt_lp) / 19.0) - wt_lp).astype(np.float32)
            np.savez_compressed(PROT_ESM2 / f"{u}.npz", lp=lp_full.astype(np.float16), ent=ent, site_mean_llr=sm)

        del model
        torch.cuda.empty_cache()
        all_u = sorted(emb_map.keys())
        np.savez_compressed(
            emb_p,
            uids=np.array(all_u),
            mean_emb=np.stack([emb_map[u][0].astype(np.float16) for u in all_u]),
            std_emb=np.stack([emb_map[u][1].astype(np.float16) for u in all_u]),
        )
    return emb_map


@torch.inference_mode()
def score_actual_jennie_fresh(
    variants_df: pd.DataFrame,
    u2seq: Dict[str, str],
    cache_p: Path,
    device: torch.device,
) -> pd.DataFrame:
    """score fresh variants with official published actual jennie (glof_clf.pkl)."""
    uniq = variants_df[["uniprot_id", "ref_aa", "pos", "alt_aa"]].drop_duplicates().reset_index(drop=True)
    uniq = uniq[uniq["uniprot_id"].isin(u2seq)].reset_index(drop=True)
    if cache_p.exists():
        cached = pd.read_parquet(cache_p)
        if len(cached) >= len(uniq):
            print(f"\n[FRESH MODALITY 6/6] loaded cached actual jennie scores ({len(cached):,} variants).", flush=True)
            return cached
        print(f"  cached jennie has {len(cached)} < {len(uniq)} variants; rescoring full fresh set...", flush=True)
    print(f"\n[FRESH MODALITY 6/6] scoring {len(uniq):,} unique fresh variants with ACTUAL JENNIE (glof_clf.pkl)...", flush=True)

    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
    model = AutoModel.from_pretrained(
        "facebook/esm2_t33_650M_UR50D", dtype=torch.bfloat16 if device.type == "cuda" else torch.float32
    ).to(device).eval()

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
        for u, vec in zip(bu, embed_batch([u2seq[u] for u in bu])):
            wt_map[u] = vec

    keys = list(zip(uniq["uniprot_id"], uniq["pos"].astype(int), uniq["alt_aa"]))
    mut_map: Dict[Tuple[str, int, str], np.ndarray] = {}
    to_run = []
    for u, p, a in sorted(set(keys)):
        if p > 1020:
            mut_map[(u, p, a)] = wt_map[u]
        else:
            to_run.append((u, p, a))
    to_run.sort(key=lambda x: min(len(u2seq[x[0]]), 1022))

    for s in tqdm(range(0, len(to_run), 32), desc="JENNIE MUT"):
        ch = to_run[s:s + 32]
        mseqs = [u2seq[u][:p - 1] + a + u2seq[u][p:] for u, p, a in ch]
        for k, vec in zip(ch, embed_batch(mseqs)):
            mut_map[k] = vec

    X_2560 = np.empty((len(uniq), 2560), dtype=np.float32)
    for i, (u, p, a) in enumerate(keys):
        X_2560[i, :1280] = wt_map[u]
        X_2560[i, 1280:] = mut_map[(u, p, a)]

    del model
    torch.cuda.empty_cache()

    pkl_p = WORK / "glof_clf.pkl"
    if not pkl_p.exists():
        r = requests.get("https://huggingface.co/victormaricato/glof-lof-gof-classifier/resolve/main/glof_clf.pkl", timeout=180)
        r.raise_for_status()
        pkl_p.write_bytes(r.content)

    x_p, out_p = FRESH / "jennie_fresh_X.npy", FRESH / "jennie_fresh_probs.npy"
    np.save(x_p, X_2560)
    helper = FRESH / "run_jennie_fresh.py"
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
    x_p.unlink(missing_ok=True)
    return uniq


# =============================================================================
# 3. ASSEMBLE EXACT V3 FEATURES PER PROTEIN & SCORE WITH SHIPPED SIGNFOLD V3.1
# =============================================================================
def score_cohort_from_extracted_modalities(
    df: pd.DataFrame,
    pred: SignFoldPredictor,
    u2seq: Dict[str, str],
    emb_map: Dict[str, Tuple[np.ndarray, np.ndarray]],
    desc: str,
) -> pd.DataFrame:
    """build exact v3 feature dicts from cached protein modalities and run shipped SignFoldPredictor."""
    tdir = Path("/content/ThermoMPNN")
    if str(tdir) not in sys.path:
        sys.path.insert(0, str(tdir))
    from transfer_model import ALPHABET

    mpnn_map = {a: i for i, a in enumerate(ALPHABET[:20])}
    zero = np.zeros(1280, dtype=np.float32)

    out_rows = []
    for uid, grp in tqdm(df.groupby("uniprot_id", sort=False), total=df["uniprot_id"].nunique(), desc=desc):
        p3 = PROT_3D / f"{uid}.npz"
        ps = PROT_STAB / f"{uid}.npz"
        pe = PROT_ESM2 / f"{uid}.npz"
        if not (p3.exists() and ps.exists() and pe.exists() and uid in u2seq):
            continue

        d3 = np.load(p3, allow_pickle=False)
        ds = np.load(ps, allow_pickle=False)
        de = np.load(pe, allow_pickle=False)
        dp = np.load(PROT_PESTO / f"{uid}.npz", allow_pickle=False) if (PROT_PESTO / f"{uid}.npz").exists() else None
        dsa = np.load(PROT_SAPROT / f"{uid}.npz", allow_pickle=False) if (PROT_SAPROT / f"{uid}.npz").exists() else None

        resnums = d3["resnums"]
        r3_map = {int(r): i for i, r in enumerate(resnums)}
        ca = d3["CA"]
        tree_ca = cKDTree(ca)
        nbr_lists = tree_ca.query_ball_tree(tree_ca, r=8.0)

        # stability & mpnn protein-level normalizations matching predictor._predict_variant_v3
        ddg_mat = ds["ddg_mat"].astype(np.float32)
        logp_bb = ds["logp_bb"].astype(np.float32)
        logp_ctx = ds["logp_ctx"].astype(np.float32)
        ddg_sm = ds["ddg_site_mean"].astype(np.float32)
        ddg_fd = ds["ddg_site_fd"].astype(np.float32)
        bb_ent = ds["bb_ent"].astype(np.float32)
        ctx_ent = ds["ctx_ent"].astype(np.float32)
        L_pdb = len(ddg_sm)
        pdb_seq = str(ds["seq"][0])
        wt_i_arr = np.clip([mpnn_map.get(a, 0) for a in pdb_seq], 0, 19)
        ctx_wt_lp = logp_ctx[np.arange(L_pdb), wt_i_arr]

        ddg_sh8 = ddg_sm.copy()
        for i, js in enumerate(nbr_lists):
            oth = [j for j in js if j != i and j < L_pdb]
            if oth and i < L_pdb:
                ddg_sh8[i] = float(ddg_sm[oth].mean())
        dsm_z, dsm_pct = within_protein_normalize(ddg_sm)
        ds8_z, _ = within_protein_normalize(ddg_sh8)
        bbe_z, _ = within_protein_normalize(bb_ent)
        ctxe_z, _ = within_protein_normalize(ctx_ent)

        all_ddg = ddg_mat.ravel()
        ddg_med = float(np.median(all_ddg))
        q75, q25 = np.percentile(all_ddg, [75, 25])
        ddg_sc = max((q75 - q25) / 1.349, float(np.std(all_ddg)), 0.1)
        ctx_all = (logp_ctx - ctx_wt_lp[:, None]).ravel()
        ctx_med, ctx_std = float(np.median(ctx_all)), max(float(np.std(ctx_all)), 0.1)

        # esm-2 protein-level normalizations
        seq = u2seq[uid]
        L_seq = len(seq)
        esm_lp = de["lp"].astype(np.float32)
        esm_ent = de["ent"].astype(np.float32)
        esm_sm = de["site_mean_llr"].astype(np.float32)
        esm_ent_z, _ = within_protein_normalize(esm_ent)
        esm_sm_z, _ = within_protein_normalize(esm_sm)
        esm_med, esm_std = float(np.median(esm_sm)), max(float(np.std(esm_sm)), 0.2)
        esm_on_3d = np.array([esm_sm[int(r) - 1] if 1 <= int(r) <= L_seq else esm_med for r in resnums], dtype=np.float32)
        esm_sh8 = esm_on_3d.copy()
        for i, js in enumerate(nbr_lists):
            oth = [j for j in js if j != i]
            if oth:
                esm_sh8[i] = float(esm_on_3d[oth].mean())
        esm_sh8_z, _ = within_protein_normalize(esm_sh8)

        # saprot protein-level normalizations (or clean esm-2 fallback if foldseek failed)
        has_sa = dsa is not None and len(dsa["ent"]) > 0
        if has_sa:
            sa_mlp = dsa["marg_lp"].astype(np.float32)
            sa_flp = dsa["fix_lp"].astype(np.float32)
            sa_ent = dsa["ent"].astype(np.float32)
            sa_sm = dsa["site_mean"].astype(np.float32)
            sa_ent_z, _ = within_protein_normalize(sa_ent)
            sa_sm_z, _ = within_protein_normalize(sa_sm)
            sa_med, sa_std = float(np.median(sa_sm)), max(float(np.std(sa_sm)), 0.2)
            sa_on_3d = np.array([sa_sm[k] if k < len(sa_sm) else sa_med for k in range(len(resnums))], dtype=np.float32)
            sa_sh8 = sa_on_3d.copy()
            for i, js in enumerate(nbr_lists):
                oth = [j for j in js if j != i]
                if oth:
                    sa_sh8[i] = float(sa_on_3d[oth].mean())
            sa_sh8_z, _ = within_protein_normalize(sa_sh8)
            sa_prot_meta = {"prot_saprot_ent_mean": float(sa_ent.mean()), "prot_saprot_llr_mean": float(sa_sm.mean())}
        else:
            sa_prot_meta = {"prot_saprot_ent_mean": float(esm_ent.mean()), "prot_saprot_llr_mean": float(esm_sm.mean())}

        # protein-level summary dict
        prot_feat: Dict[str, float] = {
            "prot_len": float(L_seq),
            "prot_esm2_ent_mean": float(esm_ent.mean()),
            "prot_esm2_llr_mean": float(esm_sm.mean()),
            "prot_plddt_mean": float(np.mean(d3["plddt"])),
            "prot_plddt_std": float(np.std(d3["plddt"])),
            "prot_frac_disordered": float(np.mean(d3["plddt"] < 50.0)),
            "prot_frac_high_conf": float(np.mean(d3["plddt"] > 90.0)),
            "prot_rsa_mean": float(np.mean(d3["rsa"])),
            "prot_frac_buried": float(np.mean(d3["rsa"] < 0.15)),
            "prot_cn8_mean": float(np.mean(d3["cn8"])),
            "prot_helix_frac": float(np.mean(d3["is_helix"])),
            "prot_sheet_frac": float(np.mean(d3["is_sheet"])),
            "prot_coil_frac": float(np.mean(d3["is_coil"])),
            "prot_gnm_msf_mean": float(np.mean(d3["gnm_msf_slow"])),
            "prot_gnm_hinge_std": float(np.std(d3["gnm_hinge_strain"])),
            "prot_betweenness_max": float(np.max(d3["graph_betweenness"])),
            "prot_long_range_mean": float(np.mean(d3["graph_long_range_ratio"])),
            "prot_ddg_mean": float(ddg_sm.mean()),
            "prot_ddg_frac_destab": float(ddg_fd.mean()),
            "prot_bb_ent_mean": float(bb_ent.mean()),
            "prot_ctx_ent_mean": float(ctx_ent.mean()),
            **sa_prot_meta,
        }
        for k in d3.files:
            if k.startswith("prot_"):
                prot_feat[k] = float(d3[k][0])
        if dp is not None:
            for k in dp.files:
                if k.startswith("prot_"):
                    prot_feat[k] = float(dp[k][0])

        hm, hs = emb_map.get(uid, (zero, zero))
        d3_site_keys = [
            k for k in d3.files
            if k not in ("resnums", "CA", "CB") and not k.startswith("prot_")
            and d3[k].ndim == 1 and len(d3[k]) == len(resnums)
            and np.issubdtype(d3[k].dtype, np.number)
        ]
        dp_site_keys = [
            k for k in dp.files
            if not k.startswith("prot_") and dp[k].ndim == 1 and len(dp[k]) == len(resnums)
            and np.issubdtype(dp[k].dtype, np.number)
        ] if dp is not None else []

        for r in grp.itertuples(index=False):
            rd = r._asdict()
            pos = int(rd["pos"])
            ref_aa = str(rd["ref_aa"])
            alt_aa = str(rd["alt_aa"])
            gene = str(rd["gene"])
            if pos not in r3_map or pos < 1 or pos > L_seq:
                continue
            i3 = r3_map[pos]
            if i3 >= L_pdb:
                continue
            ie = pos - 1
            ri_m, ai_m = mpnn_map.get(ref_aa, 0), mpnn_map.get(alt_aa, 0)
            ri_e, ai_e = AA_TO_IDX.get(ref_aa, 0), AA_TO_IDX.get(alt_aa, 0)

            sf: Dict[str, float] = {k: float(d3[k][i3]) for k in d3_site_keys}
            if dp is not None:
                for k in dp_site_keys:
                    sf[k] = float(dp[k][i3])
            else:
                for cn in ("any_max", "nonprot_max", "any_shell8", "any_z", "any_pct", "nonprot_z"):
                    sf[f"pesto_{cn}"] = 0.0
                for cn in ("prot", "dna", "ion", "lig", "lip"):
                    for suf in ("", "_z", "_pct", "_shell8"):
                        sf[f"pesto_{cn}{suf}"] = 0.0

            ddg_v = float(ddg_mat[i3, ai_m])
            ddg_z = float(np.clip((ddg_v - ddg_med) / ddg_sc, -6.0, 6.0))
            bb_llr = float(logp_bb[i3, ai_m] - logp_bb[i3, ri_m])
            ctx_llr = float(logp_ctx[i3, ai_m] - logp_ctx[i3, ri_m])
            ctx_z = float(np.clip((ctx_llr - ctx_med) / ctx_std, -6.0, 6.0))
            sf.update({
                "ddg_pred": ddg_v, "ddg_abs": abs(ddg_v), "ddg_z_prot": ddg_z,
                "ddg_site_mean": float(ddg_sm[i3]), "ddg_site_mean_z": float(dsm_z[i3]),
                "ddg_site_mean_pct": float(dsm_pct[i3]), "ddg_rel_site": ddg_v - float(ddg_sm[i3]),
                "ddg_site_fd": float(ddg_fd[i3]), "ddg_shell8_z": float(ds8_z[i3]),
                "contrast_ddg_minus_shell8": float(ddg_sm[i3] - ddg_sh8[i3]),
                "mpnn_bb_llr": bb_llr, "mpnn_ctx_llr": ctx_llr, "mpnn_ctx_llr_z_prot": ctx_z,
                "mpnn_ctx_minus_bb": ctx_llr - bb_llr,
                "bb_ent_z": float(bbe_z[i3]), "ctx_ent_z": float(ctxe_z[i3]),
                "contrast_plddt_minus_shell8": float(d3["plddt"][i3] - d3["plddt_shell8_mean"][i3]),
                "contrast_rsa_minus_shell8": float(d3["rsa"][i3] - d3["rsa_shell8_mean"][i3]),
            })

            esm_llr = float(esm_lp[ie, ai_e] - esm_lp[ie, ri_e])
            esm_z = float(np.clip((esm_llr - esm_med) / esm_std, -6.0, 6.0))
            sf.update({
                "esm2_wt_llr": esm_llr, "esm2_llr_z_prot": esm_z,
                "esm2_site_mean_llr": float(esm_sm[ie]), "esm2_site_mean_z": float(esm_sm_z[ie]),
                "esm2_llr_rel_site": esm_llr - float(esm_sm[ie]),
                "esm2_ent": float(esm_ent[ie]), "esm2_ent_z": float(esm_ent_z[ie]),
                "esm2_shell8_z": float(esm_sh8_z[i3]), "esm2_site_minus_shell8": float(esm_sm[ie] - esm_sh8[i3]),
            })

            if has_sa and i3 < len(sa_mlp):
                sa_llr = float(sa_mlp[i3, ai_e] - sa_mlp[i3, ri_e])
                sa_fllr = float(sa_flp[i3, ai_e] - sa_flp[i3, ri_e])
                sa_z = float(np.clip((sa_llr - sa_med) / sa_std, -6.0, 6.0))
                sf.update({
                    "saprot_llr": sa_llr, "saprot_fixed3di_llr": sa_fllr, "saprot_llr_z_prot": sa_z,
                    "saprot_site_mean_z": float(sa_sm_z[i3]), "saprot_llr_rel_site": sa_llr - float(sa_sm[i3]),
                    "saprot_ent_z": float(sa_ent_z[i3]), "saprot_3di_shift": sa_llr - sa_fllr,
                    "saprot_shell8_z": float(sa_sh8_z[i3]), "saprot_site_minus_shell8": float(sa_sm[i3] - sa_sh8[i3]),
                })
            else:
                sf.update({
                    "saprot_llr": esm_llr, "saprot_fixed3di_llr": esm_llr, "saprot_llr_z_prot": esm_z,
                    "saprot_site_mean_z": float(esm_sm_z[ie]), "saprot_llr_rel_site": 0.0,
                    "saprot_ent_z": float(esm_ent_z[ie]), "saprot_3di_shift": 0.0,
                    "saprot_shell8_z": float(esm_sh8_z[i3]), "saprot_site_minus_shell8": float(esm_sm[ie] - esm_sh8[i3]),
                })

            aa_f = compute_aa_substitution_features(ref_aa, alt_aa)
            sf.update(aa_f)
            mild = float(np.exp(-0.5 * (max(ddg_v, 0.0) / 1.2) ** 2))
            sf.update({
                "inter_steric_clash": aa_f["aa_vol_delta"] * sf["cn8"],
                "inter_pro_in_helix": aa_f["aa_to_pro"] * sf["is_helix"],
                "inter_surf_cys_change": float(sf["rsa"] > 0.20) * (aa_f["aa_to_cys"] + aa_f["aa_from_cys"]),
                "inter_charge_rev_mild": aa_f["aa_charge_reversal"] * mild,
                "contrast_esm_minus_mpnn_z": esm_z - ctx_z,
                "contrast_saprot_minus_mpnn_z": sf["saprot_llr_z_prot"] - ctx_z,
                "contrast_esm_minus_saprot_z": esm_z - sf["saprot_llr_z_prot"],
                "contrast_ev_minus_ddg_z": (-esm_z) - ddg_z,
                "contrast_saprot_ev_minus_ddg_z": (-sf["saprot_llr_z_prot"]) - ddg_z,
                "inter_pesto_prot_x_mild": sf["pesto_prot"] * mild,
                "inter_pesto_ion_x_mild": sf["pesto_ion"] * mild,
                "inter_pesto_lig_x_mild": sf["pesto_lig"] * mild,
                "inter_pesto_dna_x_mild": sf["pesto_dna"] * mild,
                "inter_pesto_lip_x_mild": sf["pesto_lip"] * mild,
                "inter_pesto_any_x_mild_x_ev": sf["pesto_any_max"] * mild * max(0.0, -esm_llr),
                "inter_pesto_any_x_mild_x_sa": sf["pesto_any_max"] * mild * max(0.0, -sf["saprot_llr"]),
                "inter_func_prox_x_mild": float(np.exp(-sf["up_dist3d_any_func"] / 8.0)) * mild,
                "inter_bind_prox_x_mild": float(np.exp(-sf["up_dist3d_bind"] / 8.0)) * mild,
                "inter_disulf_prox_x_mild": float(np.exp(-sf["up_dist3d_disulf"] / 6.0)) * mild,
                "inter_tm_x_mild": sf["up_is_tm"] * mild,
                "inter_hinge_x_mild": sf["gnm_hinge_strain_pct"] * mild,
                "zs_3d_struct_index": (
                    0.30 * ctx_z - 0.25 * ddg_z - 0.25 * sf["plddt_z"]
                    + 0.10 * sf["rsa_z"] - 0.10 * sf["cn8_z"] + 0.10 * sf["bb_ent_z"]
                ),
            })

            res = pred.predict_v3_from_features(
                site_feat_dict=sf, prot_feat_dict=prot_feat,
                h_prot_mean=hm, h_prot_std=hs,
                ref_aa=ref_aa, pos=pos, alt_aa=alt_aa, gene=gene, uniprot_id=uid,
                alpha=0.10,
            )
            rd.update({
                "ddg_pred": ddg_v,
                "mpnn_ctx_llr": ctx_llr,
                "saprot_llr": sf["saprot_llr"],
                "esm2_wt_llr": esm_llr,
                "plddt": sf["plddt"],
                "rsa": sf["rsa"],
                "pesto_any_max": sf["pesto_any_max"],
                "up_dist3d_any_func": sf["up_dist3d_any_func"],
                "ship_path": res["p_pathogenic"],
                "ship_wg": res["p_gof_within_gene"],
                "ship_site": res["p_gof_site"],
                "ship_full_nogn": res["p_gof_full_no_gnomad"],
                "ship_full": res["p_gof_full"],
                "ship_gp_full": res["p_gof_gene_prior"],
                "ship_call_10": res["conformal_call"],
                "ship_sel_dir_10": res["selective_direction_call"],
                "ship_path_call": res["pathogenicity_call"],
                "ship_dir_priority": res["direction_priority"],
            })
            out_rows.append(rd)

    return pd.DataFrame(out_rows)


# =============================================================================
# 4. STATISTICAL EVALUATION HELPERS
# =============================================================================
def eval_fresh_direction(sub: pd.DataFrame, title: str, has_jennie: bool = True) -> Dict[str, Any]:
    y = sub["y_dir"].to_numpy(dtype=int)
    g = sub["gene"].to_numpy()
    models = {
        "ProteinMPNN_ctx_LLR": sub["mpnn_ctx_llr"].to_numpy(dtype=np.float64),
        "ThermoMPNN_neg_ddG": -sub["ddg_pred"].to_numpy(dtype=np.float64),
        "SaProt_LLR": sub["saprot_llr"].to_numpy(dtype=np.float64),
        "ESM2_LLR": sub["esm2_wt_llr"].to_numpy(dtype=np.float64),
        "AF2_neg_pLDDT": -sub["plddt"].to_numpy(dtype=np.float64),
        "Shipped_SignFold_WithinGene": sub["ship_wg"].to_numpy(dtype=np.float64),
        "Shipped_SignFold_Site": sub["ship_site"].to_numpy(dtype=np.float64),
        "Shipped_SignFold_Full_NoGnomAD": sub["ship_full_nogn"].to_numpy(dtype=np.float64),
        "Shipped_SignFold_Full": sub["ship_full"].to_numpy(dtype=np.float64),
    }
    if has_jennie and "jennie_dir" in sub.columns and sub["jennie_dir"].notna().all():
        models["Actual_JENNIE"] = sub["jennie_dir"].to_numpy(dtype=np.float64)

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

    print(f"\n  [FRESH {title}] n={len(sub)} (GOF={int(y.sum())}, LOF={int((y==0).sum())}), genes={sub['gene'].nunique()}", flush=True)
    for k, v in scores.items():
        print(f"    {k:32s} | AUROC={v['auroc']:.4f} (eqG={v['eq_gene_auroc']:.4f}) | AUPRC={v['auprc']:.4f} (eqG={v['eq_gene_auprc']:.4f})", flush=True)

    refs = ["ProteinMPNN_ctx_LLR", "ThermoMPNN_neg_ddG", "SaProt_LLR", "ESM2_LLR", "AF2_neg_pLDDT"]
    if "Actual_JENNIE" in models:
        refs.insert(0, "Actual_JENNIE")

    tests, tests_ap, tests_eq, tests_eqp = {}, {}, {}, {}
    if sub["gene"].nunique() >= 8:
        for m1 in ("Shipped_SignFold_Full", "Shipped_SignFold_Site", "Shipped_SignFold_Full_NoGnomAD"):
            for m2 in refs:
                if m1 != "Shipped_SignFold_Full" and m2 not in ("Actual_JENNIE", "ProteinMPNN_ctx_LLR", "ESM2_LLR"):
                    continue
                t = paired_gene_cluster_bootstrap_auc_diff(y, models[m1], models[m2], g, n_boot=3000, seed=42)
                t_ap = paired_gene_cluster_bootstrap_metric_diff(y, models[m1], models[m2], g, metric="auprc", equal_gene_weight=False, n_boot=1500, seed=43)
                t_eq = paired_gene_cluster_bootstrap_metric_diff(y, models[m1], models[m2], g, metric="auroc", equal_gene_weight=True, n_boot=3000, seed=44)
                t_eqp = paired_gene_cluster_bootstrap_metric_diff(y, models[m1], models[m2], g, metric="auprc", equal_gene_weight=True, n_boot=1500, seed=45)
                tests[f"{m1}_vs_{m2}"] = t
                tests_ap[f"{m1}_vs_{m2}"] = t_ap
                tests_eq[f"{m1}_vs_{m2}"] = t_eq
                tests_eqp[f"{m1}_vs_{m2}"] = t_eqp
                if m1 == "Shipped_SignFold_Full" or m2 == "Actual_JENNIE":
                    print(
                        f"    {m1:30s} vs {m2:20s} | dAUC={t['delta']:+.4f} (p={t['p_value']:.4f}) | "
                        f"eqG_dAUC={t_eq['delta']:+.4f} (p={t_eq['p_value']:.4f}) | dAP={t_ap['delta']:+.4f} (p={t_ap['p_value']:.4f})",
                        flush=True,
                    )

    return {
        "n_variants": int(len(sub)),
        "n_gof": int(y.sum()),
        "n_genes": int(sub["gene"].nunique()),
        "scores": scores,
        "gene_cluster_tests": tests,
        "gene_cluster_auprc_tests": tests_ap,
        "equal_gene_auroc_tests": tests_eq,
        "equal_gene_auprc_tests": tests_eqp,
    }


def eval_fresh_within_gene(sub: pd.DataFrame, title: str, min_k: int = 1) -> Dict[str, Any]:
    y = sub["y_dir"].to_numpy(dtype=int)
    g = sub["gene"].to_numpy()
    models = {
        "ProteinMPNN_ctx_LLR": sub["mpnn_ctx_llr"].to_numpy(dtype=np.float64),
        "ThermoMPNN_neg_ddG": -sub["ddg_pred"].to_numpy(dtype=np.float64),
        "SaProt_LLR": sub["saprot_llr"].to_numpy(dtype=np.float64),
        "ESM2_LLR": sub["esm2_wt_llr"].to_numpy(dtype=np.float64),
        "AF2_neg_pLDDT": -sub["plddt"].to_numpy(dtype=np.float64),
        "Shipped_SignFold_WithinGene": sub["ship_wg"].to_numpy(dtype=np.float64),
        "Shipped_SignFold_Site": sub["ship_site"].to_numpy(dtype=np.float64),
    }
    if "jennie_dir" in sub.columns and sub["jennie_dir"].notna().all():
        models["Actual_JENNIE"] = sub["jennie_dir"].to_numpy(dtype=np.float64)

    wgs = {}
    print(f"\n  [FRESH WITHIN-GENE: {title}] (min_k={min_k})", flush=True)
    for k, s in models.items():
        ev = evaluate_within_gene_bidirectional(y, s, g, min_per_class=min_k)
        wgs[k] = {
            "n_genes": ev["n_bidir_genes"],
            "mean": ev["mean_per_gene_auroc"],
            "weighted": ev["weighted_per_gene_auroc"],
            "demeaned": ev["within_gene_demeaned_auroc"],
        }
        print(f"    {k:30s} | nG={ev['n_bidir_genes']:3d} | mean={ev['mean_per_gene_auroc']:.4f} | dm={ev['within_gene_demeaned_auroc']:.4f}", flush=True)

    refs = ["ProteinMPNN_ctx_LLR", "ThermoMPNN_neg_ddG", "SaProt_LLR", "ESM2_LLR", "AF2_neg_pLDDT"]
    if "Actual_JENNIE" in models:
        refs.insert(0, "Actual_JENNIE")
    tests = {}
    for ref in refs:
        for cname, ckey in [("Ship_WG", "Shipped_SignFold_WithinGene"), ("Ship_Site", "Shipped_SignFold_Site")]:
            t = paired_within_gene_comparison(y, models[ckey], models[ref], g, min_per_class=min_k, n_boot=3000, seed=42)
            tests[f"{cname}_vs_{ref}"] = t
            print(f"    {cname:10s} vs {ref:20s} | nG={t['n_genes']:3d} | delta={t['delta_mean']:+.4f} [{t['ci_low']:+.4f},{t['ci_high']:+.4f}] wilc_p={t['wilcoxon_p']:.4f} | dm={t['demeaned_delta']:+.4f} (p={t['demeaned_p']:.4f})", flush=True)
    return {"within_gene_scores": wgs, "paired_gene_tests": tests}


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[signfold v4.0 step 2] validating exact final shipped model on fresh 3-domain benchmark ({device})", flush=True)

    pred = SignFoldPredictor(artifact_dir=ARTIFACT_DIR, thermompnn_dir="/content/ThermoMPNN", cache_dir=FRESH / "pred_cache")

    up_raw = pd.read_parquet(INP / "fresh_uniprot_mutagenesis_clean.parquet")
    up_unseen = up_raw[~up_raw["in_any_prev_gene"]].copy().reset_index(drop=True)
    civic_raw = pd.read_parquet(INP / "fresh_civic_functional.parquet")
    pg_man = pd.read_parquet(INP / "fresh_proteingym_manifest.parquet")

    # resolve uniprot ids for civic & canonical sequences for all fresh proteins
    pairs_req = (
        [(str(g), str(u)) for g, u in zip(up_unseen["gene"], up_unseen["uniprot_id"])]
        + [(str(g), "") for g in civic_raw["gene"].unique()]
        + [(str(g), str(u)) for g, u in zip(pg_man["gene"], pg_man["uniprot_acc"])]
    )
    g2u, u2seq = fetch_sequences_and_uniprot_ids(pairs_req, FRESH / "fresh_sequences.json")
    civic_raw["uniprot_id"] = civic_raw["gene"].map(g2u)
    civic = civic_raw[civic_raw["uniprot_id"].notna()].copy().reset_index(drop=True)
    # verify ref_aa matches canonical sequence in civic
    civic = civic[[
        1 <= int(p) <= len(u2seq.get(u, "")) and u2seq[u][int(p) - 1] == r
        for u, p, r in zip(civic["uniprot_id"], civic["pos"], civic["ref_aa"])
    ]].reset_index(drop=True)

    dms = download_fresh_proteingym_assays(pg_man, u2seq)

    all_fresh_uids = sorted(
        set(up_unseen["uniprot_id"].astype(str))
        | set(civic["uniprot_id"].astype(str))
        | set(dms["uniprot_id"].astype(str))
    )
    print(f"  total fresh unique proteins across 3 domains: {len(all_fresh_uids)}", flush=True)

    pdb_map, phys_map = download_pdbs_and_uniprot_phys(all_fresh_uids)
    uids_with_pdb = sorted(pdb_map.keys())

    extract_3d_and_uniprot(uids_with_pdb, pdb_map, phys_map)
    extract_pesto(uids_with_pdb, pdb_map, device)
    extract_thermompnn_mpnn(uids_with_pdb, pdb_map, device)
    extract_saprot(uids_with_pdb, pdb_map, device)
    emb_map = extract_esm2_full(uids_with_pdb, u2seq, device)

    # build deterministic stratified dms subset for actual jennie (<=400/assay covering extremes + mid)
    dms_j_parts = []
    rng = np.random.default_rng(42)
    for assay, grp in dms[dms["uniprot_id"].isin(pdb_map)].groupby("assay", sort=True):
        if len(grp) <= 450:
            dms_j_parts.append(grp)
        else:
            q_hi, q_lo = float(np.percentile(grp["dms_score"], 90)), float(np.percentile(grp["dms_score"], 15))
            hi = grp[grp["dms_score"] >= q_hi]
            lo = grp[grp["dms_score"] <= q_lo]
            mid = grp[(grp["dms_score"] < q_hi) & (grp["dms_score"] > q_lo)]
            s_hi = hi.sample(min(150, len(hi)), random_state=42)
            s_lo = lo.sample(min(150, len(lo)), random_state=42)
            s_mid = mid.sample(min(100, len(mid)), random_state=42)
            dms_j_parts.append(pd.concat([s_hi, s_lo, s_mid], ignore_index=True))
    dms_j_sub = pd.concat(dms_j_parts, ignore_index=True)

    # score ALL fresh uniprot + civic + stratified dms variants with actual jennie (glof_clf.pkl)
    j_input = pd.concat([
        up_unseen[up_unseen["uniprot_id"].isin(pdb_map)][["uniprot_id", "ref_aa", "pos", "alt_aa"]],
        civic[civic["uniprot_id"].isin(pdb_map)][["uniprot_id", "ref_aa", "pos", "alt_aa"]],
        dms_j_sub[["uniprot_id", "ref_aa", "pos", "alt_aa"]],
    ], ignore_index=True)
    j_scores = score_actual_jennie_fresh(j_input, u2seq, FEAT / "fresh_actual_jennie.parquet", device)
    j_cols = ["uniprot_id", "ref_aa", "pos", "alt_aa", "jennie_path", "jennie_dir", "jennie_p_neu", "jennie_p_lof", "jennie_p_gof"]

    # score all 3 fresh cohorts with the EXACT FINAL SHIPPED SignFoldPredictor
    up_scored = score_cohort_from_extracted_modalities(up_unseen, pred, u2seq, emb_map, "Shipped Fresh UniProt")
    up_scored = up_scored.merge(j_scores[j_cols], on=["uniprot_id", "ref_aa", "pos", "alt_aa"], how="left")

    civic_scored = score_cohort_from_extracted_modalities(civic, pred, u2seq, emb_map, "Shipped Fresh CIViC")
    civic_scored = civic_scored.merge(j_scores[j_cols], on=["uniprot_id", "ref_aa", "pos", "alt_aa"], how="left")

    dms_scored = score_cohort_from_extracted_modalities(dms, pred, u2seq, emb_map, "Shipped Fresh DMS")
    dms_scored = dms_scored.merge(j_scores[j_cols], on=["uniprot_id", "ref_aa", "pos", "alt_aa"], how="left")

    up_scored.to_parquet(OUT / "v4_fresh_preds_uniprot_mutagen.parquet", index=False)
    civic_scored.to_parquet(OUT / "v4_fresh_preds_civic.parquet", index=False)
    dms_scored.to_parquet(OUT / "v4_fresh_preds_dms.parquet", index=False)

    # =========================================================================
    # FULL STATISTICAL + CALIBRATION AUDIT ON ALL 3 FRESH DOMAINS
    # =========================================================================
    fresh_audit: Dict[str, Any] = {"shipped_version": pred.version}

    # Domain 1: UniProtKB Experimental Mutagenesis (Strictly Unseen Genes!)
    print("\n=== [FRESH DOMAIN 1] UNIPROTKB EXPERIMENTAL MUTAGENESIS (100% UNSEEN GENES) ===", flush=True)
    up_na = up_scored[up_scored["is_non_artifact"]].copy()
    fresh_audit["fresh_uniprot_mutagenesis"] = {
        "strictly_unseen_all": eval_fresh_direction(up_scored, "UniProt Mutagenesis Unseen (all pos)"),
        "strictly_unseen_le1020": eval_fresh_direction(up_scored[up_scored["pos"] <= 1020], "UniProt Mutagenesis Unseen (pos<=1020)"),
        "strictly_unseen_non_ala_non_phos": eval_fresh_direction(up_na, "UniProt Mutagenesis Unseen (non-Ala, non-PhosMim)"),
        "strictly_unseen_non_ala_non_phos_le1020": eval_fresh_direction(up_na[up_na["pos"] <= 1020], "UniProt Mutagenesis Unseen (non-Ala/PhosMim, pos<=1020)"),
        "within_gene_unseen_all": eval_fresh_within_gene(up_scored, "UniProt Unseen Bidirectional (all)", min_k=1),
        "within_gene_unseen_ge2": eval_fresh_within_gene(up_scored, "UniProt Unseen Bidirectional (>=2/class)", min_k=2),
        "within_gene_unseen_non_artifact": eval_fresh_within_gene(up_na, "UniProt Unseen Bidirectional (non-Ala/PhosMim)", min_k=1),
    }

    # Out-of-sample calibration & selective precision verification on brand-new UniProt genes!
    def _cal_audit(df_c: pd.DataFrame, lbl: str) -> Dict[str, Any]:
        yc = df_c["y_dir"].to_numpy(dtype=int)
        pc = df_c["ship_full"].to_numpy(dtype=np.float64)
        gc = df_c["gene"].to_numpy()
        bins = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.65, 1.01]
        rb = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (pc >= lo) & (pc < hi)
            if m.any():
                rb.append({
                    "bin": f"[{lo:.2f}, {min(hi, 1.0):.2f})",
                    "n_variants": int(m.sum()), "n_genes": int(len(np.unique(gc[m]))),
                    "mean_pred": round(float(pc[m].mean()), 4), "empirical_gof_rate": round(float(yc[m].mean()), 4),
                })
        out_c = {
            "cohort": lbl,
            "n_variants": int(len(yc)), "n_gof": int(yc.sum()), "n_genes": int(len(np.unique(gc))),
            "base_gof_rate": round(float(yc.mean()), 4), "mean_pred_p": round(float(pc.mean()), 4),
            "ece_10bin": round(float(expected_calibration_error(yc, pc, n_bins=10)), 4),
            "brier": round(float(brier_score_loss(yc, pc)), 4),
            "reliability_bins": rb,
            "v3_0_mondrian_singletons": {k: v.evaluate(yc, pc) for k, v in sorted(pred.calibrators.items())},
            "v3_1_selective_precision": {k: v.evaluate(yc, pc) for k, v in sorted(pred.selective_calibrators.items())},
        }
        m10 = out_c["v3_0_mondrian_singletons"]["alpha_0.10"]
        s10 = out_c["v3_1_selective_precision"]["alpha_0.10"]
        print(
            f"  [FRESH CAL {lbl}] ECE={out_c['ece_10bin']:.4f} Brier={out_c['brier']:.4f} | "
            f"v3.0 Mondrian@0.10 GOF_PPV={m10['gof_precision_called']} LOF_PPV={m10['lof_precision_called']} | "
            f"v3.1 Selective@0.10 LOF_PPV={s10['lof_precision_called']} (n={s10['n_called_lof']}, rec={s10['lof_recall_called']}) GOF_called={s10['n_called_gof']}",
            flush=True,
        )
        return out_c

    fresh_audit["fresh_uniprot_calibration"] = {
        "all_unseen": _cal_audit(up_scored, "Fresh UniProt Unseen (all)"),
        "non_artifact_unseen": _cal_audit(up_na, "Fresh UniProt Unseen (non-Ala/PhosMim)"),
    }

    # Domain 2: CIViC Live Clinical Oncology Functional Evidence
    print("\n=== [FRESH DOMAIN 2] CIVIC LIVE CLINICAL ONCOLOGY FUNCTIONAL ===", flush=True)
    civic_nov = civic_scored[~civic_scored["in_any_prev_var"]].copy()
    fresh_audit["fresh_civic_oncology"] = {
        "novel_zero_overlap": eval_fresh_direction(civic_nov, "CIViC Novel Clinical Functional (0 overlap)"),
        "all_civic": eval_fresh_direction(civic_scored, "CIViC All Clinical Functional"),
        "calibration_novel": _cal_audit(civic_nov, "CIViC Novel Clinical Functional"),
    }

    # Domain 3: 14 Untouched ProteinGym Human Functional DMS Assays
    print("\n=== [FRESH DOMAIN 3] 14 UNTOUCHED PROTEINGYM HUMAN FUNCTIONAL DMS ASSAYS ===", flush=True)
    dms_rep = {}
    for assay, grp in dms_scored.groupby("assay", sort=True):
        gene = str(grp["gene"].iloc[0])
        uns_all = not bool(grp["in_any_prev_gene"].iloc[0])
        sc = grp["dms_score"].to_numpy(dtype=np.float64)
        q_hi, q_lo = float(np.percentile(sc, 90)), float(np.percentile(sc, 15))
        m_hi, m_lo = sc >= q_hi, sc <= q_lo
        me = m_hi | m_lo
        ye = m_hi[me].astype(int)
        yp = (1 - grp["dms_bin"].to_numpy(dtype=int)).astype(int)

        # full-assay metrics (all variants) + jennie-matched paired metrics
        j_ok = grp["jennie_dir"].notna().to_numpy()
        me_j = me & j_ok
        ye_j = m_hi[me_j].astype(int)

        entry = {
            "gene": gene,
            "unseen_in_all_prev": uns_all,
            "n_total": int(len(grp)),
            "n_jennie_matched": int(j_ok.sum()),
            "dir_all_variants": {
                "SignFold3.1_WG": round(safe_auc(ye, grp["ship_wg"].to_numpy()[me]), 4),
                "SignFold3.1_Site": round(safe_auc(ye, grp["ship_site"].to_numpy()[me]), 4),
                "ProteinMPNN": round(safe_auc(ye, grp["mpnn_ctx_llr"].to_numpy()[me]), 4),
                "ThermoMPNN": round(safe_auc(ye, -grp["ddg_pred"].to_numpy()[me]), 4),
                "SaProt": round(safe_auc(ye, grp["saprot_llr"].to_numpy()[me]), 4),
                "ESM2_LLR": round(safe_auc(ye, grp["esm2_wt_llr"].to_numpy()[me]), 4),
                "AF2_neg_pLDDT": round(safe_auc(ye, -grp["plddt"].to_numpy()[me]), 4),
            },
            "dir_jennie_matched": {
                "SignFold3.1_WG": round(safe_auc(ye_j, grp["ship_wg"].to_numpy()[me_j]), 4) if me_j.sum() > 5 else float("nan"),
                "Actual_JENNIE": round(safe_auc(ye_j, grp["jennie_dir"].to_numpy()[me_j]), 4) if me_j.sum() > 5 else float("nan"),
                "ProteinMPNN": round(safe_auc(ye_j, grp["mpnn_ctx_llr"].to_numpy()[me_j]), 4) if me_j.sum() > 5 else float("nan"),
            },
            "path_all_variants": {
                "SignFold3.1_Path": round(safe_auc(yp, grp["ship_path"].to_numpy()), 4),
                "ProteinMPNN": round(safe_auc(yp, -grp["mpnn_ctx_llr"].to_numpy()), 4),
                "SaProt": round(safe_auc(yp, -grp["saprot_llr"].to_numpy()), 4),
                "ESM2_LLR": round(safe_auc(yp, -grp["esm2_wt_llr"].to_numpy()), 4),
                "spearman_sf3_path": round(float(spearmanr(-grp["ship_path"].to_numpy(), sc).statistic), 4),
                "spearman_saprot": round(float(spearmanr(grp["saprot_llr"].to_numpy(), sc).statistic), 4),
            },
            "path_jennie_matched": {
                "SignFold3.1_Path": round(safe_auc(yp[j_ok], grp["ship_path"].to_numpy()[j_ok]), 4) if j_ok.sum() > 10 else float("nan"),
                "Actual_JENNIE": round(safe_auc(yp[j_ok], grp["jennie_path"].to_numpy()[j_ok]), 4) if j_ok.sum() > 10 else float("nan"),
            },
        }
        dms_rep[assay] = entry
        print(
            f"  {gene:8s} [{'UNSEEN' if uns_all else 'inPrev'}] {assay:32s} | "
            f"DIR: SF3={entry['dir_all_variants']['SignFold3.1_WG']:.3f} MPNN={entry['dir_all_variants']['ProteinMPNN']:.3f} "
            f"SaP={entry['dir_all_variants']['SaProt']:.3f} (JEN_m={entry['dir_jennie_matched']['Actual_JENNIE']:.3f} vs SF3_m={entry['dir_jennie_matched']['SignFold3.1_WG']:.3f}) | "
            f"PATH: SF3={entry['path_all_variants']['SignFold3.1_Path']:.3f} SaP={entry['path_all_variants']['SaProt']:.3f}",
            flush=True,
        )

    # Explicit paired wet-lab CARD11 GOF-hit vs LOF-hit direct direction test!
    card_gof = dms_scored[dms_scored["assay"] == "CAR11_HUMAN_Meitlis_2020_gof"].copy()
    card_lof = dms_scored[dms_scored["assay"] == "CAR11_HUMAN_Meitlis_2020_lof"].copy()
    if len(card_gof) and len(card_lof):
        m_c = card_gof.merge(
            card_lof[["ref_aa", "pos", "alt_aa", "dms_score", "dms_bin"]],
            on=["ref_aa", "pos", "alt_aa"], suffixes=("_gof", "_lof"),
        )
        # variants explicitly flagged as functional GOF hits (dms_bin_gof == 0 or top 10% gof score) vs LOF hits
        # check sign convention of Meitlis_2020_gof and Meitlis_2020_lof via correlation with dms_bin!
        r_g = float(np.corrcoef(m_c["dms_score_gof"], m_c["dms_bin_gof"])[0, 1])
        r_l = float(np.corrcoef(m_c["dms_score_lof"], m_c["dms_bin_lof"])[0, 1])
        # in ProteinGym, dms_bin == 1 means functional/high-fitness (or active), dms_bin == 0 means impaired/low-fitness;
        # in Meitlis_2020_gof, GOF variants show HIGH enrichment in the GOF screen while preserving function in the LOF screen;
        # LOF variants fail the LOF screen (dms_bin_lof == 0) while not activating the GOF screen!
        q90_gof = float(np.percentile(m_c["dms_score_gof"], 90))
        q10_lof = float(np.percentile(m_c["dms_score_lof"], 10))
        is_gof_hit = (m_c["dms_score_gof"] >= q90_gof) & (m_c["dms_bin_lof"] == 1)
        is_lof_hit = (m_c["dms_score_lof"] <= q10_lof) & (m_c["dms_score_gof"] < q90_gof)
        csub = m_c[is_gof_hit | is_lof_hit].copy()
        yc = is_gof_hit[is_gof_hit | is_lof_hit].to_numpy(dtype=int)
        card_res = {
            "n_overlap_variants": int(len(m_c)),
            "n_explicit_gof_hits": int(yc.sum()),
            "n_explicit_lof_hits": int((yc == 0).sum()),
            "corr_gof_score_bin": round(r_g, 4),
            "corr_lof_score_bin": round(r_l, 4),
            "auroc": {
                "SignFold3.1_WG": round(safe_auc(yc, csub["ship_wg"].to_numpy()), 4),
                "SignFold3.1_Site": round(safe_auc(yc, csub["ship_site"].to_numpy()), 4),
                "ProteinMPNN": round(safe_auc(yc, csub["mpnn_ctx_llr"].to_numpy()), 4),
                "ThermoMPNN": round(safe_auc(yc, -csub["ddg_pred"].to_numpy()), 4),
                "SaProt": round(safe_auc(yc, csub["saprot_llr"].to_numpy()), 4),
                "ESM2_LLR": round(safe_auc(yc, csub["esm2_wt_llr"].to_numpy()), 4),
                "AF2_neg_pLDDT": round(safe_auc(yc, -csub["plddt"].to_numpy()), 4),
            },
        }
        cj = csub["jennie_dir"].notna().to_numpy()
        if cj.sum() > 20 and len(np.unique(yc[cj])) == 2:
            card_res["auroc_jennie_matched"] = {
                "n": int(cj.sum()),
                "SignFold3.1_WG": round(safe_auc(yc[cj], csub["ship_wg"].to_numpy()[cj]), 4),
                "Actual_JENNIE": round(safe_auc(yc[cj], csub["jennie_dir"].to_numpy()[cj]), 4),
                "ProteinMPNN": round(safe_auc(yc[cj], csub["mpnn_ctx_llr"].to_numpy()[cj]), 4),
            }
        fresh_audit["fresh_card11_paired_gof_vs_lof"] = card_res
        print(f"\n  [EXPLICIT PAIRED WET-LAB CARD11 GOF vs LOF] n={len(csub)} (GOF={int(yc.sum())}, LOF={int((yc==0).sum())}) | {card_res['auroc']}", flush=True)

    fresh_audit["fresh_proteingym_dms"] = dms_rep
    (OUT / "v4_fresh_independent_audit.json").write_text(json.dumps(fresh_audit, indent=2))
    print(f"\nDONE v4_02! saved {OUT / 'v4_fresh_independent_audit.json'}", flush=True)


if __name__ == "__main__":
    main()
