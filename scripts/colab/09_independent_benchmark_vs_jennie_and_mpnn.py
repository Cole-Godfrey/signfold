"""strictly independent head-to-head benchmark of frozen signfold v2.1 vs actual
published jennie (victormaricato/glof-lof-gof-classifier) and zero-shot proteinmpnn,
using gene-level statistical testing throughout.

runs on colab L4 gpu in ~12-15 minutes with zero retraining or peeking:
  1. external clinical gerasimavicius hgmd direction:
     - 152 unseen genes completely absent from all 2,809 glof genes (all & pos<=1022)
     - within-gene bidirectional separation on strictly non-glof variants (~54 genes),
       all bidirectional genes (~76), high-count (>=3, >=5), and unseen bidir genes
  2. external clinical gerasimavicius hgmd four-class unseen-gene pathogenicity:
     - 148 unseen genes (all unseen pathogenic + up to 15 random neutral per gene)
  3. independent experimental wet-lab proteingym v1.3 human dms assays:
     - 3 completely unseen human genes (SCN5A, CYP2C9, VKORC1) + 5 additional human
       genes (GCK, PTEN, MAPK1, SRC, KCNE1)

every model difference is tested at the gene level (gene-clustered paired bootstrap
with B=5,000 whole-gene draws and paired two-sided wilcoxon signed-rank across genes).
"""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
import time
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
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
from signfold.graph_features import (
    K_NEIGHBORS,
    assemble_protein_node_matrix,
    extract_knn_subgraph,
)
from signfold.metrics import (
    evaluate_within_gene_bidirectional,
    paired_gene_cluster_bootstrap_auc_diff,
    paired_within_gene_comparison,
    safe_auc,
    safe_auprc,
)
from signfold.predictor import SignFoldPredictor

WORK = Path("/content/indep_bench")
PDB_DIR = WORK / "af2_pdb"
DMS_DIR = WORK / "dms"
OUT_DIR = WORK / "results"
for d in [WORK, PDB_DIR, DMS_DIR, OUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def download_file(url: str, dest: Path, timeout: int = 180) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    for attempt in range(4):
        try:
            with requests.get(url, stream=True, timeout=timeout) as r:
                if r.status_code == 404:
                    return False
                r.raise_for_status()
                tmp = dest.with_suffix(dest.suffix + ".tmp")
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 18):
                        if chunk:
                            f.write(chunk)
                tmp.replace(dest)
                return True
        except Exception as exc:
            if attempt == 3:
                print(f"  warn download failed {url}: {exc}", flush=True)
            time.sleep(2 ** attempt)
    return False


def fetch_uniprot_sequences(uids: List[str]) -> Dict[str, str]:
    cache_p = WORK / "uniprot_seqs.json"
    seqs: Dict[str, str] = json.loads(cache_p.read_text()) if cache_p.exists() else {}
    missing = sorted({u for u in uids if u and u not in seqs})
    for i in range(0, len(missing), 60):
        chunk = missing[i:i + 60]
        q = "(" + " OR ".join(f"accession:{u}" for u in chunk) + ")"
        for attempt in range(4):
            try:
                r = requests.get(
                    "https://rest.uniprot.org/uniprotkb/search",
                    params={"query": q, "format": "tsv", "fields": "accession,sequence", "size": 500},
                    timeout=90,
                )
                if r.status_code == 200:
                    for line in r.text.strip().split("\n")[1:]:
                        parts = line.split("\t")
                        if len(parts) >= 2:
                            seqs[parts[0].strip()] = parts[1].strip()
                    break
                time.sleep(2 ** attempt)
            except Exception:
                time.sleep(2 ** attempt)
    cache_p.write_text(json.dumps(seqs))
    return seqs


def fetch_af2_pdbs(uids: List[str]) -> Dict[str, Path]:
    import threading
    tls = threading.local()

    def get_sess():
        if not hasattr(tls, "s"):
            s = requests.Session()
            s.headers.update({"User-Agent": "SignFoldIndependentBench/0.1"})
            tls.s = s
        return tls.s

    def fetch_one(uid: str) -> Tuple[str, Optional[Path]]:
        for ver in ("v6", "v4"):
            p = PDB_DIR / f"AF-{uid}-F1-model_{ver}.pdb"
            if p.exists() and p.stat().st_size > 500:
                return uid, p
        sess = get_sess()
        for ver in ("v6", "v4"):
            p = PDB_DIR / f"AF-{uid}-F1-model_{ver}.pdb"
            url = f"https://alphafold.ebi.ac.uk/files/AF-{uid}-F1-model_{ver}.pdb"
            for attempt in range(5):
                try:
                    r = sess.get(url, timeout=45)
                    if r.status_code == 200 and len(r.text) > 500 and "\nATOM " in r.text:
                        p.write_text(r.text)
                        return uid, p
                    if r.status_code == 404:
                        break
                    if r.status_code == 429 or r.status_code >= 500:
                        time.sleep(min(20.0, 1.5 * (2 ** attempt)))
                        continue
                    break
                except Exception:
                    time.sleep(1.5 * (attempt + 1))
        return uid, None

    found: Dict[str, Path] = {}
    uniq = sorted(set(uids))
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(fetch_one, u): u for u in uniq}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="AF2 PDB"):
            u, p = fut.result()
            if p is not None:
                found[u] = p
    return found


def assemble_independent_tables() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, str], Dict[str, Path]]:
    """download and align gerasimavicius hgmd (direction + unseen pathogenicity) and proteingym dms."""
    print("[1/5] assembling independent datasets (strictly checked against full 2,809-gene GLOF)...", flush=True)
    glof_p = WORK / "glof_dataset.parquet"
    download_file("https://huggingface.co/datasets/victormaricato/glof/resolve/main/glof_dataset.parquet", glof_p)
    glof_full = pd.read_parquet(glof_p)
    glof_genes = set(glof_full["GENE_SYMBOL"].dropna().unique())
    glof_vars = set(
        glof_full["GENE_SYMBOL"].astype(str) + ":" + glof_full["PROTEIN_REF"].astype(str)
        + glof_full["AA_POSITION"].astype(str) + glof_full["PROTEIN_ALT"].astype(str)
    )

    base = "https://raw.githubusercontent.com/victormaricato/jennie-paper/main/results"
    vl_p = WORK / "hgmd_variant_level.parquet"
    fc_p = WORK / "hgmd_four_class.parquet"
    download_file(f"{base}/01_alphamissense_Gerasimavicius_HGMD_variant_level.parquet", vl_p)
    download_file(f"{base}/01_alphamissense_Gerasimavicius_HGMD_four_class.parquet", fc_p)

    hgmd_dir = pd.read_parquet(vl_p)
    hgmd_fc = pd.read_parquet(fc_p)

    # parse amino acid substitutions
    def parse_table(df: pd.DataFrame) -> pd.DataFrame:
        refs, poss, alts = [], [], []
        for v in df["Uniprot_variant"].astype(str):
            m = re.match(r"^([A-Z])(\d+)([A-Z])$", v.strip())
            if m and m.group(1) in AA_TO_IDX and m.group(3) in AA_TO_IDX and m.group(1) != m.group(3):
                refs.append(m.group(1))
                poss.append(int(m.group(2)))
                alts.append(m.group(3))
            else:
                refs.append("")
                poss.append(-1)
                alts.append("")
        out = df.copy()
        out["uniprot_id"] = out["Uniprot_id"].astype(str)
        out["gene"] = out["Gene"].astype(str)
        out["ref_aa"] = refs
        out["pos"] = poss
        out["alt_aa"] = alts
        out = out[out["pos"] > 0].reset_index(drop=True)
        out["in_glof_gene"] = out["gene"].isin(glof_genes)
        out["vkey"] = out["gene"] + ":" + out["ref_aa"] + out["pos"].astype(str) + out["alt_aa"]
        out["in_glof_var"] = out["vkey"].isin(glof_vars)
        return out

    hgmd_dir = parse_table(hgmd_dir)
    hgmd_dir["y_dir"] = (hgmd_dir["LABEL"] == "GOF").astype(np.int32)

    # unseen-gene pathogenicity table from four-class hgmd: ALL unseen pathogenic + up to 15 random neutral per unseen gene
    fc_uns = parse_table(hgmd_fc[~hgmd_fc["Gene"].isin(glof_genes)].copy())
    fc_path = fc_uns[fc_uns["LABEL"] != "NEUTRAL"].copy()
    fc_neu = fc_uns[fc_uns["LABEL"] == "NEUTRAL"].copy()
    rng = np.random.default_rng(42)
    neu_parts = []
    for g, grp in fc_neu.groupby("gene", sort=True):
        if len(grp) <= 15:
            neu_parts.append(grp)
        else:
            sel = rng.choice(len(grp), size=15, replace=False)
            neu_parts.append(grp.iloc[sel])
    hgmd_path = pd.concat([fc_path] + neu_parts, ignore_index=True)
    hgmd_path["y_path"] = (hgmd_path["LABEL"] != "NEUTRAL").astype(np.int32)

    # proteingym v1.3 human dms assays (3 completely unseen genes: SCN5A, CYP2C9, VKORC1 + 5 others)
    dms_specs = {
        "SCN5A_HUMAN_Glazer_2019.csv": ("SCN5A", "Q14524", False),
        "CP2C9_HUMAN_Amorosi_2021_activity.csv": ("CYP2C9", "P11712", False),
        "VKOR1_HUMAN_Chiasson_2020_activity.csv": ("VKORC1", "Q9BQB6", False),
        "HXK4_HUMAN_Gersing_2022_activity.csv": ("GCK", "P35557", True),
        "PTEN_HUMAN_Mighell_2018.csv": ("PTEN", "P60484", True),
        "MK01_HUMAN_Brenan_2016.csv": ("MAPK1", "P28482", True),
        "SRC_HUMAN_Ahler_2019.csv": ("SRC", "P12931", True),
        "KCNE1_HUMAN_Muhammad_2023_function.csv": ("KCNE1", "P15382", True),
    }
    missing_dms = [fn for fn in dms_specs if not (DMS_DIR / fn).exists()]
    if missing_dms:
        zip_p = WORK / "DMS_ProteinGym_substitutions.zip"
        download_file("https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_ProteinGym_substitutions.zip", zip_p, timeout=300)
        if zip_p.exists():
            with zipfile.ZipFile(zip_p, "r") as zf:
                for member in zf.namelist():
                    bn = os.path.basename(member)
                    if bn in dms_specs:
                        with zf.open(member) as src, open(DMS_DIR / bn, "wb") as dst:
                            dst.write(src.read())
            zip_p.unlink(missing_ok=True)

    dms_rows = []
    for fn, (gene, uid, in_glof) in dms_specs.items():
        fp = DMS_DIR / fn
        if not fp.exists():
            print(f"  warn missing dms {fn}", flush=True)
            continue
        df = pd.read_csv(fp)
        parsed = []
        for mut, sc, sb in zip(df["mutant"], df["DMS_score"], df["DMS_score_bin"]):
            if ":" in str(mut):
                continue
            m = re.match(r"^([A-Z])(\d+)([A-Z])$", str(mut).strip())
            if m and m.group(1) in AA_TO_IDX and m.group(3) in AA_TO_IDX and m.group(1) != m.group(3):
                parsed.append((m.group(1), int(m.group(2)), m.group(3), float(sc), int(sb)))
        adf = pd.DataFrame(parsed, columns=["ref_aa", "pos", "alt_aa", "dms_score", "dms_bin"])
        adf["assay"] = fp.stem
        adf["gene"] = gene
        adf["uniprot_id"] = uid
        adf["in_glof_gene"] = in_glof
        # keep all rows if <= 1400, else keep 100% of extreme top 10% & bottom 15% (capped at 500 each) + 400 middle
        if len(adf) > 1400:
            q_hi = float(np.percentile(adf["dms_score"], 90))
            q_lo = float(np.percentile(adf["dms_score"], 15))
            hi = adf[adf["dms_score"] >= q_hi]
            lo = adf[adf["dms_score"] <= q_lo]
            mid = adf[(adf["dms_score"] < q_hi) & (adf["dms_score"] > q_lo)]
            if len(hi) > 500:
                hi = hi.iloc[rng.choice(len(hi), 500, replace=False)]
            if len(lo) > 500:
                lo = lo.iloc[rng.choice(len(lo), 500, replace=False)]
            if len(mid) > 400:
                mid = mid.iloc[rng.choice(len(mid), 400, replace=False)]
            adf = pd.concat([hi, lo, mid], ignore_index=True)
        dms_rows.append(adf)
    dms_df = pd.concat(dms_rows, ignore_index=True) if dms_rows else pd.DataFrame()

    # fetch uniprot sequences + alphafold2 pdbs for all unique proteins
    all_uids = sorted(set(hgmd_dir["uniprot_id"]) | set(hgmd_path["uniprot_id"]) | set(dms_df["uniprot_id"]))
    print(f"  fetching uniprot sequences & AF2 PDBs for {len(all_uids)} unique independent proteins...", flush=True)
    seqs = fetch_uniprot_sequences(all_uids)
    pdbs = fetch_af2_pdbs(all_uids)

    def filter_aligned(df: pd.DataFrame, name: str) -> pd.DataFrame:
        ok = []
        for u, r, p in zip(df["uniprot_id"], df["ref_aa"], df["pos"]):
            s = seqs.get(u, "")
            ok.append(bool(u in pdbs and 1 <= int(p) <= len(s) and s[int(p) - 1] == r))
        out = df[ok].reset_index(drop=True)
        print(f"  aligned {name:12s}: {len(out):,} / {len(df):,} variants across {out['gene'].nunique()} genes", flush=True)
        return out

    hgmd_dir = filter_aligned(hgmd_dir, "hgmd_dir")
    hgmd_path = filter_aligned(hgmd_path, "hgmd_path")
    dms_df = filter_aligned(dms_df, "dms")
    return hgmd_dir, hgmd_path, dms_df, seqs, pdbs


@torch.inference_mode()
def extract_actual_jennie_embeddings(
    variants_df: pd.DataFrame,
    seqs: Dict[str, str],
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    """exact feature extraction from victormaricato/glof-lof-gof-classifier README.

    mean-pooled final-layer ESM-2 650M embeddings of full-length wild-type and mutant
    sequences with truncation=True, max_length=1022, concatenated to 2,560 dims.
    """
    from transformers import AutoModel, AutoTokenizer

    esm_name = "facebook/esm2_t33_650M_UR50D"
    tok = AutoTokenizer.from_pretrained(esm_name)
    model = AutoModel.from_pretrained(esm_name, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32).to(device).eval()

    def embed_batch(seq_list: List[str]) -> np.ndarray:
        enc = tok(seq_list, return_tensors="pt", padding=True, truncation=True, max_length=1022)
        attn = enc["attention_mask"].to(device)
        enc = {k: v.to(device) for k, v in enc.items()}
        h = model(**enc).last_hidden_state.float()  # [B, L, 1280]
        # exact per-sequence mean over non-pad tokens (matches single-seq .mean(1)!)
        mask = attn.unsqueeze(-1).float()
        pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return pooled.cpu().numpy().astype(np.float32)

    # 1. wild-type embeddings once per unique protein
    uniq_uids = sorted(variants_df["uniprot_id"].unique())
    wt_embs: Dict[str, np.ndarray] = {}
    for s in tqdm(range(0, len(uniq_uids), batch_size), desc="JENNIE WT ESM2"):
        bu = uniq_uids[s:s + batch_size]
        em = embed_batch([seqs[u] for u in bu])
        for u, vec in zip(bu, em):
            wt_embs[u] = vec

    # 2. mutant embeddings for every unique (uid, ref, pos, alt); reuse WT directly when pos > 1020 (truncated!)
    # note: with BOS token, tokenizer(max_length=1022) covers sequence indices 0..1019 (1-based pos 1..1020)
    keys = list(zip(variants_df["uniprot_id"], variants_df["pos"].astype(int), variants_df["alt_aa"]))
    uniq_muts = sorted(set(keys))
    mut_embs: Dict[Tuple[str, int, str], np.ndarray] = {}
    to_run = []
    for u, p, a in uniq_muts:
        if p > 1020:
            # identical truncated token sequence as WT!
            mut_embs[(u, p, a)] = wt_embs[u]
        else:
            to_run.append((u, p, a))

    # sort by truncated sequence length for minimal padding overhead
    to_run.sort(key=lambda x: min(len(seqs[x[0]]), 1022))
    for s in tqdm(range(0, len(to_run), batch_size), desc="JENNIE MUT ESM2"):
        chunk = to_run[s:s + batch_size]
        mseqs = [seqs[u][:p - 1] + a + seqs[u][p:] for u, p, a in chunk]
        em = embed_batch(mseqs)
        for k, vec in zip(chunk, em):
            mut_embs[k] = vec

    X = np.empty((len(variants_df), 2560), dtype=np.float32)
    for i, (u, p, a) in enumerate(keys):
        X[i, :1280] = wt_embs[u]
        X[i, 1280:] = mut_embs[(u, p, a)]

    del model
    torch.cuda.empty_cache()
    return X


def score_actual_jennie_in_isolated_env(X_2560: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """load official victormaricato/glof-lof-gof-classifier/glof_clf.pkl in matching numpy 1.26.4 + sklearn 1.6.1 env."""
    print("  downloading & running official victormaricato/glof-lof-gof-classifier (glof_clf.pkl)...", flush=True)
    x_path = WORK / "jennie_X_2560.npy"
    out_path = WORK / "jennie_probs.npy"
    np.save(x_path, X_2560)

    pkl_path = WORK / "glof_clf.pkl"
    download_file("https://huggingface.co/victormaricato/glof-lof-gof-classifier/resolve/main/glof_clf.pkl", pkl_path)

    # try direct load first, fallback to isolated venv with exact numpy==1.26.4 scikit-learn==1.6.1
    helper = WORK / "run_jennie_clf.py"
    helper.write_text(f"""
import joblib, numpy as np
X = np.load("{x_path}")
clf = joblib.load("{pkl_path}")
print("loaded glof_clf:", type(clf).__name__, "classes_:", clf.classes_, flush=True)
probs = clf.predict_proba(X).astype(np.float64)
np.save("{out_path}", probs)
""")

    res = subprocess.run([sys.executable, str(helper)], capture_output=True, text=True)
    if res.returncode != 0:
        print("  direct unpickle hit numpy/sklearn version mismatch; creating exact numpy==1.26.4 sklearn==1.6.1 venv...", flush=True)
        venv_dir = WORK / "jennie_venv"
        if not (venv_dir / "bin" / "python").exists():
            subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)
            subprocess.run(
                [str(venv_dir / "bin" / "pip"), "install", "-q", "numpy==1.26.4", "scikit-learn==1.6.1", "joblib"],
                check=True,
            )
        res2 = subprocess.run([str(venv_dir / "bin" / "python"), str(helper)], capture_output=True, text=True)
        if res2.returncode != 0:
            raise RuntimeError(f"jennie clf failed: {res2.stderr}")
        print(" ", res2.stdout.strip(), flush=True)
    else:
        print(" ", res.stdout.strip(), flush=True)

    probs = np.load(out_path)  # columns: [NEUTRAL, LOF, GOF]
    p_neu, p_lof, p_gof = probs[:, 0], probs[:, 1], probs[:, 2]
    p_path = 1.0 - p_neu
    p_dir = np.where((p_lof + p_gof) > 0, p_gof / np.maximum(p_lof + p_gof, 1e-12), 0.5)
    return p_path, p_dir, probs


@torch.inference_mode()
def score_signfold_and_biophysics_batched(
    all_vars: pd.DataFrame,
    seqs: Dict[str, str],
    pdbs: Dict[str, Path],
    artifact_dir: Path,
    device: torch.device,
) -> pd.DataFrame:
    """run frozen signfold v2.1 + zero-shot proteinmpnn/thermompnn/esm2/plddt grouped by protein (fast!)."""
    print("[3/5] running frozen SignFold v2.1 + ProteinMPNN + ThermoMPNN + ESM-2 (grouped by protein)...", flush=True)
    predictor = SignFoldPredictor(artifact_dir=artifact_dir, thermompnn_dir="/content/ThermoMPNN", device=str(device))
    predictor._ensure_foundation_models()

    from protein_mpnn_utils import alt_parse_PDB, cat_neighbors_nodes, gather_nodes, tied_featurize
    from transfer_model import ALPHABET

    pm = predictor._thermo_model.prot_mpnn
    mpnn_map = {a: i for i, a in enumerate(ALPHABET[:20])}

    out_cols = {
        "sf_path": np.full(len(all_vars), np.nan),
        "sf_wg": np.full(len(all_vars), np.nan),
        "sf_site": np.full(len(all_vars), np.nan),
        "sf_full": np.full(len(all_vars), np.nan),
        "sf_gp": np.full(len(all_vars), np.nan),
        "mpnn_ctx_llr": np.full(len(all_vars), np.nan),
        "mpnn_bb_llr": np.full(len(all_vars), np.nan),
        "ddg_pred": np.full(len(all_vars), np.nan),
        "plddt": np.full(len(all_vars), np.nan),
        "rsa": np.full(len(all_vars), np.nan),
        "esm2_wt_llr": np.full(len(all_vars), np.nan),
        "zs_3d_struct": np.full(len(all_vars), np.nan),
    }

    norm_keys = [
        "plddt", "plddt_grad", "rsa", "rsa_shell8_mean", "cn8", "cn12", "cn8_long",
        "hse_ratio", "dir_occlusion", "depth_to_surface", "dist_centroid_norm", "pocket_concavity",
        "gnm_msf_slow", "gnm_hinge_strain", "gnm_prs_eff", "gnm_prs_sens",
        "graph_clustering", "graph_closeness", "graph_betweenness", "graph_pagerank", "graph_long_range_ratio",
    ]

    grouped = list(all_vars.groupby("uniprot_id", sort=True))
    for uid, grp in tqdm(grouped, desc="SignFold+Biophys"):
        pdb_file = pdbs[uid]
        sequence = seqs[uid]
        L_seq = len(sequence)

        # 1. 3d geometry + gnm + contact graph ONCE per protein
        try:
            d3d = extract_protein_3d_features(pdb_file)
        except Exception:
            continue
        for k in norm_keys:
            z, pct = within_protein_normalize(d3d[k])
            d3d[f"{k}_z"] = z
            d3d[f"{k}_pct"] = pct
        r_map = {int(r): i for i, r in enumerate(d3d["resnums"])}

        # 2. thermompnn + masked-self proteinmpnn ONCE per protein
        try:
            pdb_dict = alt_parse_PDB(str(pdb_file), "A")[0]
            L_pdb = len(pdb_dict["seq"])
            tf_out = tied_featurize([pdb_dict], device, None, None, None, None, None, None, ca_only=False)
            X, S, mask, _, chain_M, chain_enc = tf_out[0], tf_out[1], tf_out[2], tf_out[3], tf_out[4], tf_out[5]
            residue_idx = tf_out[12]

            all_hid, mpnn_emb_s, _ = pm(X, S, mask, chain_M, residue_idx, chain_enc, None)
            mpnn_hid = torch.cat(all_hid[:predictor._thermo_model.num_final_layers], dim=-1)
            lin_all = torch.cat([mpnn_hid[0], mpnn_emb_s[0]], dim=-1)
            if predictor._thermo_model.lightattn:
                x_in = lin_all.unsqueeze(-1)
                o = predictor._thermo_model.light_attention.dropout(predictor._thermo_model.light_attention.feature_convolution(x_in))
                att = predictor._thermo_model.light_attention.attention_convolution(x_in)
                lin_all = (o * predictor._thermo_model.light_attention.softmax(att)).squeeze(-1)
            raw_ddg = predictor._thermo_model.ddg_out(predictor._thermo_model.both_out(lin_all).unsqueeze(-1)).squeeze(-1)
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
            mpnn_node_emb = h_V_enc[0].float().cpu().numpy()
        except Exception:
            continue

        wt_i_arr = np.clip([mpnn_map.get(a, 0) for a in pdb_dict["seq"]], 0, 19)
        ddg_site_mean = np.array([np.delete(ddg_mat[i], wt_i_arr[i]).mean() for i in range(L_pdb)], dtype=np.float32)
        ddg_site_std = np.array([np.delete(ddg_mat[i], wt_i_arr[i]).std() for i in range(L_pdb)], dtype=np.float32)
        ddg_site_max = np.array([np.delete(ddg_mat[i], wt_i_arr[i]).max() for i in range(L_pdb)], dtype=np.float32)
        ddg_site_min = np.array([np.delete(ddg_mat[i], wt_i_arr[i]).min() for i in range(L_pdb)], dtype=np.float32)
        ddg_site_fd = np.array([(np.delete(ddg_mat[i], wt_i_arr[i]) > 1.0).mean() for i in range(L_pdb)], dtype=np.float32)
        ddg_site_fs = np.array([(np.delete(ddg_mat[i], wt_i_arr[i]) < -0.5).mean() for i in range(L_pdb)], dtype=np.float32)

        p_bb = np.exp(logp_bb - np.logaddexp.reduce(logp_bb, axis=1, keepdims=True))
        p_ctx = np.exp(logp_ctx - np.logaddexp.reduce(logp_ctx, axis=1, keepdims=True))
        bb_ent = -(p_bb * np.log(np.clip(p_bb, 1e-12, 1.0))).sum(axis=1).astype(np.float32)
        ctx_ent = -(p_ctx * np.log(np.clip(p_ctx, 1e-12, 1.0))).sum(axis=1).astype(np.float32)
        bb_wt_lp = logp_bb[np.arange(L_pdb), wt_i_arr].astype(np.float32)
        ctx_wt_lp = logp_ctx[np.arange(L_pdb), wt_i_arr].astype(np.float32)

        ddg_shell8 = ddg_site_mean.copy()
        tree_ca = cKDTree(d3d["CA"])
        for i, js in enumerate(tree_ca.query_ball_tree(tree_ca, r=8.0)):
            other = [j for j in js if j != i and j < L_pdb]
            if other and i < L_pdb:
                ddg_shell8[i] = float(ddg_site_mean[other].mean())

        dsm_z, dsm_pct = within_protein_normalize(ddg_site_mean)
        ds8_z, ds8_pct = within_protein_normalize(ddg_shell8)
        bbe_z, bbe_pct = within_protein_normalize(bb_ent)
        ctxe_z, ctxe_pct = within_protein_normalize(ctx_ent)
        all_ddg = ddg_mat.ravel()
        p_med = float(np.median(all_ddg))
        q75, q25 = np.percentile(all_ddg, [75, 25])
        p_sc = max((q75 - q25) / 1.349, float(np.std(all_ddg)), 0.1)
        ctx_llr_flat = (logp_ctx - ctx_wt_lp[:, None]).ravel()
        ctx_llr_med = float(np.median(ctx_llr_flat))
        ctx_llr_std = max(float(np.std(ctx_llr_flat)), 0.1)

        dstab = {
            "resnums": d3d["resnums"][:L_pdb],
            "mpnn_emb": mpnn_node_emb,
            "ddg_site_mean": ddg_site_mean,
            "ddg_site_frac_destab": ddg_site_fd,
            "bb_entropy": bb_ent,
            "ctx_entropy": ctx_ent,
        }
        r3, ca3, cb3, frames3, node_feats3 = assemble_protein_node_matrix(d3d, dstab)
        tree_cb3 = cKDTree(cb3)
        ca_map = {int(r): xyz for r, xyz in zip(d3d["resnums"], d3d["CA"])}

        # 3. full-length tiled WT ESM-2 ONCE per protein
        tiles = [sequence[s:min(L_seq, s + 512)] for s in range(0, L_seq, 512)]
        h_chunks, en_chunks, sm_chunks = [], [], []
        for t_seq in tiles:
            te = predictor._esm_tok([t_seq], return_tensors="pt", add_special_tokens=True)
            te = {k: v.to(device) for k, v in te.items()}
            to = predictor._esm_model(**te, output_hidden_states=True)
            Lt = len(t_seq)
            h_chunks.append(to.hidden_states[-1][0, 1:1 + Lt].float())
            lp_t = F.log_softmax(to.logits[0, 1:1 + Lt].index_select(-1, predictor._esm_aa_ids).float(), dim=-1)
            pt_t = torch.exp(lp_t)
            wt_t = torch.tensor([AA_TO_IDX.get(a, 0) for a in t_seq], device=device)
            wl_t = lp_t[torch.arange(Lt, device=device), wt_t]
            en_chunks.append(-(pt_t * lp_t).sum(dim=-1))
            sm_chunks.append(((lp_t.sum(dim=-1) - wl_t) / 19.0) - wl_t)
        h_full = torch.cat(h_chunks, dim=0)
        h_prot_mean = h_full.mean(dim=0).cpu().numpy()
        h_prot_std = h_full.std(dim=0).cpu().numpy()
        prot_esm_ent = float(torch.cat(en_chunks, dim=0).mean().item())
        prot_esm_llr = float(torch.cat(sm_chunks, dim=0).mean().item())

        gene_feat = {
            "protein_len": float(L_seq),
            "prot_len": float(L_seq),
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
            "prot_esm2_ent_mean": prot_esm_ent,
            "prot_esm2_llr_mean": prot_esm_llr,
        }

        # 4. group variants by snapped 512-aa ESM-2 window for fast batched AlloPerturb-3D
        win_groups: Dict[int, List[int]] = {}
        for row_i in grp.index:
            pos = int(all_vars.at[row_i, "pos"])
            if pos not in r_map or r_map[pos] >= L_pdb:
                continue
            w0 = 0 if L_seq <= 512 else max(0, min(L_seq - 512, int(round((pos - 1 - 256) / 256) * 256)))
            win_groups.setdefault(w0, []).append(row_i)

        sub_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        for w0, r_indices in win_groups.items():
            w1 = min(L_seq, w0 + 512)
            wt_sub = sequence[w0:w1]
            Lw = len(wt_sub)

            enc_w = predictor._esm_tok([wt_sub], return_tensors="pt", add_special_tokens=True)
            enc_w = {k: v.to(device) for k, v in enc_w.items()}
            out_w = predictor._esm_model(**enc_w, output_hidden_states=True)
            h_wt = out_w.hidden_states[-1][0, 1:1 + Lw].float()
            lp_wt = F.log_softmax(out_w.logits[0, 1:1 + Lw].index_select(-1, predictor._esm_aa_ids).float(), dim=-1)
            p_wt = torch.exp(lp_wt)

            wt_ids_w = torch.tensor([AA_TO_IDX.get(a, 0) for a in wt_sub], device=device)
            wt_lp_self = lp_wt[torch.arange(Lw, device=device), wt_ids_w]
            site_mean_llr_all = ((lp_wt.sum(dim=-1) - wt_lp_self) / 19.0) - wt_lp_self
            ent_wt = -(p_wt * lp_wt).sum(dim=-1)
            all_llr_mat = lp_wt - wt_lp_self.unsqueeze(-1)
            win_llr_med = float(all_llr_mat.median().item())
            win_llr_std = max(float(all_llr_mat.std().item()), 0.1)
            sm_np = site_mean_llr_all.cpu().numpy()
            en_np = ent_wt.cpu().numpy()
            sm_z, sm_pct = within_protein_normalize(sm_np)
            en_z, en_pct = within_protein_normalize(en_np)

            coords = np.full((Lw, 3), np.nan, dtype=np.float32)
            for k in range(Lw):
                if (w0 + k + 1) in ca_map:
                    coords[k] = ca_map[w0 + k + 1]
            vc = torch.tensor(~np.isnan(coords[:, 0]), device=device)
            ct = torch.tensor(np.nan_to_num(coords), device=device)
            dmat = torch.where(vc.unsqueeze(0) & vc.unsqueeze(1), torch.cdist(ct, ct), torch.full((Lw, Lw), 1e6, device=device))

            # batch mutant forward passes inside window (16 at a time on L4!)
            for bs in range(0, len(r_indices), 16):
                batch_rows = r_indices[bs:bs + 16]
                mut_seqs = []
                lp_is = []
                for ri in batch_rows:
                    pos = int(all_vars.at[ri, "pos"])
                    alt_aa = str(all_vars.at[ri, "alt_aa"])
                    lp_i = pos - 1 - w0
                    lp_is.append(lp_i)
                    mut_seqs.append(wt_sub[:lp_i] + alt_aa + wt_sub[lp_i + 1:])

                enc_m = predictor._esm_tok(mut_seqs, return_tensors="pt", padding=True, add_special_tokens=True)
                enc_m = {k: v.to(device) for k, v in enc_m.items()}
                out_m = predictor._esm_model(**enc_m, output_hidden_states=True)
                h_mut_b = out_m.hidden_states[-1][:, 1:1 + Lw].float()
                lp_mut_b = F.log_softmax(out_m.logits[:, 1:1 + Lw].index_select(-1, predictor._esm_aa_ids).float(), dim=-1)

                for bi, ri in enumerate(batch_rows):
                    pos = int(all_vars.at[ri, "pos"])
                    ref_aa = str(all_vars.at[ri, "ref_aa"])
                    alt_aa = str(all_vars.at[ri, "alt_aa"])
                    ridx = r_map[pos]
                    lp_i = lp_is[bi]

                    h_mut = h_mut_b[bi]
                    lp_mut = lp_mut_b[bi]
                    dh = h_mut - h_wt
                    dh_norms = torch.linalg.norm(dh, dim=-1)
                    kl_vec = (p_wt * (lp_wt - lp_mut)).sum(dim=-1).clamp(min=0.0)

                    d_row = dmat[lp_i]
                    s_sep = (torch.arange(Lw, device=device) - lp_i).abs()

                    def smean(t, m):
                        return float(t[m].mean().item()) if bool(m.any().item()) else 0.0

                    def smax(t, m):
                        return float(t[m].max().item()) if bool(m.any().item()) else 0.0

                    m_sl = (s_sep >= 1) & (s_sep <= 5)
                    m_3d8 = (d_row < 8.0) & (s_sep > 5)
                    m_3d10 = (d_row < 10.0) & (s_sep >= 1)
                    m_3d16 = (d_row >= 8.0) & (d_row < 16.0) & (s_sep >= 1)
                    m_dist = (d_row >= 16.0) & (d_row < 1e5)

                    dh_site_norm = float(dh_norms[lp_i].item())
                    dh_seq_local = smean(dh_norms, m_sl)
                    dh_3d8 = smean(dh_norms, m_3d8)
                    dh_distal = smean(dh_norms, m_dist)
                    kl_seq_local = smean(kl_vec, m_sl)
                    kl_distal = smean(kl_vec, m_dist)
                    dh_3d_vec = (dh[m_3d10].mean(dim=0) if bool(m_3d10.any().item()) else dh[lp_i]).cpu().numpy()

                    site_feat: Dict[str, float] = {}
                    for k, arr in d3d.items():
                        if isinstance(arr, np.ndarray) and arr.ndim == 1 and len(arr) == len(d3d["resnums"]) and np.issubdtype(arr.dtype, np.number):
                            site_feat[k] = float(arr[ridx])
                    aa_f = compute_aa_substitution_features(ref_aa, alt_aa)
                    site_feat.update(aa_f)

                    rsa_v, cn8_v = site_feat["rsa"], site_feat["cn8"]
                    site_feat["inter_steric_clash"] = aa_f["aa_vol_delta"] * cn8_v
                    site_feat["inter_core_to_polar"] = float(rsa_v < 0.15) * max(0.0, -aa_f["aa_hydro_delta"])
                    site_feat["inter_core_charge_gain"] = float(rsa_v < 0.15) * aa_f["aa_charge_gain"]
                    site_feat["inter_surface_charge_rev"] = float(rsa_v > 0.25) * aa_f["aa_charge_reversal"]
                    site_feat["inter_pro_in_helix"] = aa_f["aa_to_pro"] * site_feat["is_helix"]
                    site_feat["inter_gly_in_helix"] = aa_f["aa_to_gly"] * site_feat["is_helix"]
                    site_feat["inter_surf_cys_change"] = float(rsa_v > 0.20) * (aa_f["aa_to_cys"] + aa_f["aa_from_cys"])
                    site_feat["inter_hinge_charge_change"] = site_feat["gnm_hinge_strain_pct"] * aa_f["aa_charge_abs_delta"]
                    site_feat["inter_pocket_vol_change"] = site_feat["pocket_concavity_pct"] * aa_f["aa_vol_abs_delta"]

                    ai_m, ri_m = mpnn_map[alt_aa], mpnn_map[ref_aa]
                    ddg_v = float(ddg_mat[ridx, ai_m])
                    bb_llr = float(logp_bb[ridx, ai_m] - logp_bb[ridx, ri_m])
                    ctx_llr = float(logp_ctx[ridx, ai_m] - logp_ctx[ridx, ri_m])

                    site_feat.update({
                        "ddg_pred": ddg_v,
                        "ddg_abs": abs(ddg_v),
                        "ddg_is_destab": float(ddg_v > 1.0),
                        "ddg_is_mild": float(abs(ddg_v) <= 0.75),
                        "ddg_rel_site": ddg_v - float(ddg_site_mean[ridx]),
                        "ddg_rank_site": float((ddg_mat[ridx] < ddg_v).mean()),
                        "ddg_z_prot": float(np.clip((ddg_v - p_med) / p_sc, -6.0, 6.0)),
                        "mpnn_bb_llr": bb_llr,
                        "mpnn_ctx_llr": ctx_llr,
                        "mpnn_ctx_llr_z_prot": float(np.clip((ctx_llr - ctx_llr_med) / ctx_llr_std, -6.0, 6.0)),
                        "mpnn_bb_alt_prob": float(np.exp(logp_bb[ridx, ai_m])),
                        "mpnn_ctx_alt_prob": float(np.exp(logp_ctx[ridx, ai_m])),
                        "mpnn_ctx_minus_bb_llr": ctx_llr - bb_llr,
                        "ddg_site_mean": float(ddg_site_mean[ridx]),
                        "ddg_site_std": float(ddg_site_std[ridx]),
                        "ddg_site_max": float(ddg_site_max[ridx]),
                        "ddg_site_min": float(ddg_site_min[ridx]),
                        "ddg_site_frac_destab": float(ddg_site_fd[ridx]),
                        "ddg_site_frac_stab": float(ddg_site_fs[ridx]),
                        "ddg_shell8_mean": float(ddg_shell8[ridx]),
                        "ddg_site_mean_z": float(dsm_z[ridx]),
                        "ddg_site_mean_pct": float(dsm_pct[ridx]),
                        "ddg_shell8_z": float(ds8_z[ridx]),
                        "ddg_shell8_pct": float(ds8_pct[ridx]),
                        "bb_wt_logp": float(bb_wt_lp[ridx]),
                        "bb_entropy": float(bb_ent[ridx]),
                        "bb_ent_z": float(bbe_z[ridx]),
                        "bb_ent_pct": float(bbe_pct[ridx]),
                        "ctx_wt_logp": float(ctx_wt_lp[ridx]),
                        "ctx_entropy": float(ctx_ent[ridx]),
                        "ctx_ent_z": float(ctxe_z[ridx]),
                        "ctx_ent_pct": float(ctxe_pct[ridx]),
                    })

                    ri_e, ai_e = AA_TO_IDX[ref_aa], AA_TO_IDX[alt_aa]
                    wt_llr = float((lp_wt[lp_i, ai_e] - lp_wt[lp_i, ri_e]).item())
                    mut_ctx_llr = float((lp_mut[lp_i, ai_e] - lp_mut[lp_i, ri_e]).item())
                    wt_rank = float((lp_wt[lp_i] > lp_wt[lp_i, ri_e]).sum().item() + 1)
                    alt_rank = float((lp_wt[lp_i] > lp_wt[lp_i, ai_e]).sum().item() + 1)
                    evol_sh8 = smean(site_mean_llr_all, (d_row < 8.0) & (s_sep >= 1))

                    site_feat.update({
                        "esm2_wt_llr": wt_llr,
                        "esm2_mut_ctx_llr": mut_ctx_llr,
                        "esm2_llr_asym": mut_ctx_llr - wt_llr,
                        "esm2_wt_logp": float(lp_wt[lp_i, ri_e].item()),
                        "esm2_alt_logp": float(lp_wt[lp_i, ai_e].item()),
                        "esm2_wt_prob": float(p_wt[lp_i, ri_e].item()),
                        "esm2_alt_prob": float(p_wt[lp_i, ai_e].item()),
                        "esm2_top1_prob": float(p_wt[lp_i].max().item()),
                        "esm2_wt_rank": wt_rank,
                        "esm2_alt_rank": alt_rank,
                        "esm2_is_wt_consensus": float(wt_rank == 1.0),
                        "esm2_to_consensus": float(alt_rank == 1.0),
                        "esm2_entropy": float(en_np[lp_i]),
                        "esm2_ent_z": float(en_z[lp_i]),
                        "esm2_ent_pct": float(en_pct[lp_i]),
                        "esm2_site_mean_llr": float(sm_np[lp_i]),
                        "esm2_site_mean_z": float(sm_z[lp_i]),
                        "esm2_site_mean_pct": float(sm_pct[lp_i]),
                        "esm2_llr_rel_site": wt_llr - float(sm_np[lp_i]),
                        "esm2_llr_z_prot": float(np.clip((wt_llr - win_llr_med) / win_llr_std, -6.0, 6.0)),
                        "esm2_evol_shell8_mean": evol_sh8,
                        "esm2_ent_shell8_mean": smean(ent_wt, (d_row < 8.0) & (s_sep >= 1)),
                        "esm2_evol_site_minus_shell": float(sm_np[lp_i]) - evol_sh8,
                        "allo_dh_site_norm": dh_site_norm,
                        "allo_dh_site_rel": dh_site_norm / max(float(torch.linalg.norm(h_wt[lp_i]).item()), 1e-6),
                        "allo_site_cos": float(F.cosine_similarity(h_wt[lp_i].unsqueeze(0), h_mut[lp_i].unsqueeze(0)).item()),
                        "allo_dh_seq_local": dh_seq_local,
                        "allo_dh_3d8": dh_3d8,
                        "allo_dh_3d8_max": smax(dh_norms, m_3d8),
                        "allo_dh_3d16": smean(dh_norms, m_3d16),
                        "allo_dh_distal": dh_distal,
                        "allo_dh_distal_max": smax(dh_norms, m_dist),
                        "allo_dh_win_mean": float(dh_norms.mean().item()),
                        "allo_prop_3d8_vs_site": dh_3d8 / (dh_site_norm + 1e-6),
                        "allo_prop_distal_vs_site": dh_distal / (dh_site_norm + 1e-6),
                        "allo_prop_3d8_vs_seq": dh_3d8 / (dh_seq_local + 1e-6),
                        "allo_prop_distal_vs_seq": dh_distal / (dh_seq_local + 1e-6),
                        "allo_kl_site": float(kl_vec[lp_i].item()),
                        "allo_kl_seq_local": kl_seq_local,
                        "allo_kl_3d8": smean(kl_vec, m_3d8),
                        "allo_kl_3d16": smean(kl_vec, m_3d16),
                        "allo_kl_distal": kl_distal,
                        "allo_kl_total_other": float((kl_vec.sum() - kl_vec[lp_i]).item()),
                        "allo_kl_distal_ratio": kl_distal / (kl_seq_local + 1e-6),
                    })

                    ev_v = -wt_llr
                    ev_vz = -site_feat["esm2_llr_z_prot"]
                    ev_sz = -site_feat["esm2_site_mean_z"]
                    ddg_z = site_feat["ddg_z_prot"]
                    mild = float(np.exp(-0.5 * (max(ddg_v, 0.0) / 1.2) ** 2))
                    zs3 = (
                        0.30 * site_feat["mpnn_ctx_llr_z_prot"]
                        - 0.25 * ddg_z
                        - 0.25 * site_feat["plddt_z"]
                        + 0.10 * site_feat["rsa_z"]
                        - 0.10 * site_feat["cn8_z"]
                        + 0.10 * site_feat["bb_ent_z"]
                    )
                    site_feat.update({
                        "biophys_gof_index_zs": (
                            0.25 * site_feat["mpnn_ctx_llr_z_prot"]
                            - 0.20 * ddg_z
                            - 0.15 * site_feat["ddg_site_mean_z"]
                            - 0.20 * site_feat["plddt_z"]
                            + 0.10 * site_feat["rsa_z"]
                            + 0.10 * site_feat["esm2_llr_z_prot"]
                        ),
                        "biophys_struct_gof_index_zs": zs3,
                        "contrast_plddt_minus_shell8": site_feat["plddt"] - site_feat["plddt_shell8_mean"],
                        "contrast_rsa_minus_shell8": site_feat["rsa"] - site_feat["rsa_shell8_mean"],
                        "contrast_ddg_site_minus_shell8": site_feat["ddg_site_mean"] - site_feat["ddg_shell8_mean"],
                        "contrast_plddt_minus_w15": site_feat["plddt"] - site_feat["plddt_w15"],
                        "resid_evol_minus_ddg_z": ev_vz - ddg_z,
                        "resid_site_evol_minus_stab_z": ev_sz - site_feat["ddg_site_mean_z"],
                        "resid_evol_minus_mpnn_z": ev_vz - (-site_feat["mpnn_ctx_llr_z_prot"]),
                        "resid_evol_minus_burial_z": ev_sz - site_feat["cn8_z"],
                        "resid_evol_plus_rsa_z": ev_sz + site_feat["rsa_z"],
                        "resid_evol_minus_plddt_z": ev_sz - site_feat["plddt_z"],
                        "resid_evol_x_mild_ddg": ev_v * mild,
                        "resid_evol_over_ddg": ev_v / (max(ddg_v, 0.0) + 1.0),
                        "resid_allo_distal_minus_ddg": float(np.log1p(dh_distal)) - 0.5 * ddg_z,
                        "resid_kl_distal_minus_ddg": float(np.log1p(kl_distal * 100.0)) - 0.5 * ddg_z,
                        "resid_hinge_x_evol": site_feat["gnm_hinge_strain_pct"] * ev_v,
                        "resid_prs_x_mild_ddg": site_feat["gnm_prs_eff_pct"] * mild,
                        "resid_pocket_x_evol": site_feat["pocket_concavity_pct"] * ev_v,
                        "resid_betweenness_x_mild_ddg": site_feat["graph_betweenness_pct"] * mild,
                        "resid_surf_cys_x_evol": site_feat["inter_surf_cys_change"] * ev_v,
                        "resid_charge_rev_x_mild": site_feat["aa_charge_reversal"] * mild,
                    })

                    if ridx not in sub_cache:
                        sub_cache[ridx] = extract_knn_subgraph(ridx, r3, ca3, cb3, frames3, node_feats3, tree_cb3, k=K_NEIGHBORS)
                    nbr_n, nbr_e, nbr_m = sub_cache[ridx]

                    res = predictor.predict_from_precomputed_features(
                        site_feat_dict=site_feat,
                        gene_feat_dict=gene_feat,
                        h_wt_site=h_wt[lp_i].cpu().numpy(),
                        dh_site=dh[lp_i].cpu().numpy(),
                        dh_3d=dh_3d_vec,
                        h_prot_mean=h_prot_mean,
                        h_prot_std=h_prot_std,
                        nbr_nodes=nbr_n,
                        nbr_edges=nbr_e,
                        nbr_mask=nbr_m,
                        ref_aa=ref_aa,
                        pos=pos,
                        alt_aa=alt_aa,
                        gene=str(all_vars.at[ri, "gene"]),
                        uniprot_id=uid,
                    )

                    out_cols["sf_path"][ri] = res["p_pathogenic"]
                    out_cols["sf_wg"][ri] = res["p_gof_within_gene"]
                    out_cols["sf_site"][ri] = res["p_gof_site"]
                    out_cols["sf_full"][ri] = res["p_gof_full"]
                    out_cols["sf_gp"][ri] = res["p_gof_gene_prior"]
                    out_cols["mpnn_ctx_llr"][ri] = ctx_llr
                    out_cols["mpnn_bb_llr"][ri] = bb_llr
                    out_cols["ddg_pred"][ri] = ddg_v
                    out_cols["plddt"][ri] = site_feat["plddt"]
                    out_cols["rsa"][ri] = site_feat["rsa"]
                    out_cols["esm2_wt_llr"][ri] = wt_llr
                    out_cols["zs_3d_struct"][ri] = zs3

    res_df = all_vars.copy()
    for k, v in out_cols.items():
        res_df[k] = v
    return res_df


def run_gene_level_audit(hgmd_dir: pd.DataFrame, hgmd_path: pd.DataFrame, dms: pd.DataFrame) -> dict:
    """run strict gene-level statistical tests on all independent benchmarks."""
    print("\n[5/5] RUNNING STRICT GENE-LEVEL STATISTICAL AUDIT ON INDEPENDENT DATA", flush=True)
    report: Dict[str, dict] = {}

    # === BENCHMARK 1A: EXTERNAL CLINICAL HGMD DIRECTION ON STRICTLY UNSEEN GENES ===
    print("\n=== BENCHMARK 1A: EXTERNAL HGMD DIRECTION — STRICTLY UNSEEN GENES (NOT IN GLOF) ===", flush=True)
    b1a = {}
    for subset_name, mask_fn in [
        ("all_positions", lambda d: (~d["in_glof_gene"]) & d["sf_full"].notna()),
        ("pos_le_1020_untruncated_jennie", lambda d: (~d["in_glof_gene"]) & (d["pos"] <= 1020) & d["sf_full"].notna()),
    ]:
        sub = hgmd_dir[mask_fn(hgmd_dir)].copy()
        y = sub["y_dir"].to_numpy()
        g = sub["gene"].to_numpy()
        models = {
            "Actual_JENNIE": sub["jennie_dir"].to_numpy(),
            "ProteinMPNN_ctx_LLR": sub["mpnn_ctx_llr"].to_numpy(),
            "ThermoMPNN_neg_ddG": -sub["ddg_pred"].to_numpy(),
            "AF2_neg_pLDDT": -sub["plddt"].to_numpy(),
            "ESM2_LLR": sub["esm2_wt_llr"].to_numpy(),
            "AlphaMissense": sub["am_score"].to_numpy(),
            "ZeroShot_3DStruct_Index": sub["zs_3d_struct"].to_numpy(),
            "SignFold_WithinGene": sub["sf_wg"].to_numpy(),
            "SignFold_Site": sub["sf_site"].to_numpy(),
            "SignFold_Full": sub["sf_full"].to_numpy(),
        }
        scores_tbl = {k: {"auroc": round(safe_auc(y, s), 4), "auprc": round(safe_auprc(y, s), 4)} for k, s in models.items()}
        tests = {}
        pairs = [
            ("SignFold_Full", "Actual_JENNIE"),
            ("SignFold_Site", "Actual_JENNIE"),
            ("SignFold_WithinGene", "Actual_JENNIE"),
            ("SignFold_Full", "ProteinMPNN_ctx_LLR"),
            ("SignFold_Site", "ProteinMPNN_ctx_LLR"),
            ("SignFold_WithinGene", "ProteinMPNN_ctx_LLR"),
            ("SignFold_Full", "AF2_neg_pLDDT"),
            ("SignFold_Full", "AlphaMissense"),
            ("Actual_JENNIE", "ProteinMPNN_ctx_LLR"),
        ]
        print(f"\n  [{subset_name}] n_variants={len(sub)} (GOF={int(y.sum())}, LOF={int((y==0).sum())}), n_genes={sub['gene'].nunique()}", flush=True)
        for k, v in scores_tbl.items():
            print(f"    {k:26s} | AUROC={v['auroc']:.4f} | AUPRC={v['auprc']:.4f}", flush=True)
        print("  Gene-clustered paired bootstrap (B=5,000 whole-gene resamples):", flush=True)
        for m1, m2 in pairs:
            res = paired_gene_cluster_bootstrap_auc_diff(y, models[m1], models[m2], g, n_boot=5000, seed=42)
            tests[f"{m1}_vs_{m2}"] = res
            print(f"    {m1:20s} vs {m2:20s} | delta={res['delta']:+.4f} [{res['ci_low']:+.4f},{res['ci_high']:+.4f}] p={res['p_value']:.4f}", flush=True)
        b1a[subset_name] = {"n_variants": int(len(sub)), "n_gof": int(y.sum()), "n_genes": int(sub["gene"].nunique()), "scores": scores_tbl, "gene_cluster_tests": tests}
    report["hgmd_unseen_gene_direction"] = b1a

    # === BENCHMARK 1B: EXTERNAL CLINICAL HGMD WITHIN-GENE BIDIRECTIONAL SEPARATION ===
    print("\n=== BENCHMARK 1B: EXTERNAL HGMD WITHIN-GENE BIDIRECTIONAL SEPARATION ===", flush=True)
    b1b = {}
    for subset_name, mask_fn, min_k in [
        ("non_glof_variants_all_pos", lambda d: (~d["in_glof_var"]) & d["sf_full"].notna(), 1),
        ("non_glof_variants_pos_le_1020", lambda d: (~d["in_glof_var"]) & (d["pos"] <= 1020) & d["sf_full"].notna(), 1),
        ("all_hgmd_bidir_all_pos", lambda d: d["sf_full"].notna(), 1),
        ("all_hgmd_bidir_pos_le_1020", lambda d: (d["pos"] <= 1020) & d["sf_full"].notna(), 1),
        ("all_hgmd_bidir_ge3", lambda d: d["sf_full"].notna(), 3),
        ("unseen_genes_bidir", lambda d: (~d["in_glof_gene"]) & d["sf_full"].notna(), 1),
    ]:
        sub = hgmd_dir[mask_fn(hgmd_dir)].copy()
        y = sub["y_dir"].to_numpy()
        g = sub["gene"].to_numpy()
        models = {
            "Actual_JENNIE": sub["jennie_dir"].to_numpy(),
            "ProteinMPNN_ctx_LLR": sub["mpnn_ctx_llr"].to_numpy(),
            "ThermoMPNN_neg_ddG": -sub["ddg_pred"].to_numpy(),
            "AF2_neg_pLDDT": -sub["plddt"].to_numpy(),
            "ESM2_LLR": sub["esm2_wt_llr"].to_numpy(),
            "AlphaMissense": sub["am_score"].to_numpy(),
            "ZeroShot_3DStruct_Index": sub["zs_3d_struct"].to_numpy(),
            "SignFold_WithinGene": sub["sf_wg"].to_numpy(),
            "SignFold_Site": sub["sf_site"].to_numpy(),
            "SignFold_Full": sub["sf_full"].to_numpy(),
        }
        wg_tbl = {}
        print(f"\n  [{subset_name}] (min_k={min_k}):", flush=True)
        for k, s in models.items():
            ev = evaluate_within_gene_bidirectional(y, s, g, min_per_class=min_k)
            wg_tbl[k] = {
                "n_genes": ev["n_bidir_genes"],
                "mean_auroc": ev["mean_per_gene_auroc"],
                "weighted_auroc": ev["weighted_per_gene_auroc"],
                "demeaned_auroc": ev["within_gene_demeaned_auroc"],
                "wilcoxon_p_vs_0.5": ev["wilcoxon_p_vs_0.5"],
            }
            print(f"    {k:26s} | nG={ev['n_bidir_genes']:2d} | mean={ev['mean_per_gene_auroc']:.4f} | wtd={ev['weighted_per_gene_auroc']:.4f} | dm={ev['within_gene_demeaned_auroc']:.4f}", flush=True)
        tests = {}
        print("  Paired gene-level tests (Wilcoxon & gene bootstrap B=5,000):", flush=True)
        for m1, m2 in [
            ("SignFold_WithinGene", "Actual_JENNIE"),
            ("SignFold_Site", "Actual_JENNIE"),
            ("SignFold_Full", "Actual_JENNIE"),
            ("SignFold_WithinGene", "ProteinMPNN_ctx_LLR"),
            ("SignFold_Site", "ProteinMPNN_ctx_LLR"),
            ("SignFold_WithinGene", "AF2_neg_pLDDT"),
            ("SignFold_WithinGene", "AlphaMissense"),
            ("ProteinMPNN_ctx_LLR", "Actual_JENNIE"),
        ]:
            t = paired_within_gene_comparison(y, models[m1], models[m2], g, min_per_class=min_k, n_boot=5000, seed=42)
            tests[f"{m1}_vs_{m2}"] = t
            print(f"    {m1:20s} vs {m2:20s} | nG={t['n_genes']:2d} | delta={t['delta_mean']:+.4f} [{t['ci_low']:+.4f},{t['ci_high']:+.4f}] wilcoxon_p={t['wilcoxon_p']:.4f} | dm_delta={t['demeaned_delta']:+.4f} (p={t['demeaned_p']:.4f})", flush=True)
        b1b[subset_name] = {"within_gene_scores": wg_tbl, "paired_gene_tests": tests}
    report["hgmd_within_gene_bidirectional"] = b1b

    # === BENCHMARK 2: EXTERNAL HGMD FOUR-CLASS UNSEEN-GENE PATHOGENICITY ===
    print("\n=== BENCHMARK 2: EXTERNAL HGMD UNSEEN-GENE PATHOGENICITY (148 UNSEEN GENES) ===", flush=True)
    b2 = {}
    for subset_name, mask_fn in [
        ("all_positions", lambda d: d["sf_path"].notna()),
        ("pos_le_1020_untruncated_jennie", lambda d: (d["pos"] <= 1020) & d["sf_path"].notna()),
    ]:
        sub = hgmd_path[mask_fn(hgmd_path)].copy()
        y = sub["y_path"].to_numpy()
        g = sub["gene"].to_numpy()
        models = {
            "Actual_JENNIE_path": sub["jennie_path"].to_numpy(),
            "ProteinMPNN_neg_ctx_LLR": -sub["mpnn_ctx_llr"].to_numpy(),
            "ThermoMPNN_ddG": sub["ddg_pred"].to_numpy(),
            "ESM2_neg_LLR": -sub["esm2_wt_llr"].to_numpy(),
            "AlphaMissense": sub["am_score"].to_numpy(),
            "SignFold_Path": sub["sf_path"].to_numpy(),
        }
        scores_tbl = {k: {"auroc": round(safe_auc(y, s), 4), "auprc": round(safe_auprc(y, s), 4)} for k, s in models.items()}
        tests = {}
        print(f"\n  [{subset_name}] n_variants={len(sub)} (path={int(y.sum())}, neu={int((y==0).sum())}), n_genes={sub['gene'].nunique()}", flush=True)
        for k, v in scores_tbl.items():
            print(f"    {k:26s} | AUROC={v['auroc']:.4f} | AUPRC={v['auprc']:.4f}", flush=True)
        print("  Gene-clustered paired bootstrap (B=5,000):", flush=True)
        for m2 in ["Actual_JENNIE_path", "ProteinMPNN_neg_ctx_LLR", "ESM2_neg_LLR", "AlphaMissense"]:
            res = paired_gene_cluster_bootstrap_auc_diff(y, models["SignFold_Path"], models[m2], g, n_boot=5000, seed=42)
            tests[f"SignFold_Path_vs_{m2}"] = res
            print(f"    SignFold_Path        vs {m2:24s} | delta={res['delta']:+.4f} [{res['ci_low']:+.4f},{res['ci_high']:+.4f}] p={res['p_value']:.4f}", flush=True)
        b2[subset_name] = {"n_variants": int(len(sub)), "n_path": int(y.sum()), "n_genes": int(sub["gene"].nunique()), "scores": scores_tbl, "gene_cluster_tests": tests}
    report["hgmd_unseen_gene_pathogenicity"] = b2

    # === BENCHMARK 3: EXPERIMENTAL WET-LAB PROTEINGYM V1.3 DMS ===
    print("\n=== BENCHMARK 3: EXPERIMENTAL WET-LAB PROTEINGYM DMS (3 UNSEEN GENES + 5 OTHERS) ===", flush=True)
    b3 = {}
    for assay, grp in dms[dms["sf_wg"].notna()].groupby("assay", sort=True):
        gene = str(grp["gene"].iloc[0])
        in_glof = bool(grp["in_glof_gene"].iloc[0])
        sc = grp["dms_score"].to_numpy(dtype=np.float64)
        q_hi, q_lo = float(np.percentile(sc, 90)), float(np.percentile(sc, 15))
        if "HXK4" in assay:
            m_gof, m_lof = sc >= 1.20, sc <= 0.40
        else:
            m_gof, m_lof = sc >= q_hi, sc <= q_lo
        me = m_gof | m_lof
        ye = m_gof[me].astype(int)
        yp = (1 - grp["dms_bin"].to_numpy()).astype(int)
        entry = {
            "gene": gene,
            "unseen_in_glof": not in_glof,
            "n_scored": int(len(grp)),
            "n_gof": int(m_gof.sum()),
            "n_lof": int(m_lof.sum()),
            "dir_auroc": {
                "Actual_JENNIE": round(safe_auc(ye, grp["jennie_dir"].to_numpy()[me]), 4),
                "ProteinMPNN_ctx_LLR": round(safe_auc(ye, grp["mpnn_ctx_llr"].to_numpy()[me]), 4),
                "ThermoMPNN_neg_ddG": round(safe_auc(ye, -grp["ddg_pred"].to_numpy()[me]), 4),
                "AF2_neg_pLDDT": round(safe_auc(ye, -grp["plddt"].to_numpy()[me]), 4),
                "ESM2_LLR": round(safe_auc(ye, grp["esm2_wt_llr"].to_numpy()[me]), 4),
                "ZeroShot_3DStruct": round(safe_auc(ye, grp["zs_3d_struct"].to_numpy()[me]), 4),
                "SignFold_WithinGene": round(safe_auc(ye, grp["sf_wg"].to_numpy()[me]), 4),
                "SignFold_Site": round(safe_auc(ye, grp["sf_site"].to_numpy()[me]), 4),
                "SignFold_Full": round(safe_auc(ye, grp["sf_full"].to_numpy()[me]), 4),
            },
            "path_auroc": {
                "Actual_JENNIE": round(safe_auc(yp, grp["jennie_path"].to_numpy()), 4),
                "ProteinMPNN_neg_ctx": round(safe_auc(yp, -grp["mpnn_ctx_llr"].to_numpy()), 4),
                "ESM2_neg_LLR": round(safe_auc(yp, -grp["esm2_wt_llr"].to_numpy()), 4),
                "SignFold_Path": round(safe_auc(yp, grp["sf_path"].to_numpy()), 4),
            },
            "spearman_vs_dms_score": {
                "Actual_JENNIE_dir": round(float(spearmanr(sc, grp["jennie_dir"].to_numpy()).statistic), 4),
                "ProteinMPNN_ctx_LLR": round(float(spearmanr(sc, grp["mpnn_ctx_llr"].to_numpy()).statistic), 4),
                "SignFold_WithinGene": round(float(spearmanr(sc, grp["sf_wg"].to_numpy()).statistic), 4),
                "ESM2_LLR": round(float(spearmanr(sc, grp["esm2_wt_llr"].to_numpy()).statistic), 4),
            },
        }
        b3[assay] = entry
        tag = "UNSEEN" if not in_glof else "inGLOF"
        d = entry["dir_auroc"]
        p = entry["path_auroc"]
        print(
            f"  {gene:7s} [{tag}] (nG={entry['n_gof']:3d}, nL={entry['n_lof']:3d}) | "
            f"DIR: SF-WG={d['SignFold_WithinGene']:.3f}, JENNIE={d['Actual_JENNIE']:.3f}, MPNN={d['ProteinMPNN_ctx_LLR']:.3f}, ESM2={d['ESM2_LLR']:.3f} | "
            f"PATH: SF={p['SignFold_Path']:.3f}, JENNIE={p['Actual_JENNIE']:.3f}, MPNN={p['ProteinMPNN_neg_ctx']:.3f}, ESM2={p['ESM2_neg_LLR']:.3f}",
            flush=True,
        )
    report["proteingym_dms"] = b3
    return report


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[independent benchmark] running on {device}", flush=True)

    hgmd_dir, hgmd_path, dms_df, seqs, pdbs = assemble_independent_tables()

    # tag and concatenate into one unified scoring table so we compute each unique variant cleanly
    hgmd_dir["split"] = "hgmd_dir"
    hgmd_path["split"] = "hgmd_path"
    dms_df["split"] = "dms"
    common_cols = ["split", "gene", "uniprot_id", "ref_aa", "pos", "alt_aa"]
    unified = pd.concat([hgmd_dir[common_cols], hgmd_path[common_cols], dms_df[common_cols]], ignore_index=True)

    # deduplicate unique (uniprot_id, ref_aa, pos, alt_aa) for zero redundant GPU work
    uniq_vars = unified.drop_duplicates(subset=["uniprot_id", "ref_aa", "pos", "alt_aa"]).reset_index(drop=True)
    print(f"\n[2/5] scoring {len(uniq_vars):,} unique independent variants with ACTUAL JENNIE (glof_clf.pkl)...", flush=True)
    X_j = extract_actual_jennie_embeddings(uniq_vars, seqs, device=device, batch_size=32)
    j_path, j_dir, _ = score_actual_jennie_in_isolated_env(X_j)
    uniq_vars["jennie_path"] = j_path
    uniq_vars["jennie_dir"] = j_dir

    # score with frozen SignFold v2.1 + zero-shot ProteinMPNN/ThermoMPNN/ESM2/pLDDT
    scored_uniq = score_signfold_and_biophysics_batched(
        uniq_vars, seqs, pdbs, artifact_dir=Path("/content/project/artifacts/models"), device=device
    )

    score_cols = [
        "uniprot_id", "ref_aa", "pos", "alt_aa",
        "jennie_path", "jennie_dir",
        "sf_path", "sf_wg", "sf_site", "sf_full", "sf_gp",
        "mpnn_ctx_llr", "mpnn_bb_llr", "ddg_pred", "plddt", "rsa", "esm2_wt_llr", "zs_3d_struct",
    ]
    key_cols = ["uniprot_id", "ref_aa", "pos", "alt_aa"]
    hgmd_dir_m = hgmd_dir.merge(scored_uniq[score_cols], on=key_cols, how="left")
    hgmd_path_m = hgmd_path.merge(scored_uniq[score_cols], on=key_cols, how="left")
    dms_m = dms_df.merge(scored_uniq[score_cols], on=key_cols, how="left")

    print("\n[4/5] saving full per-variant independent predictions for reproducible audit...", flush=True)
    hgmd_dir_m.to_parquet(OUT_DIR / "indep_hgmd_dir_preds.parquet", index=False)
    hgmd_path_m.to_parquet(OUT_DIR / "indep_hgmd_path_preds.parquet", index=False)
    dms_m.to_parquet(OUT_DIR / "indep_dms_preds.parquet", index=False)

    report = run_gene_level_audit(hgmd_dir_m, hgmd_path_m, dms_m)
    (OUT_DIR / "independent_benchmark_audit.json").write_text(json.dumps(report, indent=2))
    print(f"\nDONE! saved {OUT_DIR / 'independent_benchmark_audit.json'} and per-variant parquets.", flush=True)


if __name__ == "__main__":
    main()
