"""production inference engine for signfold: end-to-end prediction for any missense variant.

given a gene symbol, uniprot id, or custom (sequence, pdb) plus one or more
missense substitutions, resolves the canonical sequence and alphafold2 3d structure,
computes exact 3d biophysics, gnm dynamics, thermompnn stability, proteinmpnn
inverse folding, esm-2 alloperturb-3d, and 3d k-nn subgraph features, then runs
the calibrated signfold hybrid ensemble and mondrian conformal calibrator.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import requests
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from scipy.special import expit, logit

from signfold.biophysics import (
    AA_LIST,
    AA_TO_IDX,
    compute_aa_substitution_features,
    extract_protein_3d_features,
    within_protein_normalize,
)
from signfold.conformal import (
    DEFAULT_CALIBRATION_GOF_BASE_RATE,
    MondrianConformalCalibrator,
    SelectiveRiskCalibrator,
    evaluate_conflict_and_prior_guard,
)
from signfold.graph_features import (
    K_NEIGHBORS,
    assemble_protein_node_matrix,
    extract_knn_subgraph,
)
from signfold.models import CompactSignFold3D, SignFoldNet
from signfold.report import build_biophysical_rationale, render_variant_html_report

DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "models"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "signfold"


def parse_variant_string(variant: str) -> Tuple[str, int, str]:
    """parse standard hgvs-style short missense notation such as R201H or p.R201H."""
    v = variant.strip()
    if v.startswith("p."):
        v = v[2:]
    m = re.match(r"^([A-Za-z])(\d+)([A-Za-z])$", v)
    if not m:
        raise ValueError(f"invalid missense variant format '{variant}'; expected e.g. R201H")
    ref_aa = m.group(1).upper()
    pos = int(m.group(2))
    alt_aa = m.group(3).upper()
    if ref_aa not in AA_TO_IDX or alt_aa not in AA_TO_IDX:
        raise ValueError(f"unsupported amino acid in '{variant}'; expected standard 20 amino acids")
    if ref_aa == alt_aa:
        raise ValueError(f"synonymous substitution '{variant}' is not a missense variant")
    return ref_aa, pos, alt_aa


def resolve_uniprot_and_sequence(
    gene: Optional[str] = None,
    uniprot_id: Optional[str] = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> Tuple[str, str, str]:
    """resolve human reviewed uniprot accession, canonical gene symbol, and sequence."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_file = cache_dir / "uniprot_lookup_cache.json"
    cache = json.loads(meta_file.read_text()) if meta_file.exists() else {}

    key = f"u:{uniprot_id}" if uniprot_id else f"g:{gene}"
    if key in cache:
        rec = cache[key]
        return rec["uniprot_id"], rec["gene"], rec["sequence"]

    if uniprot_id:
        q = f"accession:{uniprot_id}"
    elif gene:
        q = f"gene_exact:{gene} AND organism_id:9606 AND reviewed:true"
    else:
        raise ValueError("must provide either gene or uniprot_id")

    r = requests.get(
        "https://rest.uniprot.org/uniprotkb/search",
        params={"query": q, "format": "tsv", "fields": "accession,gene_names,sequence", "size": 5},
        timeout=30,
    )
    r.raise_for_status()
    lines = r.text.strip().split("\n")
    if len(lines) < 2:
        raise ValueError(f"could not resolve uniprot entry for query '{q}'")
    parts = lines[1].split("\t")
    uid = parts[0].strip()
    gsym = (parts[1].split()[0].strip() if parts[1].strip() else (gene or uid))
    seq = parts[2].strip()

    cache[key] = {"uniprot_id": uid, "gene": gsym, "sequence": seq}
    meta_file.write_text(json.dumps(cache, indent=2))
    return uid, gsym, seq


def fetch_alphafold_pdb(uniprot_id: str, cache_dir: Path = DEFAULT_CACHE_DIR) -> Path:
    """fetch and cache alphafold2 v6 (or v4 fallback) pdb structure for a uniprot accession."""
    pdb_dir = cache_dir / "pdb"
    pdb_dir.mkdir(parents=True, exist_ok=True)
    for ver in ("v6", "v4"):
        p = pdb_dir / f"AF-{uniprot_id}-F1-model_{ver}.pdb"
        if p.exists() and p.stat().st_size > 500:
            return p

    for ver in ("v6", "v4"):
        url = f"https://alphafold.ebi.ac.uk/files/AF-{uniprot_id}-F1-model_{ver}.pdb"
        r = requests.get(url, headers={"User-Agent": "SignFold/0.1"}, timeout=60)
        if r.status_code == 200 and len(r.text) > 500 and "\nATOM " in r.text:
            out = pdb_dir / f"AF-{uniprot_id}-F1-model_{ver}.pdb"
            out.write_text(r.text)
            return out
    raise FileNotFoundError(f"no alphafold2 pdb available for uniprot '{uniprot_id}'")


def fetch_uniprot_physical_sites(
    uniprot_id: str,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> Dict[str, List[List[int]]]:
    """fetch strictly wild-type physical uniprot annotations (zero disease/variant fields)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"uniprot_phys_{uniprot_id}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text())

    fields = (
        "accession,ft_act_site,ft_binding,ft_disulfid,ft_transmem,ft_intramem,ft_topo_dom,"
        "ft_mod_res,ft_domain,ft_region,ft_coiled,ft_dna_bind,ft_zn_fing,"
        "ft_signal,ft_propep,ft_lipid,ft_carbohyd,ft_motif"
    )
    phys_feats: Dict[str, List[List[int]]] = {}
    try:
        r = requests.get(
            f"https://rest.uniprot.org/uniprotkb/{uniprot_id}.json",
            params={"fields": fields},
            timeout=30,
        )
        if r.status_code == 200:
            entry = r.json()
            topo_ext: List[List[int]] = []
            topo_cyt: List[List[int]] = []
            for ft in entry.get("features", []):
                ftype = ft.get("type", "")
                loc = ft.get("location", {})
                s_val = loc.get("start", {}).get("value")
                e_val = loc.get("end", {}).get("value")
                if s_val is None or e_val is None:
                    continue
                s_i, e_i = int(s_val), int(e_val)
                if ftype == "Topological domain":
                    desc = str(ft.get("description", "")).lower()
                    if "extracellular" in desc or "lumenal" in desc:
                        topo_ext.append([s_i, e_i])
                    elif "cytoplasmic" in desc:
                        topo_cyt.append([s_i, e_i])
                else:
                    phys_feats.setdefault(ftype, []).append([s_i, e_i])
            if topo_ext:
                phys_feats["Topo_Extracellular"] = topo_ext
            if topo_cyt:
                phys_feats["Topo_Cytoplasmic"] = topo_cyt
    except Exception:
        pass
    cache_file.write_text(json.dumps(phys_feats))
    return phys_feats


def _compute_uniprot_3d_site_features(
    resnums: np.ndarray,
    ca: np.ndarray,
    phys: Dict[str, List[List[int]]],
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """compute per-residue flags and exact 3d euclidean distances to wild-type physical sites."""
    L = len(resnums)
    r_to_i = {int(r): i for i, r in enumerate(resnums)}

    def range_indices(types: List[str]) -> np.ndarray:
        idxs = set()
        for t in types:
            for s, e in phys.get(t, []):
                for p in range(int(s), int(e) + 1):
                    if p in r_to_i:
                        idxs.add(r_to_i[p])
        return np.array(sorted(idxs), dtype=np.int32)

    def dist_and_flag(idxs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        flag = np.zeros(L, dtype=np.float32)
        if len(idxs) == 0:
            return flag, np.full(L, 40.0, dtype=np.float32), np.zeros(L, dtype=np.float32)
        flag[idxs] = 1.0
        tree = cKDTree(ca[idxs])
        d, _ = tree.query(ca, k=1)
        d = np.clip(d.astype(np.float32), 0.0, 40.0)
        return flag, d, (d <= 8.0).astype(np.float32)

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

    any_func = np.unique(np.concatenate([act_i, bind_i, dis_i, ptm_i, dna_i])) if any(len(a) > 0 for a in [act_i, bind_i, dis_i, ptm_i, dna_i]) else np.array([], dtype=np.int32)
    _, d_any_func, n8_any_func = dist_and_flag(any_func)

    bounds = []
    for s, e in phys.get("Domain", []):
        bounds.extend([int(s), int(e)])
    if bounds:
        b_arr = np.array(bounds, dtype=np.float32)
        d_dom_b = np.clip(np.min(np.abs(resnums[:, None].astype(np.float32) - b_arr[None, :]), axis=1), 0.0, 200.0).astype(np.float32)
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


class _LGBMJsonForest:
    """pure-python/numpy lightgbm binary tree evaluator avoiding macos libomp collisions."""

    def __init__(self, json_path: Path):
        gz_path = json_path if str(json_path).endswith(".gz") else Path(f"{json_path}.gz")
        if gz_path.exists():
            with gzip.open(gz_path, "rt", encoding="utf-8") as f:
                data = json.load(f)
        else:
            data = json.loads(json_path.read_text())
        self.trees = [t["tree_structure"] for t in data["tree_info"]]

    @staticmethod
    def _eval_tree(node: Dict[str, Any], row: np.ndarray) -> float:
        while "leaf_value" not in node:
            v = float(row[node["split_feature"]])
            if np.isnan(v):
                go_left = bool(node.get("default_left", True))
            else:
                go_left = v <= float(node["threshold"])
            node = node["left_child"] if go_left else node["right_child"]
        return float(node["leaf_value"])

    def predict_proba_row(self, x_2d: np.ndarray) -> float:
        row = np.asarray(x_2d, dtype=np.float64).reshape(-1)
        margin = sum(self._eval_tree(t, row) for t in self.trees)
        return float(expit(margin))


class SignFoldPredictor:
    """deployable predictor loading trained signfold-3d + gbdt + conformal checkpoints."""

    def __init__(
        self,
        artifact_dir: str | Path = DEFAULT_ARTIFACT_DIR,
        thermompnn_dir: Optional[str | Path] = None,
        cache_dir: str | Path = DEFAULT_CACHE_DIR,
        device: Optional[str] = None,
    ):
        self.artifact_dir = Path(artifact_dir)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        manifest_path = self.artifact_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"signfold model manifest not found at {manifest_path}; run training or pass --artifact-dir"
            )
        self.manifest = json.loads(manifest_path.read_text())
        self.version = str(self.manifest.get("version", "1.0"))
        self.site_cols: List[str] = self.manifest["site_cols"]
        self.prot_cols: List[str] = self.manifest.get("prot_cols", self.manifest.get("gene_cols", []))
        self.gnomad_cols: List[str] = self.manifest.get("gnomad_cols", [])
        self.gene_cols: List[str] = self.manifest.get("gene_cols", self.prot_cols)
        self.rel_cols: List[str] = self.manifest.get("rel_cols", self.site_cols)
        self.fusion = self.manifest["fusion"]
        self.calibrators = {
            k: MondrianConformalCalibrator.from_dict(v)
            for k, v in self.manifest["conformal_calibrators"].items()
        }
        # load asymmetric precision-controlled selective risk calibrators when present
        self.selective_calibrators = {
            k: SelectiveRiskCalibrator.from_dict(v)
            for k, v in self.manifest.get("selective_calibrators", {}).items()
        }
        # derive exact calibration gof base rate directly from the conformal calibration counts
        first_cal = next(iter(self.calibrators.values()), None)
        if first_cal is not None and (first_cal.n_cal_lof + first_cal.n_cal_gof) > 0:
            self.calibration_gof_base_rate = float(
                first_cal.n_cal_gof / (first_cal.n_cal_lof + first_cal.n_cal_gof)
            )
        else:
            self.calibration_gof_base_rate = float(DEFAULT_CALIBRATION_GOF_BASE_RATE)

        # optional bundled gnomAD v4.1 unsupervised human gene constraint table
        self.gnomad_map: Dict[str, Dict[str, float]] = {}
        gn_path = self.artifact_dir / "gnomad_v4_lookup.parquet"
        if gn_path.exists():
            gdf = pd.read_parquet(gn_path)
            if "gene" in gdf.columns:
                self.gnomad_map = gdf.set_index("gene").to_dict("index")

        # load gbdt + pairwise + gene-prior models (prefer zero-pickle, zero-libomp portable format)
        portable_dir = self.artifact_dir / self.manifest.get("portable_dir", "portable_models")
        if self.version.startswith("3") and portable_dir.is_dir() and (portable_dir / "linear_v3.npz").exists():
            from catboost import CatBoostClassifier, CatBoostRanker

            lin = np.load(portable_dir / "linear_v3.npz", allow_pickle=False)
            cb_rank = CatBoostRanker(); cb_rank.load_model(str(portable_dir / "site_pair_cat.cbm"))
            cb_site = CatBoostClassifier(); cb_site.load_model(str(portable_dir / "site_cat.cbm"))
            cb_path = CatBoostClassifier(); cb_path.load_model(str(portable_dir / "path_cat.cbm"))
            cb_gp_nogn = CatBoostClassifier(); cb_gp_nogn.load_model(str(portable_dir / "gp_nogn_cat.cbm"))
            cb_gp_full = CatBoostClassifier(); cb_gp_full.load_model(str(portable_dir / "gp_full_cat.cbm"))
            self.gbdt = {
                "portable_v3": True,
                "site_pair_cat": cb_rank,
                "site_cat": cb_site,
                "site_pair_lgb": _LGBMJsonForest(portable_dir / "site_pair_lgb.lgb.json"),
                "site_lgb": _LGBMJsonForest(portable_dir / "site_lgb.lgb.json"),
                "path_cat": cb_path,
                "path_lgb": _LGBMJsonForest(portable_dir / "path_lgb.lgb.json"),
                "gp_nogn_cat": cb_gp_nogn,
                "gp_nogn_lgb": _LGBMJsonForest(portable_dir / "gp_nogn_lgb.lgb.json"),
                "gp_full_cat": cb_gp_full,
                "gp_full_lgb": _LGBMJsonForest(portable_dir / "gp_full_lgb.lgb.json"),
                **{k: lin[k] for k in lin.files},
            }
        elif portable_dir.is_dir() and (portable_dir / "linear_transforms.npz").exists():
            from catboost import CatBoostClassifier, CatBoostRanker

            lin = np.load(portable_dir / "linear_transforms.npz", allow_pickle=False)
            cb_site = CatBoostClassifier()
            cb_site.load_model(str(portable_dir / "clf_site_cat.cbm"))
            cb_rank = CatBoostRanker()
            cb_rank.load_model(str(portable_dir / "cb_rank.cbm"))
            cb_gp = CatBoostClassifier()
            cb_gp.load_model(str(portable_dir / "cat_gp.cbm"))
            self.gbdt = {
                "portable": True,
                "clf_path_forest": _LGBMJsonForest(portable_dir / "clf_path.lgb.json"),
                "clf_site_lgb_forest": _LGBMJsonForest(portable_dir / "clf_site_lgb.lgb.json"),
                "clf_site_cat": cb_site,
                "cb_rank": cb_rank,
                "cat_gp": cb_gp,
                **{k: lin[k] for k in lin.files},
            }
        else:
            self.gbdt = joblib.load(self.artifact_dir / self.manifest["gbdt_bundle"])

        # load optional neural ensemble checkpoints (used in v1/v2; v3 uses pure zero-pickle portable ensembles)
        self.nn_models: List[Dict[str, Any]] = []
        for entry in self.manifest.get("nn_checkpoints", []):
            if isinstance(entry, dict):
                pt_path = self.artifact_dir / entry["pt"]
                svd_path = self.artifact_dir / entry["svd"]
                ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
                net = CompactSignFold3D(
                    site_scalar_dim=int(ckpt["site_scalar_dim"]),
                    svd_esm_dim=192,
                    d_model=160,
                    dropout=0.32,
                )
                net.load_state_dict(ckpt["state_dict"])
                net.to(self.device).eval()
                self.nn_models.append({
                    "kind": "compact",
                    "net": net,
                    "sc_site_mean": ckpt["sc_site_mean"],
                    "sc_site_scale": ckpt["sc_site_scale"],
                    "platt_site": ckpt["platt_site"],
                    "platt_path": ckpt["platt_path"],
                    "svd_pack": joblib.load(svd_path),
                })
            else:
                ckpt = torch.load(self.artifact_dir / entry, map_location="cpu", weights_only=False)
                net = SignFoldNet(
                    site_scalar_dim=int(ckpt["site_scalar_dim"]),
                    gene_scalar_dim=int(ckpt["gene_scalar_dim"]),
                    use_3d_graph=True,
                    use_esm_vecs=True,
                    d_model=192,
                    dropout=0.30,
                )
                net.load_state_dict(ckpt["state_dict"])
                net.to(self.device).eval()
                self.nn_models.append({
                    "kind": "full3d",
                    "net": net,
                    "sc_site_mean": ckpt["sc_site_mean"],
                    "sc_site_scale": ckpt["sc_site_scale"],
                    "sc_gene_mean": ckpt["sc_gene_mean"],
                    "sc_gene_scale": ckpt["sc_gene_scale"],
                })

        self.thermompnn_dir = Path(thermompnn_dir) if thermompnn_dir else self._find_thermompnn_dir()
        self._thermo_model = None
        self._pesto_model = None
        self._saprot_tok = None
        self._saprot_model = None
        self._saprot_aa_3di_ids = None
        self._esm_tok = None
        self._esm_model = None
        self._esm_aa_ids = None

    def _find_thermompnn_dir(self) -> Optional[Path]:
        for cand in [
            Path("/content/ThermoMPNN"),
            self.cache_dir / "ThermoMPNN",
            Path.cwd() / "ThermoMPNN",
        ]:
            if (cand / "models" / "thermoMPNN_default.pt").exists():
                return cand
        return None

    def _ensure_foundation_models(self) -> None:
        """lazily load thermompnn and esm-2 650m only when computing fresh features."""
        if self._thermo_model is None:
            if self.thermompnn_dir is None:
                # clone lightweight thermompnn repo into cache automatically
                import subprocess
                target = self.cache_dir / "ThermoMPNN"
                subprocess.run(
                    ["git", "clone", "--depth", "1", "https://github.com/Kuhlman-Lab/ThermoMPNN.git", str(target)],
                    check=True,
                )
                self.thermompnn_dir = target
            if str(self.thermompnn_dir) not in sys.path:
                sys.path.insert(0, str(self.thermompnn_dir))
            from omegaconf import OmegaConf
            from transfer_model import TransferModel

            cfg = OmegaConf.create({
                "platform": {"thermompnn_dir": str(self.thermompnn_dir)},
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
            tm = TransferModel(cfg)
            ckpt = torch.load(self.thermompnn_dir / "models" / "thermoMPNN_default.pt", map_location="cpu", weights_only=False)
            sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
            clean_sd = {(k[6:] if k.startswith("model.") else k): v for k, v in sd.items()}
            tm.load_state_dict(clean_sd, strict=False)
            self._thermo_model = tm.to(self.device).eval()

        if self._esm_model is None:
            from transformers import AutoModelForMaskedLM, AutoTokenizer
            name = "facebook/esm2_t33_650M_UR50D"
            self._esm_tok = AutoTokenizer.from_pretrained(name)
            dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
            self._esm_model = AutoModelForMaskedLM.from_pretrained(name, torch_dtype=dtype).to(self.device).eval()
            self._esm_aa_ids = torch.tensor(
                [self._esm_tok.convert_tokens_to_ids(a) for a in AA_LIST],
                device=self.device,
                dtype=torch.long,
            )

    def _run_pesto_on_pdb(
        self,
        pdb_file: Path,
        resnums_3d: np.ndarray,
        ca_3d: np.ndarray,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
        """run pesto 5-channel 3d quaternary interfaceome with automatic numpy 2.x shim."""
        ch_names = ["prot", "dna", "ion", "lig", "lip"]
        L3 = len(resnums_3d)
        zeros_site = {
            "pesto_any_max": np.zeros(L3, dtype=np.float32),
            "pesto_nonprot_max": np.zeros(L3, dtype=np.float32),
            "pesto_any_shell8": np.zeros(L3, dtype=np.float32),
            "pesto_any_z": np.zeros(L3, dtype=np.float32),
            "pesto_any_pct": np.zeros(L3, dtype=np.float32),
            "pesto_nonprot_z": np.zeros(L3, dtype=np.float32),
            "pesto_nonprot_pct": np.zeros(L3, dtype=np.float32),
        }
        zeros_prot = {"prot_pesto_any_mean": 0.0, "prot_pesto_any_frac50": 0.0}
        for c in ch_names:
            for suf in ("", "_z", "_pct", "_shell8"):
                zeros_site[f"pesto_{c}{suf}"] = np.zeros(L3, dtype=np.float32)
            for suf in ("_mean", "_p90", "_frac50"):
                zeros_prot[f"prot_pesto_{c}{suf}"] = 0.0

        try:
            for _a, _t in [("object", object), ("float", float), ("int", int), ("bool", bool)]:
                if not hasattr(np, _a):
                    setattr(np, _a, _t)
            pesto_root = None
            for cand in [Path("/content/PeSTo"), self.cache_dir / "PeSTo", Path.cwd() / "PeSTo"]:
                if (cand / "model" / "save" / "i_v4_1_2021-09-07_11-21" / "model_ckpt.pt").exists():
                    pesto_root = cand
                    break
            if pesto_root is None:
                pesto_root = self.cache_dir / "PeSTo"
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

            if self._pesto_model is None:
                pm = PeSToModel(config_model)
                pm.load_state_dict(torch.load(save_path / "model_ckpt.pt", map_location="cpu", weights_only=False))
                self._pesto_model = pm.to(self.device if self.device.type == "cuda" else torch.device("cpu")).eval()

            ds = StructuresDataset([str(pdb_file)], with_preprocessing=True)
            subunits, _ = ds[0]
            st = concatenate_chains(subunits)
            X, M = encode_structure(st)
            q = encode_features(st)[0]
            run_dev = self.device if (self.device.type == "cuda" and st["xyz"].shape[0] <= 24000) else torch.device("cpu")
            self._pesto_model.to(run_dev)
            with torch.inference_mode():
                Xg = X.to(run_dev)
                ids_topk, _, _, _, _ = extract_topology(Xg, 64)
                if run_dev.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        z = self._pesto_model(Xg, ids_topk, q.to(run_dev), M.float().to(run_dev))
                else:
                    z = self._pesto_model(Xg, ids_topk, q.to(run_dev), M.float().to(run_dev))
                probs = torch.sigmoid(z.float()).cpu().numpy().astype(np.float32)

            resids_atom = st["resid"]
            first_atoms = np.argmax(M.numpy(), axis=0)
            pesto_resnums = resids_atom[first_atoms].astype(np.int32)
            pr_map = {int(r): i for i, r in enumerate(pesto_resnums)}
            aligned = np.zeros((L3, 5), dtype=np.float32)
            for i, r in enumerate(resnums_3d):
                if int(r) in pr_map and pr_map[int(r)] < len(probs):
                    aligned[i] = probs[pr_map[int(r)]]

            tree_ca = cKDTree(ca_3d)
            shell8 = aligned.copy()
            for i, js in enumerate(tree_ca.query_ball_tree(tree_ca, r=8.0)):
                oth = [j for j in js if j != i]
                if oth:
                    shell8[i] = aligned[oth].mean(axis=0)

            p_any = aligned.max(axis=1)
            p_nonprot = aligned[:, 1:].max(axis=1)
            az, ap = within_protein_normalize(p_any)
            nz, npct = within_protein_normalize(p_nonprot)
            out_s = {
                "pesto_any_max": p_any, "pesto_nonprot_max": p_nonprot,
                "pesto_any_shell8": shell8.max(axis=1),
                "pesto_any_z": az, "pesto_any_pct": ap,
                "pesto_nonprot_z": nz, "pesto_nonprot_pct": npct,
            }
            out_p = {"prot_pesto_any_mean": float(p_any.mean()), "prot_pesto_any_frac50": float((p_any >= 0.5).mean())}
            for ci, cname in enumerate(ch_names):
                v = aligned[:, ci]
                z_v, p_v = within_protein_normalize(v)
                out_s[f"pesto_{cname}"] = v
                out_s[f"pesto_{cname}_z"] = z_v
                out_s[f"pesto_{cname}_pct"] = p_v
                out_s[f"pesto_{cname}_shell8"] = shell8[:, ci]
                out_p[f"prot_pesto_{cname}_mean"] = float(v.mean())
                out_p[f"prot_pesto_{cname}_p90"] = float(np.percentile(v, 90))
                out_p[f"prot_pesto_{cname}_frac50"] = float((v >= 0.5).mean())
            return out_s, out_p
        except Exception:
            return zeros_site, zeros_prot

    def _run_saprot_on_pdb(
        self,
        pdb_file: Path,
        resnums_3d: np.ndarray,
        plddt: np.ndarray,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """run foldseek 3di + saprot 650m af2 if foldseek binary is available; otherwise return None."""
        fs_bin = shutil.which("foldseek")
        if fs_bin is None:
            for cand in [Path("/content/foldseek/bin/foldseek"), self.cache_dir / "foldseek" / "bin" / "foldseek"]:
                if cand.exists():
                    fs_bin = str(cand)
                    break
        if fs_bin is None:
            return None
        try:
            with tempfile.TemporaryDirectory() as td:
                out_tsv = Path(td) / "out.tsv"
                subprocess.run([fs_bin, "structureto3didescriptor", str(pdb_file), str(out_tsv), "-v", "0"], check=True)
                line = out_tsv.read_text().strip().splitlines()[0]
                parts = line.split("\t")
                fs_aa, fs_3di = parts[1], parts[2].lower()

            if self._saprot_model is None:
                from transformers import AutoModelForMaskedLM, AutoTokenizer
                sname = "westlake-repl/SaProt_650M_AF2"
                self._saprot_tok = AutoTokenizer.from_pretrained(sname)
                dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
                self._saprot_model = AutoModelForMaskedLM.from_pretrained(sname, torch_dtype=dtype).to(self.device).eval()
                vocab = self._saprot_tok.get_vocab()
                s3di_chars = list("acdefghiklmnpqrstvwy#")
                ids = torch.zeros((20, len(s3di_chars)), dtype=torch.long, device=self.device)
                for ai, aa in enumerate(AA_LIST):
                    for sj, sc in enumerate(s3di_chars):
                        ids[ai, sj] = vocab.get(f"{aa}{sc}", self._saprot_tok.unk_token_id)
                self._saprot_aa_3di_ids = ids

            s3di_to_col = {c: j for j, c in enumerate("acdefghiklmnpqrstvwy#")}
            L = min(len(fs_aa), len(fs_3di), len(resnums_3d))
            masked_3di = [fs_3di[i] if (plddt[i] >= 70.0 and fs_3di[i] in s3di_to_col) else "#" for i in range(L)]
            sa_tokens = [f"{(fs_aa[i] if fs_aa[i] in AA_TO_IDX else 'A')}{masked_3di[i]}" for i in range(L)]

            marg_lp = np.zeros((L, 20), dtype=np.float32)
            fix_lp = np.zeros((L, 20), dtype=np.float32)
            cnt = np.zeros(L, dtype=np.float32)
            win, stride = 512, 384
            starts = [0] if L <= win else list(range(0, max(1, L - win + 1), stride))
            if L > win and starts[-1] + win < L:
                starts.append(L - win)
            with torch.inference_mode():
                for st in starts:
                    en = min(L, st + win)
                    enc = self._saprot_tok("".join(sa_tokens[st:en]), return_tensors="pt", add_special_tokens=True)
                    enc = {k: v.to(self.device) for k, v in enc.items()}
                    logits = self._saprot_model(**enc).logits[0, 1:1 + (en - st)].float()
                    lp_v = F.log_softmax(logits, dim=-1)
                    sub_lp = lp_v[:, self._saprot_aa_3di_ids]
                    m_lp = F.log_softmax(torch.logsumexp(sub_lp, dim=-1), dim=-1).cpu().numpy()
                    s_cols = torch.tensor([s3di_to_col[masked_3di[st + k]] for k in range(en - st)], device=self.device)
                    f_lp = F.log_softmax(sub_lp[torch.arange(en - st, device=self.device), :, s_cols], dim=-1).cpu().numpy()
                    marg_lp[st:en] += m_lp
                    fix_lp[st:en] += f_lp
                    cnt[st:en] += 1.0
            marg_lp /= np.maximum(cnt[:, None], 1.0)
            fix_lp /= np.maximum(cnt[:, None], 1.0)
            wt_i = np.clip([AA_TO_IDX.get(a, 0) for a in fs_aa[:L]], 0, 19)
            wt_m = marg_lp[np.arange(L), wt_i]
            ent = -(np.exp(marg_lp) * marg_lp).sum(axis=1).astype(np.float32)
            site_mean = (((marg_lp.sum(axis=1) - wt_m) / 19.0) - wt_m).astype(np.float32)
            return marg_lp, fix_lp, ent, site_mean
        except Exception:
            return None

    def predict_v3_from_features(
        self,
        site_feat_dict: Dict[str, float],
        prot_feat_dict: Dict[str, float],
        h_prot_mean: np.ndarray,
        h_prot_std: np.ndarray,
        ref_aa: str,
        pos: int,
        alt_aa: str,
        gene: str = "",
        uniprot_id: str = "",
        gnomad_feat_dict: Optional[Dict[str, float]] = None,
        alpha: float = 0.10,
        prior_gof: Optional[float] = None,
    ) -> Dict[str, Any]:
        """run calibrated zero-pickle signfold v3.0 inference from precomputed feature dicts."""
        eps = 1e-5
        x_site = np.array([[float(site_feat_dict.get(c, 0.0)) for c in self.site_cols]], dtype=np.float32)
        x_site = np.nan_to_num(x_site, nan=0.0, posinf=0.0, neginf=0.0)

        sc_scale = np.where(self.gbdt["site_sc_scale"] > 1e-8, self.gbdt["site_sc_scale"], 1.0)
        x_site_s = np.clip((x_site - self.gbdt["site_sc_mean"]) / sc_scale, -6.0, 6.0).astype(np.float32)
        rel_idx = self.gbdt["rel_idx"].astype(np.int64)

        # 5 trained site experts + 3 zero-shot foundation axes
        s_clogit = float((x_site_s @ self.gbdt["w_clogit"])[0])
        s_pcat = float(self.gbdt["site_pair_cat"].predict(x_site, thread_count=1)[0])
        s_plgb = float(logit(np.clip(self.gbdt["site_pair_lgb"].predict_proba_row(x_site[:, rel_idx]), eps, 1 - eps)))
        s_slgb = float(logit(np.clip(self.gbdt["site_lgb"].predict_proba_row(x_site), eps, 1 - eps)))
        s_scat = float(logit(np.clip(self.gbdt["site_cat"].predict_proba(x_site, thread_count=1)[0, 1], eps, 1 - eps)))
        z_mpnn = float(site_feat_dict.get("mpnn_ctx_llr_z_prot", 0.0))
        z_saprot = float(site_feat_dict.get("saprot_llr_z_prot", site_feat_dict.get("esm2_llr_z_prot", 0.0)))
        z_esm2 = float(site_feat_dict.get("esm2_llr_z_prot", 0.0))

        # pathogenicity ensemble (lgbm json + catboost)
        p_pl = self.gbdt["path_lgb"].predict_proba_row(x_site)
        p_pc = float(self.gbdt["path_cat"].predict_proba(x_site, thread_count=1)[0, 1])
        p_path = float(expit(0.5 * logit(np.clip(p_pl, eps, 1 - eps)) + 0.5 * logit(np.clip(p_pc, eps, 1 - eps))))

        # multi-modal gene priors (3d+plm without gnomad, and full with gnomad v4.1)
        gn = gnomad_feat_dict if gnomad_feat_dict is not None else self.gnomad_map.get(gene, {})
        hm = np.nan_to_num(np.asarray(h_prot_mean, dtype=np.float32).reshape(1, -1), nan=0.0)
        hs = np.nan_to_num(np.asarray(h_prot_std, dtype=np.float32).reshape(1, -1), nan=0.0)
        hm_n = hm / np.maximum(np.linalg.norm(hm, axis=1, keepdims=True), 1e-6)
        hs_n = hs / np.maximum(np.linalg.norm(hs, axis=1, keepdims=True), 1e-6)
        h_a = np.concatenate([hm_n, hs_n * 0.6], axis=1)

        def eval_gp(prefix: str, cols: List[str]) -> float:
            vals = []
            for c in cols:
                v = prot_feat_dict.get(c, gn.get(c, np.nan))
                vals.append(float(v) if v is not None else np.nan)
            xr = np.array([vals], dtype=np.float32)
            med = self.gbdt[f"{prefix}_medians"]
            xi = np.where(np.isnan(xr), med[None, :], xr)
            sc_s = np.where(self.gbdt[f"{prefix}_sc_scale"] > 1e-8, self.gbdt[f"{prefix}_sc_scale"], 1.0)
            xs = np.clip((xi - self.gbdt[f"{prefix}_sc_mean"]) / sc_s, -5.0, 5.0).astype(np.float32)
            z_lr = np.concatenate([xs * 0.40, hm_n, hs_n * 0.55], axis=1)
            gt = np.concatenate([xr, (h_a @ self.gbdt[f"{prefix}_svd_comp"].T).astype(np.float32)], axis=1)
            p1 = float(expit((z_lr @ self.gbdt[f"{prefix}_lr1_w"])[0] + self.gbdt[f"{prefix}_lr1_b"][0]))
            p2 = float(expit((z_lr @ self.gbdt[f"{prefix}_lr2_w"])[0] + self.gbdt[f"{prefix}_lr2_b"][0]))
            p3 = float(self.gbdt[f"{prefix}_cat"].predict_proba(gt, thread_count=1)[0, 1])
            p4 = float(self.gbdt[f"{prefix}_lgb"].predict_proba_row(gt))
            l_ens = (
                0.25 * float(logit(np.clip(p1, eps, 1 - eps)))
                + 0.15 * float(logit(np.clip(p2, eps, 1 - eps)))
                + 0.35 * float(logit(np.clip(p3, eps, 1 - eps)))
                + 0.25 * float(logit(np.clip(p4, eps, 1 - eps)))
            )
            return float(expit(l_ens))

        p_gp_nogn = eval_gp("gp_nogn", self.prot_cols)
        p_gp_full = eval_gp("gp_full", self.prot_cols + self.gnomad_cols)

        # strict non-negative convex fusion
        raw_vec = np.array([
            s_clogit, s_pcat, s_plgb, s_slgb, s_scat, z_mpnn, z_saprot, z_esm2,
            float(logit(np.clip(p_gp_nogn, eps, 1 - eps))),
            float(logit(np.clip(p_gp_full, eps, 1 - eps))),
        ], dtype=np.float64)
        mus = np.asarray(self.fusion["mus"], dtype=np.float64)
        sds = np.asarray(self.fusion["sds"], dtype=np.float64)
        z_vec = (raw_vec - mus) / np.maximum(sds, 1e-6)

        w_wg = np.asarray(self.fusion["w_wg"], dtype=np.float64)
        w_site = np.asarray(self.fusion["w_site"], dtype=np.float64)
        w_fn = np.asarray(self.fusion["w_full_nogn"], dtype=np.float64)
        w_fu = np.asarray(self.fusion["w_full"], dtype=np.float64)

        s_wg = float(z_vec[:8] @ w_wg)
        p_gof_wg = float(expit(float(self.fusion["aw"]) * s_wg + float(self.fusion["bw"])))
        l_site = float(z_vec[:8] @ w_site + float(self.fusion["b_site"]))
        p_gof_site = float(expit(l_site))
        p_gof_full_nogn = float(expit(float(np.array([l_site, z_vec[8]]) @ w_fn + float(self.fusion["b_full_nogn"]))))
        p_gof_full = float(expit(float(np.array([l_site, z_vec[9]]) @ w_fu + float(self.fusion["b_full"]))))

        cal_key = f"alpha_{alpha:.2f}"
        if cal_key not in self.calibrators:
            cal_key = sorted(self.calibrators.keys())[0]
        cal = self.calibrators[cal_key]
        in_lof, in_gof, _ = cal.predict_sets(np.array([p_gof_full]))
        mondrian_set: List[str] = []
        if bool(in_lof[0]):
            mondrian_set.append("LOF")
        if bool(in_gof[0]):
            mondrian_set.append("GOF")

        # precision-controlled directional calling (never conflates mondrian coverage with ppv)
        if self.selective_calibrators:
            sel_key = cal_key if cal_key in self.selective_calibrators else sorted(self.selective_calibrators.keys())[0]
            sel_cal = self.selective_calibrators[sel_key]
            sel_dir_call = sel_cal.predict_calls(np.array([p_gof_full]))[0]
            sel_meta = sel_cal.to_dict()
            tau_lof_eff = sel_cal.tau_lof
            tau_gof_eff = sel_cal.tau_gof
            lof_sup_eff = sel_cal.lof_calling_supported
            gof_sup_eff = sel_cal.gof_calling_supported
            gof_priority_thr = sel_cal.cal_gof_max_precision_tau or 0.45
        else:
            # safe fallback if loading a legacy manifest without selective_calibrators
            sel_dir_call = "CONFIDENT_LOF" if p_gof_full <= min(0.50, float(cal.alpha)) else "DEFER_AMBIGUOUS"
            sel_meta = {"target_precision": round(1.0 - float(cal.alpha), 4), "gof_calling_supported": False}
            tau_lof_eff = min(0.50, float(cal.alpha))
            tau_gof_eff = 1.01
            lof_sup_eff = True
            gof_sup_eff = False
            gof_priority_thr = 0.45

        # prior-free bayes likelihood ratios + zero-parameter site-vs-prior conflict guard
        bayes_diag = evaluate_conflict_and_prior_guard(
            p_gof_full=p_gof_full,
            p_gof_within_gene=p_gof_wg,
            tau_lof=tau_lof_eff,
            tau_gof=tau_gof_eff,
            lof_supported=lof_sup_eff,
            gof_supported=gof_sup_eff,
            base_rate=self.calibration_gof_base_rate,
            prior_gof=prior_gof,
        )

        # separate pathogenicity triage from conditional mechanism so mild gofs are not silently masked
        if p_path >= 0.50:
            path_call = "LIKELY_PATHOGENIC"
        elif p_path >= 0.15:
            path_call = "UNCERTAIN_PATHOGENICITY"
        else:
            path_call = "LIKELY_NEUTRAL"

        if p_gof_full >= gof_priority_thr:
            dir_priority = "ELEVATED_GOF_CANDIDATE"
        elif sel_dir_call == "CONFIDENT_LOF" or p_gof_full <= tau_lof_eff:
            dir_priority = "LOF_CANDIDATE"
        else:
            dir_priority = "AMBIGUOUS"

        call = "NEUTRAL" if p_path < 0.15 else sel_dir_call

        p_neu = 1.0 - p_path
        p_gof = p_path * p_gof_full
        p_lof = p_path * (1.0 - p_gof_full)

        return {
            "version": self.version,
            "gene": gene,
            "uniprot_id": uniprot_id,
            "variant": f"{ref_aa}{pos}{alt_aa}",
            "position": int(pos),
            "ref_aa": ref_aa,
            "alt_aa": alt_aa,
            "p_pathogenic": round(p_path, 4),
            "p_gof_within_gene": round(p_gof_wg, 4),
            "p_gof_site": round(p_gof_site, 4),
            "p_gof_full_no_gnomad": round(p_gof_full_nogn, 4),
            "p_gof_full": round(p_gof_full, 4),
            "p_gof_gene_prior": round(p_gp_full, 4),
            "p_gof_gene_prior_no_gnomad": round(p_gp_nogn, 4),
            "p_neutral": round(p_neu, 4),
            "p_lof": round(p_lof, 4),
            "p_gof": round(p_gof, 4),
            "conformal_alpha": float(cal.alpha),
            "conformal_call": call,
            "selective_direction_call": sel_dir_call,
            "pathogenicity_call": path_call,
            "direction_priority": dir_priority,
            "mondrian_coverage_set": mondrian_set,
            "selective_calibration": sel_meta,
            **bayes_diag,
            "rationale": build_biophysical_rationale(site_feat_dict, ref_aa, alt_aa, pos),
            "biophysics": {
                k: round(float(site_feat_dict.get(k, 0.0)), 4)
                for k in [
                    "ddg_pred", "mpnn_ctx_llr", "saprot_llr", "esm2_wt_llr",
                    "contrast_ev_minus_ddg_z", "pesto_any_max", "pesto_prot", "pesto_lig",
                    "pesto_ion", "pesto_dna", "up_dist3d_any_func", "up_dist3d_bind",
                    "rsa", "plddt", "cn8", "gnm_hinge_strain_pct", "gnm_prs_eff_pct",
                    "pocket_concavity_pct",
                ]
            },
        }

    def predict_from_precomputed_features(
        self,
        site_feat_dict: Dict[str, float],
        gene_feat_dict: Dict[str, float],
        h_wt_site: np.ndarray,
        dh_site: np.ndarray,
        dh_3d: np.ndarray,
        h_prot_mean: np.ndarray,
        nbr_nodes: np.ndarray,
        nbr_edges: np.ndarray,
        nbr_mask: np.ndarray,
        ref_aa: str,
        pos: int,
        alt_aa: str,
        gene: str = "",
        uniprot_id: str = "",
        alpha: float = 0.10,
        h_prot_std: Optional[np.ndarray] = None,
        prior_gof: Optional[float] = None,
    ) -> Dict[str, Any]:
        """run calibrated hybrid signfold inference from an already extracted feature packet."""
        if self.version.startswith("3"):
            hs = h_prot_std if h_prot_std is not None else np.zeros_like(h_prot_mean)
            return self.predict_v3_from_features(
                site_feat_dict=site_feat_dict,
                prot_feat_dict=gene_feat_dict,
                h_prot_mean=h_prot_mean,
                h_prot_std=hs,
                ref_aa=ref_aa,
                pos=pos,
                alt_aa=alt_aa,
                gene=gene,
                uniprot_id=uniprot_id,
                alpha=alpha,
                prior_gof=prior_gof,
            )
        x_site_raw = np.array([[float(site_feat_dict.get(c, 0.0)) for c in self.site_cols]], dtype=np.float32)
        x_gene_raw = np.array([[float(gene_feat_dict.get(c, 0.0)) for c in self.gene_cols]], dtype=np.float32)
        x_site_raw = np.nan_to_num(x_site_raw, nan=0.0, posinf=0.0, neginf=0.0)
        x_gene_raw = np.nan_to_num(x_gene_raw, nan=0.0, posinf=0.0, neginf=0.0)

        hp = np.asarray(h_prot_mean, dtype=np.float32).reshape(1, -1)
        hs = np.asarray(h_prot_std, dtype=np.float32).reshape(1, -1) if h_prot_std is not None else np.zeros_like(hp)
        # protein-centered site embedding eliminates global protein-family shortcuts
        hw = np.asarray(h_wt_site, dtype=np.float32).reshape(1, -1) - hp
        dh = np.asarray(dh_site, dtype=np.float32).reshape(1, -1)
        d3 = np.asarray(dh_3d, dtype=np.float32).reshape(1, -1)

        # 1. gbdt, pairwise within-gene rankers, and gene prior
        eps = 1e-5
        if self.version == "2.1":
            # v2.1: full SignFoldNet 3d k-nn transformer + 2,581-d full-spectrum gene prior + strict non-negative convex bayes fusion
            if self.gbdt.get("portable"):
                xs_gb = np.concatenate([
                    x_site_raw,
                    hw @ self.gbdt["svd_wt_comp"].T,
                    dh @ self.gbdt["svd_dh_comp"].T,
                    d3 @ self.gbdt["svd_3d_comp"].T,
                ], axis=1).astype(np.float32)

                p_path_gb = self.gbdt["clf_path_forest"].predict_proba_row(xs_gb)
                p_sl = self.gbdt["clf_site_lgb_forest"].predict_proba_row(xs_gb)
                l_path_gb = float(logit(np.clip(p_path_gb, eps, 1 - eps)))
                l_sl = float(logit(np.clip(p_sl, eps, 1 - eps)))
                l_sc = float(logit(np.clip(self.gbdt["clf_site_cat"].predict_proba(xs_gb, thread_count=1)[0, 1], eps, 1 - eps)))

                ps = np.where(self.gbdt["sc_pair_scale"] > 1e-8, self.gbdt["sc_pair_scale"], 1.0)
                xs_pair_s = np.clip((xs_gb - self.gbdt["sc_pair_mean"]) / ps, -6.0, 6.0).astype(np.float32)
                s_pr = float((xs_pair_s @ self.gbdt["lr_pair_w"])[0])
                s_cb = float(self.gbdt["cb_rank"].predict(xs_gb, thread_count=1)[0])
                s_zs = float(site_feat_dict.get("biophys_struct_gof_index_zs", 0.0))

                gs_scale = np.where(self.gbdt["sc_gp_scale"] > 1e-8, self.gbdt["sc_gp_scale"], 1.0)
                xg_s = np.clip((x_gene_raw - self.gbdt["sc_gp_mean"]) / gs_scale, -5.0, 5.0).astype(np.float32)
                hp_n = hp / np.maximum(np.linalg.norm(hp, axis=1, keepdims=True), 1e-6)
                hs_n = hs / np.maximum(np.linalg.norm(hs, axis=1, keepdims=True), 1e-6)
                z_gp = np.concatenate([xg_s * 0.25, hp_n, hs_n], axis=1)
                g_cb = np.concatenate([xg_s, np.concatenate([hp_n, hs_n], axis=1) @ self.gbdt["svd_gp_comp"].T], axis=1)
                p1 = float(expit((z_gp @ self.gbdt["lr_gp_strong_w"])[0] + self.gbdt["lr_gp_strong_b"][0]))
                p2 = float(expit((z_gp @ self.gbdt["lr_gp_med_w"])[0] + self.gbdt["lr_gp_med_b"][0]))
                p3 = float(self.gbdt["cat_gp"].predict_proba(g_cb, thread_count=1)[0, 1])
            else:
                xs_gb = np.concatenate([
                    x_site_raw,
                    self.gbdt["svd_wt"].transform(hw),
                    self.gbdt["svd_dh"].transform(dh),
                    self.gbdt["svd_3d"].transform(d3),
                ], axis=1).astype(np.float32)

                l_path_gb = float(logit(np.clip(self.gbdt["clf_path"].predict_proba(xs_gb)[0, 1], eps, 1 - eps)))
                l_sl = float(logit(np.clip(self.gbdt["clf_site_lgb"].predict_proba(xs_gb)[0, 1], eps, 1 - eps)))
                l_sc = float(logit(np.clip(self.gbdt["clf_site_cat"].predict_proba(xs_gb)[0, 1], eps, 1 - eps)))

                xs_pair_s = np.clip(self.gbdt["sc_pair"].transform(xs_gb), -6.0, 6.0).astype(np.float32)
                s_pr = float((xs_pair_s @ self.gbdt["lr_pair_w"])[0])
                s_cb = float(self.gbdt["cb_rank"].predict(xs_gb)[0])
                s_zs = float(site_feat_dict.get("biophys_struct_gof_index_zs", 0.0))

                xg_s = np.clip(self.gbdt["sc_gp"].transform(x_gene_raw), -5.0, 5.0).astype(np.float32)
                hp_n = hp / np.maximum(np.linalg.norm(hp, axis=1, keepdims=True), 1e-6)
                hs_n = hs / np.maximum(np.linalg.norm(hs, axis=1, keepdims=True), 1e-6)
                z_gp = np.concatenate([xg_s * 0.25, hp_n, hs_n], axis=1)
                g_cb = np.concatenate([xg_s, self.gbdt["svd_gp"].transform(np.concatenate([hp_n, hs_n], axis=1))], axis=1)
                p1 = float(self.gbdt["lr_gp_strong"].predict_proba(z_gp)[0, 1])
                p2 = float(self.gbdt["lr_gp_med"].predict_proba(z_gp)[0, 1])
                p3 = float(self.gbdt["cat_gp"].predict_proba(g_cb)[0, 1])
            l_gp = (
                0.40 * float(logit(np.clip(p1, eps, 1 - eps)))
                + 0.35 * float(logit(np.clip(p2, eps, 1 - eps)))
                + 0.25 * float(logit(np.clip(p3, eps, 1 - eps)))
            )
            p_gof_gene_prior = float(expit(l_gp))

            # 5-fold SignFoldNet 3d microenvironment neural ensemble
            t_hw = torch.from_numpy(hw).to(self.device)
            t_dh = torch.from_numpy(dh).to(self.device)
            t_d3 = torch.from_numpy(d3).to(self.device)
            t_hp = torch.from_numpy(hp).to(self.device)
            t_nd = torch.from_numpy(np.asarray(nbr_nodes, dtype=np.float32)[None, ...]).to(self.device)
            t_ed = torch.from_numpy(np.asarray(nbr_edges, dtype=np.float32)[None, ...]).to(self.device)
            t_mk = torch.from_numpy(np.asarray(nbr_mask, dtype=bool)[None, ...]).to(self.device)
            t_mp = t_nd[:, 0, :128]

            ls_nn_list, lp_nn_list = [], []
            with torch.inference_mode():
                for rec in self.nn_models:
                    sm, ss, gm, gs = rec["sc_site_mean"], rec["sc_site_scale"], rec["sc_gene_mean"], rec["sc_gene_scale"]
                    xs_n = np.clip((x_site_raw - sm) / np.where(ss > 1e-8, ss, 1.0), -6.0, 6.0).astype(np.float32)
                    xg_n = np.clip((x_gene_raw - gm) / np.where(gs > 1e-8, gs, 1.0), -6.0, 6.0).astype(np.float32)
                    out = rec["net"]({
                        "site_scalars": torch.from_numpy(xs_n).to(self.device),
                        "gene_scalars": torch.from_numpy(xg_n).to(self.device),
                        "h_wt_site": t_hw,
                        "dh_site": t_dh,
                        "dh_3d": t_d3,
                        "h_prot_mean": t_hp,
                        "nbr_nodes": t_nd,
                        "nbr_edges": t_ed,
                        "nbr_mask": t_mk,
                        "mpnn_site": t_mp,
                    })
                    ls_nn_list.append(float(out["logit_site"].item()))
                    lp_nn_list.append(float(out["logit_path"].item()))

            l_nn_s = float(np.mean(ls_nn_list))
            l_nn_p = float(np.mean(lp_nn_list))

            # strict non-negative convex hybrid fusion (zero negative sign-flips)
            raw_vec = np.array([l_nn_s, l_sl, l_sc, s_pr, s_cb, s_zs, l_gp], dtype=np.float64)
            mus = np.asarray(self.fusion["mus"], dtype=np.float64)
            sds = np.asarray(self.fusion["sds"], dtype=np.float64)
            z_vec = (raw_vec - mus) / np.maximum(sds, 1e-6)

            w_wg = np.asarray(self.fusion["w_wg"], dtype=np.float64)
            w_site = np.asarray(self.fusion["w_site"], dtype=np.float64)
            w_full = np.asarray(self.fusion["w_full"], dtype=np.float64)
            w_path = np.asarray(self.fusion["w_path"], dtype=np.float64)

            s_wg = float(z_vec[:6] @ w_wg)
            p_gof_wg = float(expit(float(self.fusion["aw"]) * s_wg + float(self.fusion["bw"])))
            l_site = float(z_vec[:6] @ w_site + float(self.fusion["b_site"]))
            p_gof_site = float(expit(l_site))
            p_gof_full = float(expit(float(np.array([l_site, z_vec[6]]) @ w_full + float(self.fusion["b_full"]))))
            p_path = float(expit(float(np.array([l_nn_p, l_path_gb]) @ w_path + float(self.fusion["b_path"]))))
        elif self.version.startswith("2"):
            xs_gb = np.concatenate([
                x_site_raw,
                self.gbdt["svd_hc"].transform(hw),
                self.gbdt["svd_dh"].transform(dh),
                self.gbdt["svd_3d"].transform(d3),
            ], axis=1).astype(np.float32)

            p_path_gb = float(self.gbdt["clf_path"].predict_proba(xs_gb)[0, 1])
            l_path_gb = float(logit(np.clip(p_path_gb, eps, 1 - eps)))
            l_sl = float(logit(np.clip(self.gbdt["clf_site_lgb"].predict_proba(xs_gb)[0, 1], eps, 1 - eps)))
            l_sc = float(logit(np.clip(self.gbdt["clf_site_cat"].predict_proba(xs_gb)[0, 1], eps, 1 - eps)))

            xs_pair_s = np.clip(self.gbdt["sc_pair"].transform(xs_gb), -6.0, 6.0).astype(np.float32)
            s_pr = float((xs_pair_s @ self.gbdt["lr_pair_w"])[0])
            s_cb = float(self.gbdt["cb_rank"].predict(xs_gb)[0])
            s_zs = float(site_feat_dict.get("biophys_struct_gof_index_zs", 0.0))

            # upgraded v2 multi-scale unseen-gene prior (rbf-svc + l2-logistic + svd-catboost)
            gp = self.gbdt["gp_v2"]
            xg_s = np.clip(gp["sc_g"].transform(x_gene_raw), -5.0, 5.0).astype(np.float32)
            hp_n = hp / np.maximum(np.linalg.norm(hp, axis=1, keepdims=True), 1e-6)
            hs_n = hs / np.maximum(np.linalg.norm(hs, axis=1, keepdims=True), 1e-6)
            z_gp = np.concatenate([xg_s * 0.22, hp_n, hs_n * 0.55], axis=1)
            g_cb = np.concatenate([xg_s, gp["svd_g"].transform(hp_n)], axis=1)
            p_svm = float(gp["svm_rbf"].predict_proba(z_gp)[0, 1])
            p_lr = float(gp["lr_l2"].predict_proba(z_gp)[0, 1])
            p_cb = float(gp["cb_g"].predict_proba(g_cb)[0, 1])
            l_gp = (
                0.40 * float(logit(np.clip(p_svm, eps, 1 - eps)))
                + 0.35 * float(logit(np.clip(p_lr, eps, 1 - eps)))
                + 0.25 * float(logit(np.clip(p_cb, eps, 1 - eps)))
            )
            p_gof_gene_prior = float(expit(l_gp))

            # 2. compact signfold-3d v2 5-fold ensemble with per-fold platt calibration
            t_nd = torch.from_numpy(np.asarray(nbr_nodes, dtype=np.float32)[None, ...]).to(self.device)
            t_ed = torch.from_numpy(np.asarray(nbr_edges, dtype=np.float32)[None, ...]).to(self.device)
            t_mk = torch.from_numpy(np.asarray(nbr_mask, dtype=bool)[None, ...]).to(self.device)
            ls_nn_cal, lp_nn_cal = [], []
            with torch.inference_mode():
                for rec in self.nn_models:
                    sm, ss = rec["sc_site_mean"], rec["sc_site_scale"]
                    xs_n = np.clip((x_site_raw - sm) / np.where(ss > 1e-8, ss, 1.0), -6.0, 6.0).astype(np.float32)
                    pk = rec["svd_pack"]
                    esm_raw = np.concatenate([
                        pk["svd_hc"].transform(hw),
                        pk["svd_dh"].transform(dh),
                        pk["svd_3d"].transform(d3),
                    ], axis=1).astype(np.float32)
                    esm_n = np.clip(pk["sc_esm"].transform(esm_raw), -6.0, 6.0).astype(np.float32)
                    out = rec["net"]({
                        "site_scalars": torch.from_numpy(xs_n).to(self.device),
                        "esm_svd": torch.from_numpy(esm_n).to(self.device),
                        "nbr_nodes": t_nd,
                        "nbr_edges": t_ed,
                        "nbr_mask": t_mk,
                    })
                    ws, bs = rec["platt_site"]
                    wp, bp = rec["platt_path"]
                    ls_nn_cal.append(float(ws * out["logit_site"].item() + bs))
                    lp_nn_cal.append(float(wp * out["logit_path"].item() + bp))

            l_nn_s = float(np.mean(ls_nn_cal))
            l_nn_p = float(np.mean(lp_nn_cal))

            # 3. strict non-negative convex hybrid fusion (zero sign-flips)
            raw_vec = np.array([l_nn_s, l_sl, l_sc, s_pr, s_cb, s_zs, l_gp], dtype=np.float64)
            mus = np.asarray(self.fusion["mus"], dtype=np.float64)
            sds = np.asarray(self.fusion["sds"], dtype=np.float64)
            z_vec = (raw_vec - mus) / np.maximum(sds, 1e-6)

            w_wg = np.asarray(self.fusion["w_wg"], dtype=np.float64)
            w_site = np.asarray(self.fusion["w_site"], dtype=np.float64)
            w_full = np.asarray(self.fusion["w_full"], dtype=np.float64)
            w_path = np.asarray(self.fusion["w_path"], dtype=np.float64)

            s_wg = float(z_vec[:6] @ w_wg)
            p_gof_wg = float(expit(float(self.fusion["aw"]) * s_wg + float(self.fusion["bw"])))
            l_site = float(z_vec[:6] @ w_site + float(self.fusion["b_site"]))
            p_gof_site = float(expit(l_site))
            p_gof_full = float(expit(float(np.array([l_site, s_wg, z_vec[6]]) @ w_full + float(self.fusion["b_full"]))))
            p_path = float(expit(float(np.array([l_nn_p, l_path_gb]) @ w_path + float(self.fusion["b_path"]))))
        else:
            xs_gb = np.concatenate([
                x_site_raw,
                self.gbdt["svd_wt"].transform(hw),
                self.gbdt["svd_dh"].transform(dh),
                self.gbdt["svd_3d"].transform(d3),
            ], axis=1).astype(np.float32)

            p_path_gb = float(self.gbdt["clf_path"].predict_proba(xs_gb)[0, 1])
            p_sl = float(self.gbdt["clf_site_lgb"].predict_proba(xs_gb)[0, 1])
            p_sc = float(self.gbdt["clf_site_cat"].predict_proba(xs_gb)[0, 1])
            l_sl = float(logit(np.clip(p_sl, eps, 1 - eps)))
            l_sc = float(logit(np.clip(p_sc, eps, 1 - eps)))

            xs_pair_s = np.clip(self.gbdt["sc_pair"].transform(xs_gb), -6.0, 6.0).astype(np.float32)
            s_pr = float((xs_pair_s @ self.gbdt["lr_pair_w"])[0])
            s_cb = float(self.gbdt["cb_rank"].predict(xs_gb)[0])
            s_zs = float(site_feat_dict.get("biophys_gof_index_zs", 0.0))
            pn = self.gbdt["pair_norm"]
            z_pr = (s_pr - pn["mu_pr"]) / pn["sd_pr"]
            z_cb = (s_cb - pn["mu_cb"]) / pn["sd_cb"]
            z_zs = (s_zs - pn["mu_zs"]) / pn["sd_zs"]

            p_pw = float(self.gbdt["cal_pw"].predict_proba(np.array([[z_pr, z_cb, z_zs]]))[0, 1])
            p_se = float(self.gbdt["cal_se"].predict_proba(np.array([[l_sl, l_sc, z_pr, z_cb, z_zs]]))[0, 1])
            l_pw_gb = float(logit(np.clip(p_pw, eps, 1 - eps)))
            l_site_gb = float(logit(np.clip(p_se, eps, 1 - eps)))

            xg_s = np.clip(self.gbdt["sc_gp"].transform(x_gene_raw), -5.0, 5.0).astype(np.float32)
            hp_n = hp / np.maximum(np.linalg.norm(hp, axis=1, keepdims=True), 1e-6)
            hs_n = hs / np.maximum(np.linalg.norm(hs, axis=1, keepdims=True), 1e-6)
            z_gp = np.concatenate([xg_s * 0.25, hp_n, hs_n], axis=1)
            g_cb = np.concatenate([xg_s, self.gbdt["svd_gp"].transform(np.concatenate([hp_n, hs_n], axis=1))], axis=1)
            p1 = float(self.gbdt["lr_gp_strong"].predict_proba(z_gp)[0, 1])
            p2 = float(self.gbdt["lr_gp_med"].predict_proba(z_gp)[0, 1])
            p3 = float(self.gbdt["cat_gp"].predict_proba(g_cb)[0, 1])
            l_gene_gb = (
                0.40 * float(logit(np.clip(p1, eps, 1 - eps)))
                + 0.35 * float(logit(np.clip(p2, eps, 1 - eps)))
                + 0.25 * float(logit(np.clip(p3, eps, 1 - eps)))
            )

            p_path_nn_list, l_site_nn_list, l_gene_nn_list = [], [], []
            t_hw = torch.from_numpy(hw).to(self.device)
            t_dh = torch.from_numpy(dh).to(self.device)
            t_d3 = torch.from_numpy(d3).to(self.device)
            t_hp = torch.from_numpy(hp).to(self.device)
            t_nd = torch.from_numpy(np.asarray(nbr_nodes, dtype=np.float32)[None, ...]).to(self.device)
            t_ed = torch.from_numpy(np.asarray(nbr_edges, dtype=np.float32)[None, ...]).to(self.device)
            t_mk = torch.from_numpy(np.asarray(nbr_mask, dtype=bool)[None, ...]).to(self.device)
            t_mp = t_nd[:, 0, :128]

            with torch.inference_mode():
                for rec in self.nn_models:
                    sm, ss, gm, gs = rec["sc_site_mean"], rec["sc_site_scale"], rec["sc_gene_mean"], rec["sc_gene_scale"]
                    xs_n = np.clip((x_site_raw - sm) / np.where(ss > 1e-8, ss, 1.0), -6.0, 6.0).astype(np.float32)
                    xg_n = np.clip((x_gene_raw - gm) / np.where(gs > 1e-8, gs, 1.0), -6.0, 6.0).astype(np.float32)
                    out = rec["net"]({
                        "site_scalars": torch.from_numpy(xs_n).to(self.device),
                        "gene_scalars": torch.from_numpy(xg_n).to(self.device),
                        "h_wt_site": t_hw,
                        "dh_site": t_dh,
                        "dh_3d": t_d3,
                        "h_prot_mean": t_hp,
                        "nbr_nodes": t_nd,
                        "nbr_edges": t_ed,
                        "nbr_mask": t_mk,
                        "mpnn_site": t_mp,
                    })
                    p_path_nn_list.append(float(torch.sigmoid(out["logit_path"]).item()))
                    l_site_nn_list.append(float(out["logit_site"].item()))
                    l_gene_nn_list.append(float(out["logit_gene"].item()))

            p_path_nn = float(np.mean(p_path_nn_list))
            l_site_nn = float(np.mean(l_site_nn_list))
            l_gene_nn = float(np.mean(l_gene_nn_list))

            wc, wi = self.fusion["wg_coef"], self.fusion["wg_intercept"]
            sc, si = self.fusion["site_coef"], self.fusion["site_intercept"]
            fc, fi = self.fusion["full_coef"], self.fusion["full_intercept"]

            p_path = float(expit(0.5 * logit(np.clip(p_path_nn, eps, 1 - eps)) + 0.5 * logit(np.clip(p_path_gb, eps, 1 - eps))))
            p_gof_wg = float(expit(wc[0] * l_site_nn + wc[1] * l_pw_gb + wi))
            p_gof_site = float(expit(sc[0] * l_site_nn + sc[1] * l_site_gb + sc[2] * l_pw_gb + si))
            p_gof_full = float(expit(fc[0] * l_site_nn + fc[1] * l_site_gb + fc[2] * l_pw_gb + fc[3] * l_gene_nn + fc[4] * l_gene_gb + fi))
            p_gof_gene_prior = float(expit(0.5 * l_gene_nn + 0.5 * l_gene_gb))

        # 4. mondrian conformal clinical safety decision
        cal_key = f"alpha_{alpha:.2f}"
        if cal_key not in self.calibrators:
            cal_key = sorted(self.calibrators.keys())[0]
        cal = self.calibrators[cal_key]
        if p_path < 0.35:
            call = "NEUTRAL"
        else:
            _, _, calls = cal.predict_sets(np.array([p_gof_full]))
            call = calls[0]

        p_neu = 1.0 - p_path
        p_gof = p_path * p_gof_full
        p_lof = p_path * (1.0 - p_gof_full)

        rationale = build_biophysical_rationale(site_feat_dict, ref_aa, alt_aa, pos)

        return {
            "gene": gene,
            "uniprot_id": uniprot_id,
            "variant": f"{ref_aa}{pos}{alt_aa}",
            "position": int(pos),
            "ref_aa": ref_aa,
            "alt_aa": alt_aa,
            "p_pathogenic": round(p_path, 4),
            "p_gof_within_gene": round(p_gof_wg, 4),
            "p_gof_site": round(p_gof_site, 4),
            "p_gof_full": round(p_gof_full, 4),
            "p_gof_gene_prior": round(p_gof_gene_prior, 4),
            "p_neutral": round(p_neu, 4),
            "p_lof": round(p_lof, 4),
            "p_gof": round(p_gof, 4),
            "conformal_alpha": float(cal.alpha),
            "conformal_call": call,
            "rationale": rationale,
            "biophysics": {
                k: round(float(site_feat_dict.get(k, 0.0)), 4)
                for k in [
                    "ddg_pred", "esm2_wt_llr", "resid_evol_minus_ddg_z", "rsa", "plddt",
                    "cn8", "gnm_hinge_strain_pct", "gnm_prs_eff_pct", "pocket_concavity_pct",
                    "allo_dh_distal", "allo_kl_distal", "mpnn_ctx_llr",
                ]
            },
        }

    def predict_variant(
        self,
        variant: str,
        gene: Optional[str] = None,
        uniprot_id: Optional[str] = None,
        pdb_path: Optional[str | Path] = None,
        sequence: Optional[str] = None,
        alpha: float = 0.10,
        prior_gof: Optional[float] = None,
        html_out: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """full end-to-end prediction for a novel missense variant from sequence + 3d pdb."""
        ref_aa, pos, alt_aa = parse_variant_string(variant)
        if sequence is None or (uniprot_id is None and pdb_path is None):
            uid, gsym, seq = resolve_uniprot_and_sequence(gene=gene, uniprot_id=uniprot_id, cache_dir=self.cache_dir)
            uniprot_id = uniprot_id or uid
            gene = gene or gsym
            sequence = sequence or seq
        else:
            gene = gene or (uniprot_id or "custom")
            uniprot_id = uniprot_id or gene

        if pos < 1 or pos > len(sequence):
            raise ValueError(f"position {pos} outside protein length {len(sequence)}")
        if sequence[pos - 1] != ref_aa:
            raise ValueError(
                f"reference mismatch at {gene} position {pos}: expected '{ref_aa}' but sequence has '{sequence[pos - 1]}'"
            )

        pdb_file = Path(pdb_path) if pdb_path else fetch_alphafold_pdb(uniprot_id, cache_dir=self.cache_dir)
        self._ensure_foundation_models()

        if self.version.startswith("3"):
            return self._predict_variant_v3(
                ref_aa=ref_aa, pos=pos, alt_aa=alt_aa, gene=gene,
                uniprot_id=uniprot_id, sequence=sequence, pdb_file=pdb_file,
                alpha=alpha, prior_gof=prior_gof, html_out=html_out,
            )

        # 1. extract 3d geometry, shrake-rupley rsa, gnm elastic network dynamics, and contact topology
        d3d = extract_protein_3d_features(pdb_file)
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

        r_map = {int(r): i for i, r in enumerate(d3d["resnums"])}
        if pos not in r_map:
            raise ValueError(f"residue {pos} not present in pdb '{pdb_file}'")
        ridx = r_map[pos]

        # 2. run vectorized thermompnn + proteinmpnn on pdb
        from protein_mpnn_utils import alt_parse_PDB, cat_neighbors_nodes, gather_nodes, tied_featurize
        from transfer_model import ALPHABET

        mut_pdb = alt_parse_PDB(str(pdb_file), "A")
        pdb_dict = mut_pdb[0]
        L_pdb = len(pdb_dict["seq"])
        tf_out = tied_featurize([pdb_dict], self.device, None, None, None, None, None, None, ca_only=False)
        X, S, mask, _, chain_M, chain_enc = tf_out[0], tf_out[1], tf_out[2], tf_out[3], tf_out[4], tf_out[5]
        residue_idx = tf_out[12]

        pm = self._thermo_model.prot_mpnn
        with torch.inference_mode():
            all_hid, mpnn_emb_s, _ = pm(X, S, mask, chain_M, residue_idx, chain_enc, None)
            mpnn_hid = torch.cat(all_hid[:self._thermo_model.num_final_layers], dim=-1)
            lin_all = torch.cat([mpnn_hid[0], mpnn_emb_s[0]], dim=-1)
            if self._thermo_model.lightattn:
                x_in = lin_all.unsqueeze(-1)
                o = self._thermo_model.light_attention.dropout(self._thermo_model.light_attention.feature_convolution(x_in))
                att = self._thermo_model.light_attention.attention_convolution(x_in)
                lin_all = (o * self._thermo_model.light_attention.softmax(att)).squeeze(-1)
            raw_ddg = self._thermo_model.ddg_out(self._thermo_model.both_out(lin_all).unsqueeze(-1)).squeeze(-1)
            wt_idx_t = S[0].long()
            ddg_mat = (raw_ddg - raw_ddg[torch.arange(L_pdb, device=self.device), wt_idx_t].unsqueeze(-1))[:, :20].float().cpu().numpy()

            E, E_idx = pm.features(X, mask, residue_idx, chain_enc)
            h_V_enc = torch.zeros((E.shape[0], E.shape[1], E.shape[-1]), device=self.device)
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
            self_i = torch.arange(L_pdb, device=self.device).view(1, L_pdb, 1)
            m_ns = (E_idx != self_i).float().unsqueeze(-1)
            m_1d = mask.view(1, L_pdb, 1, 1)
            h_ctx = h_V_enc
            for layer in pm.decoder_layers:
                h_ESV = (m_1d * m_ns) * cat_neighbors_nodes(h_ctx, h_ES, E_idx) + (m_1d * (1.0 - m_ns)) * h_EXV_zero
                h_ctx = layer(h_ctx, h_ESV, mask)
            logp_ctx = F.log_softmax(pm.W_out(h_ctx)[0], dim=-1)[:, :20].float().cpu().numpy()
            mpnn_node_emb = h_V_enc[0].float().cpu().numpy()

        mpnn_map = {a: i for i, a in enumerate(ALPHABET[:20])}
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

        dstab = {
            "resnums": d3d["resnums"][:L_pdb],
            "mpnn_emb": mpnn_node_emb,
            "ddg_site_mean": ddg_site_mean,
            "ddg_site_frac_destab": ddg_site_fd,
            "bb_entropy": bb_ent,
            "ctx_entropy": ctx_ent,
        }
        r3, ca3, cb3, frames3, node_feats3 = assemble_protein_node_matrix(d3d, dstab)
        nbr_nodes, nbr_edges, nbr_mask = extract_knn_subgraph(
            ridx, r3, ca3, cb3, frames3, node_feats3, cKDTree(cb3), k=K_NEIGHBORS
        )

        # 3. run full-length esm-2 wt profile (zero 1022-aa truncation) + matched-context mutant alloperturb-3d
        L_seq = len(sequence)
        w0 = 0 if L_seq <= 512 else max(0, min(L_seq - 512, int(round((pos - 1 - 256) / 256) * 256)))
        w1 = min(L_seq, w0 + 512)
        wt_sub = sequence[w0:w1]
        lp_i = pos - 1 - w0
        mut_sub = wt_sub[:lp_i] + alt_aa + wt_sub[lp_i + 1:]

        with torch.inference_mode():
            enc = self._esm_tok([wt_sub, mut_sub], return_tensors="pt", padding=True, add_special_tokens=True)
            enc = {k: v.to(self.device) for k, v in enc.items()}
            out = self._esm_model(**enc, output_hidden_states=True)
            Lw = len(wt_sub)
            h_wt = out.hidden_states[-1][0, 1:1 + Lw].float()
            h_mut = out.hidden_states[-1][1, 1:1 + Lw].float()
            lp_wt = F.log_softmax(out.logits[0, 1:1 + Lw].index_select(-1, self._esm_aa_ids).float(), dim=-1)
            lp_mut = F.log_softmax(out.logits[1, 1:1 + Lw].index_select(-1, self._esm_aa_ids).float(), dim=-1)

            # tile full sequence for long proteins (>512 aa) so global protein embeddings match training
            if L_seq <= 512:
                h_prot_mean = h_wt.mean(dim=0).cpu().numpy()
                h_prot_std = h_wt.std(dim=0).cpu().numpy()
            else:
                tiles = [sequence[s:min(L_seq, s + 512)] for s in range(0, L_seq, 512)]
                h_chunks = []
                for t_seq in tiles:
                    te = self._esm_tok([t_seq], return_tensors="pt", add_special_tokens=True)
                    te = {k: v.to(self.device) for k, v in te.items()}
                    to = self._esm_model(**te, output_hidden_states=True)
                    h_chunks.append(to.hidden_states[-1][0, 1:1 + len(t_seq)].float())
                h_full = torch.cat(h_chunks, dim=0)
                h_prot_mean = h_full.mean(dim=0).cpu().numpy()
                h_prot_std = h_full.std(dim=0).cpu().numpy()

        p_wt = torch.exp(lp_wt)
        dh = h_mut - h_wt
        dh_norms = torch.linalg.norm(dh, dim=-1)
        kl_vec = (p_wt * (lp_wt - lp_mut)).sum(dim=-1).clamp(min=0.0)

        ri_e, ai_e = AA_TO_IDX[ref_aa], AA_TO_IDX[alt_aa]
        wt_ids_w = torch.tensor([AA_TO_IDX.get(a, 0) for a in wt_sub], device=self.device)
        wt_lp_self = lp_wt[torch.arange(Lw, device=self.device), wt_ids_w]
        site_mean_llr_all = ((lp_wt.sum(dim=-1) - wt_lp_self) / 19.0) - wt_lp_self
        ent_wt = -(p_wt * lp_wt).sum(dim=-1)

        all_llr_mat = lp_wt - wt_lp_self.unsqueeze(-1)
        win_llr_med = float(all_llr_mat.median().item())
        win_llr_std = max(float(all_llr_mat.std().item()), 0.1)
        sm_np = site_mean_llr_all.cpu().numpy()
        en_np = ent_wt.cpu().numpy()
        sm_z, sm_pct = within_protein_normalize(sm_np)
        en_z, en_pct = within_protein_normalize(en_np)

        # 3d distance matrix inside window
        ca_map = {int(r): xyz for r, xyz in zip(d3d["resnums"], d3d["CA"])}
        coords = np.full((Lw, 3), np.nan, dtype=np.float32)
        for k in range(Lw):
            if (w0 + k + 1) in ca_map:
                coords[k] = ca_map[w0 + k + 1]
        vc = torch.tensor(~np.isnan(coords[:, 0]), device=self.device)
        ct = torch.tensor(np.nan_to_num(coords), device=self.device)
        dmat = torch.where(vc.unsqueeze(0) & vc.unsqueeze(1), torch.cdist(ct, ct), torch.full((Lw, Lw), 1e6, device=self.device))
        d_row = dmat[lp_i]
        s_sep = (torch.arange(Lw, device=self.device) - lp_i).abs()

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

        # assemble full site & gene feature dicts matching training schema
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

        # stability features
        ai_m, ri_m = mpnn_map[alt_aa], mpnn_map[ref_aa]
        ddg_v = float(ddg_mat[ridx, ai_m])
        all_ddg = ddg_mat.ravel()
        p_med = float(np.median(all_ddg))
        q75, q25 = np.percentile(all_ddg, [75, 25])
        p_sc = max((q75 - q25) / 1.349, float(np.std(all_ddg)), 0.1)
        ctx_llr_flat = (logp_ctx - ctx_wt_lp[:, None]).ravel()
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
            "mpnn_ctx_llr_z_prot": float(np.clip((ctx_llr - float(np.median(ctx_llr_flat))) / max(float(np.std(ctx_llr_flat)), 0.1), -6.0, 6.0)),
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

        # aligned zero-shot biophysical indices + 3d shell contrasts + orthogonal residuals
        ev_v = -wt_llr
        ev_vz = -site_feat["esm2_llr_z_prot"]
        ev_sz = -site_feat["esm2_site_mean_z"]
        ddg_z = site_feat["ddg_z_prot"]
        mild = float(np.exp(-0.5 * (max(ddg_v, 0.0) / 1.2) ** 2))
        site_feat.update({
            "biophys_gof_index_zs": (
                0.25 * site_feat["mpnn_ctx_llr_z_prot"]
                - 0.20 * ddg_z
                - 0.15 * site_feat["ddg_site_mean_z"]
                - 0.20 * site_feat["plddt_z"]
                + 0.10 * site_feat["rsa_z"]
                + 0.10 * site_feat["esm2_llr_z_prot"]
            ),
            "biophys_struct_gof_index_zs": (
                0.30 * site_feat["mpnn_ctx_llr_z_prot"]
                - 0.25 * ddg_z
                - 0.25 * site_feat["plddt_z"]
                + 0.10 * site_feat["rsa_z"]
                - 0.10 * site_feat["cn8_z"]
                + 0.10 * site_feat["bb_ent_z"]
            ),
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
            "prot_esm2_ent_mean": float(en_np.mean()),
            "prot_esm2_llr_mean": float(sm_np.mean()),
        }

        res = self.predict_from_precomputed_features(
            site_feat_dict=site_feat,
            gene_feat_dict=gene_feat,
            h_wt_site=h_wt[lp_i].cpu().numpy(),
            dh_site=dh[lp_i].cpu().numpy(),
            dh_3d=dh_3d_vec,
            h_prot_mean=h_prot_mean,
            h_prot_std=h_prot_std,
            nbr_nodes=nbr_nodes,
            nbr_edges=nbr_edges,
            nbr_mask=nbr_mask,
            ref_aa=ref_aa,
            pos=pos,
            alt_aa=alt_aa,
            gene=gene,
            uniprot_id=uniprot_id,
            alpha=alpha,
        )

        if html_out is not None:
            render_variant_html_report(res, pdb_file.read_text(), html_out)
            res["html_report"] = str(html_out)
        return res

    def _predict_variant_v3(
        self,
        ref_aa: str,
        pos: int,
        alt_aa: str,
        gene: str,
        uniprot_id: str,
        sequence: str,
        pdb_file: Path,
        alpha: float = 0.10,
        prior_gof: Optional[float] = None,
        html_out: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """compute all 6 signfold v3.0 biophysical modalities with per-protein disk caching."""
        from protein_mpnn_utils import alt_parse_PDB, cat_neighbors_nodes, gather_nodes, tied_featurize
        from transfer_model import ALPHABET

        mpnn_map = {a: i for i, a in enumerate(ALPHABET[:20])}

        # 1. 3d geometry, rsa, gnm, contact graph, and wild-type uniprot 3d functional-site distances
        d3d = extract_protein_3d_features(pdb_file)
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

        phys = fetch_uniprot_physical_sites(uniprot_id, cache_dir=self.cache_dir)
        up_site, up_prot = _compute_uniprot_3d_site_features(d3d["resnums"], d3d["CA"], phys)
        d3d.update(up_site)

        r3_map = {int(r): i for i, r in enumerate(d3d["resnums"])}
        if pos not in r3_map:
            raise ValueError(f"residue {pos} not present in pdb '{pdb_file}'")
        i3 = r3_map[pos]

        # 2. pesto 5-channel 3d quaternary interfaceome
        pesto_s, pesto_p = self._run_pesto_on_pdb(pdb_file, d3d["resnums"], d3d["CA"])

        # 3. vectorized thermompnn ddg + strictly masked-self proteinmpnn
        pdb_dict = alt_parse_PDB(str(pdb_file), "A")[0]
        L_pdb = len(pdb_dict["seq"])
        tf_out = tied_featurize([pdb_dict], self.device, None, None, None, None, None, None, ca_only=False)
        X, S, mask, _, chain_M, chain_enc = tf_out[0], tf_out[1], tf_out[2], tf_out[3], tf_out[4], tf_out[5]
        residue_idx = tf_out[12]

        pm = self._thermo_model.prot_mpnn
        with torch.inference_mode():
            all_hid, mpnn_emb_s, _ = pm(X, S, mask, chain_M, residue_idx, chain_enc, None)
            mpnn_hid = torch.cat(all_hid[:self._thermo_model.num_final_layers], dim=-1)
            lin_all = torch.cat([mpnn_hid[0], mpnn_emb_s[0]], dim=-1)
            if self._thermo_model.lightattn:
                x_in = lin_all.unsqueeze(-1)
                o = self._thermo_model.light_attention.dropout(self._thermo_model.light_attention.feature_convolution(x_in))
                att = self._thermo_model.light_attention.attention_convolution(x_in)
                lin_all = (o * self._thermo_model.light_attention.softmax(att)).squeeze(-1)
            raw_ddg = self._thermo_model.ddg_out(self._thermo_model.both_out(lin_all).unsqueeze(-1)).squeeze(-1)
            wt_idx_t = S[0].long()
            ddg_mat = (raw_ddg - raw_ddg[torch.arange(L_pdb, device=self.device), wt_idx_t].unsqueeze(-1))[:, :20].float().cpu().numpy()

            E, E_idx = pm.features(X, mask, residue_idx, chain_enc)
            h_V_enc = torch.zeros((E.shape[0], E.shape[1], E.shape[-1]), device=self.device)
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
            self_i = torch.arange(L_pdb, device=self.device).view(1, L_pdb, 1)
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

        # 4. full-length tiled esm-2 650m wt profile + protein mean/std embeddings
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
                enc = self._esm_tok([sequence[st:en]], return_tensors="pt", add_special_tokens=True)
                enc = {k: v.to(self.device) for k, v in enc.items()}
                out = self._esm_model(**enc, output_hidden_states=True)
                Lw = en - st
                h_sum[st:en] += out.hidden_states[-1][0, 1:1 + Lw].float().cpu().numpy()
                lp_sum[st:en] += F.log_softmax(out.logits[0, 1:1 + Lw].index_select(-1, self._esm_aa_ids).float(), dim=-1).cpu().numpy()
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

        esm_on_3d = np.array([esm_sm[int(r) - 1] if 1 <= int(r) <= L_seq else esm_med for r in d3d["resnums"]], dtype=np.float32)
        esm_sh8 = esm_on_3d.copy()
        for i, js in enumerate(tree_ca.query_ball_tree(tree_ca, r=8.0)):
            oth = [j for j in js if j != i]
            if oth:
                esm_sh8[i] = float(esm_on_3d[oth].mean())
        esm_sh8_z, _ = within_protein_normalize(esm_sh8)

        # 5. foldseek 3di + saprot 650m af2 (if foldseek binary available; graceful esm-2 fallback otherwise)
        sa_pack = self._run_saprot_on_pdb(pdb_file, d3d["resnums"], d3d["plddt"])

        # assemble exact site_feat & prot_feat dicts matching v3_02 schema
        ri_e, ai_e = AA_TO_IDX[ref_aa], AA_TO_IDX[alt_aa]
        ri_m, ai_m = mpnn_map[ref_aa], mpnn_map[alt_aa]
        ie = pos - 1
        is_ = min(i3, L_pdb - 1)

        site_feat: Dict[str, float] = {}
        for k, arr in d3d.items():
            if isinstance(arr, np.ndarray) and arr.ndim == 1 and len(arr) == len(d3d["resnums"]) and np.issubdtype(arr.dtype, np.number):
                site_feat[k] = float(arr[i3])
        site_feat["contrast_plddt_minus_shell8"] = site_feat["plddt"] - site_feat.get("plddt_shell8_mean", site_feat["plddt"])
        site_feat["contrast_rsa_minus_shell8"] = site_feat["rsa"] - site_feat.get("rsa_shell8_mean", site_feat["rsa"])
        for k, arr in pesto_s.items():
            site_feat[k] = float(arr[i3])

        ddg_v = float(ddg_mat[is_, ai_m])
        ddg_z = float(np.clip((ddg_v - ddg_med) / ddg_sc, -6.0, 6.0))
        bb_llr = float(logp_bb[is_, ai_m] - logp_bb[is_, ri_m])
        ctx_llr = float(logp_ctx[is_, ai_m] - logp_ctx[is_, ri_m])
        ctx_z = float(np.clip((ctx_llr - ctx_med) / ctx_std, -6.0, 6.0))
        site_feat.update({
            "ddg_pred": ddg_v, "ddg_abs": abs(ddg_v), "ddg_z_prot": ddg_z,
            "ddg_rel_site": ddg_v - float(ddg_site_mean[is_]),
            "ddg_site_mean": float(ddg_site_mean[is_]), "ddg_site_mean_z": float(dsm_z[is_]),
            "ddg_site_mean_pct": float(dsm_pct[is_]), "ddg_site_fd": float(ddg_site_fd[is_]),
            "ddg_shell8_z": float(ds8_z[is_]),
            "contrast_ddg_minus_shell8": float(ddg_site_mean[is_] - ddg_shell8[is_]),
            "mpnn_bb_llr": bb_llr, "mpnn_ctx_llr": ctx_llr, "mpnn_ctx_llr_z_prot": ctx_z,
            "mpnn_ctx_minus_bb": ctx_llr - bb_llr,
            "bb_ent_z": float(bbe_z[is_]), "ctx_ent_z": float(ctxe_z[is_]),
        })

        esm_llr = float(esm_lp[ie, ai_e] - esm_lp[ie, ri_e])
        esm_z = float(np.clip((esm_llr - esm_med) / esm_std, -6.0, 6.0))
        site_feat.update({
            "esm2_wt_llr": esm_llr, "esm2_llr_z_prot": esm_z,
            "esm2_site_mean_llr": float(esm_sm[ie]), "esm2_site_mean_z": float(esm_sm_z[ie]),
            "esm2_llr_rel_site": esm_llr - float(esm_sm[ie]),
            "esm2_ent": float(esm_ent[ie]), "esm2_ent_z": float(esm_ent_z[ie]),
            "esm2_shell8_z": float(esm_sh8_z[i3]), "esm2_site_minus_shell8": float(esm_sm[ie] - esm_sh8[i3]),
        })

        sa_prot_meta = {"prot_saprot_ent_mean": float(esm_ent.mean()), "prot_saprot_llr_mean": float(esm_sm.mean())}
        if sa_pack is not None and i3 < len(sa_pack[0]):
            sa_mlp, sa_flp, sa_ent, sa_sm = sa_pack
            sa_ent_z, _ = within_protein_normalize(sa_ent)
            sa_sm_z, _ = within_protein_normalize(sa_sm)
            sa_med, sa_std = float(np.median(sa_sm)), max(float(np.std(sa_sm)), 0.2)
            sa_on_3d = np.array([sa_sm[k] if k < len(sa_sm) else sa_med for k in range(len(d3d["resnums"]))], dtype=np.float32)
            sa_sh8 = sa_on_3d.copy()
            for i, js in enumerate(tree_ca.query_ball_tree(tree_ca, r=8.0)):
                oth = [j for j in js if j != i]
                if oth:
                    sa_sh8[i] = float(sa_on_3d[oth].mean())
            sa_sh8_z, _ = within_protein_normalize(sa_sh8)
            sa_llr = float(sa_mlp[i3, ai_e] - sa_mlp[i3, ri_e])
            sa_fllr = float(sa_flp[i3, ai_e] - sa_flp[i3, ri_e])
            sa_z = float(np.clip((sa_llr - sa_med) / sa_std, -6.0, 6.0))
            site_feat.update({
                "saprot_llr": sa_llr, "saprot_fixed3di_llr": sa_fllr, "saprot_llr_z_prot": sa_z,
                "saprot_site_mean_z": float(sa_sm_z[i3]), "saprot_llr_rel_site": sa_llr - float(sa_sm[i3]),
                "saprot_ent_z": float(sa_ent_z[i3]), "saprot_3di_shift": sa_llr - sa_fllr,
                "saprot_shell8_z": float(sa_sh8_z[i3]), "saprot_site_minus_shell8": float(sa_sm[i3] - sa_sh8[i3]),
            })
            sa_prot_meta = {"prot_saprot_ent_mean": float(sa_ent.mean()), "prot_saprot_llr_mean": float(sa_sm.mean())}
        else:
            site_feat.update({
                "saprot_llr": esm_llr, "saprot_fixed3di_llr": esm_llr, "saprot_llr_z_prot": esm_z,
                "saprot_site_mean_z": float(esm_sm_z[ie]), "saprot_llr_rel_site": 0.0,
                "saprot_ent_z": float(esm_ent_z[ie]), "saprot_3di_shift": 0.0,
                "saprot_shell8_z": float(esm_sh8_z[i3]), "saprot_site_minus_shell8": float(esm_sm[ie] - esm_sh8[i3]),
            })

        aa_f = compute_aa_substitution_features(ref_aa, alt_aa)
        site_feat.update(aa_f)
        mild = float(np.exp(-0.5 * (max(ddg_v, 0.0) / 1.2) ** 2))
        ev_neg = max(0.0, -esm_llr)
        sa_neg = max(0.0, -site_feat["saprot_llr"])
        site_feat.update({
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
                0.30 * ctx_z - 0.25 * ddg_z - 0.25 * site_feat["plddt_z"]
                + 0.10 * site_feat["rsa_z"] - 0.10 * site_feat["cn8_z"] + 0.10 * site_feat["bb_ent_z"]
            ),
        })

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

        res = self.predict_v3_from_features(
            site_feat_dict=site_feat,
            prot_feat_dict=prot_feat,
            h_prot_mean=h_prot_mean,
            h_prot_std=h_prot_std,
            ref_aa=ref_aa,
            pos=pos,
            alt_aa=alt_aa,
            gene=gene,
            uniprot_id=uniprot_id,
            alpha=alpha,
            prior_gof=prior_gof,
        )
        if html_out is not None:
            render_variant_html_report(res, pdb_file.read_text(), html_out)
            res["html_report"] = str(html_out)
        return res
