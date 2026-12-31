"""variant notation, protein records and cached structure annotations."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import requests
from scipy.spatial import cKDTree

from signfold.biophysics import AA_TO_IDX
from signfold.paths import DEFAULT_CACHE_DIR


def parse_variant_string(variant: str) -> tuple[str, int, str]:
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
    gene: str | None = None,
    uniprot_id: str | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> tuple[str, str, str]:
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
    gsym = parts[1].split()[0].strip() if parts[1].strip() else (gene or uid)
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
) -> dict[str, list[list[int]]]:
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
    phys_feats: dict[str, list[list[int]]] = {}
    try:
        r = requests.get(
            f"https://rest.uniprot.org/uniprotkb/{uniprot_id}.json",
            params={"fields": fields},
            timeout=30,
        )
        if r.status_code == 200:
            entry = r.json()
            topo_ext: list[list[int]] = []
            topo_cyt: list[list[int]] = []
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
    phys: dict[str, list[list[int]]],
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """compute per-residue flags and exact 3d euclidean distances to wild-type physical sites."""
    L = len(resnums)
    r_to_i = {int(r): i for i, r in enumerate(resnums)}

    def range_indices(types: list[str]) -> np.ndarray:
        idxs = set()
        for t in types:
            for s, e in phys.get(t, []):
                for p in range(int(s), int(e) + 1):
                    if p in r_to_i:
                        idxs.add(r_to_i[p])
        return np.array(sorted(idxs), dtype=np.int32)

    def dist_and_flag(idxs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    is_ext = np.zeros(L, dtype=np.float32)
    is_ext[ext_i] = 1.0
    is_cyt = np.zeros(L, dtype=np.float32)
    is_cyt[cyt_i] = 1.0
    is_coil = np.zeros(L, dtype=np.float32)
    is_coil[coil_i] = 1.0
    is_dom = np.zeros(L, dtype=np.float32)
    is_dom[dom_i] = 1.0
    is_sig = np.zeros(L, dtype=np.float32)
    is_sig[sig_i] = 1.0
    is_mot = np.zeros(L, dtype=np.float32)
    is_mot[mot_i] = 1.0

    any_func = (
        np.unique(np.concatenate([act_i, bind_i, dis_i, ptm_i, dna_i]))
        if any(len(a) > 0 for a in [act_i, bind_i, dis_i, ptm_i, dna_i])
        else np.array([], dtype=np.int32)
    )
    _, d_any_func, n8_any_func = dist_and_flag(any_func)

    bounds = []
    for s, e in phys.get("Domain", []):
        bounds.extend([int(s), int(e)])
    if bounds:
        b_arr = np.array(bounds, dtype=np.float32)
        d_dom_b = np.clip(
            np.min(np.abs(resnums[:, None].astype(np.float32) - b_arr[None, :]), axis=1), 0.0, 200.0
        ).astype(np.float32)
    else:
        d_dom_b = np.full(L, 200.0, dtype=np.float32)

    site_dict = {
        "up_is_act": is_act,
        "up_dist3d_act": d_act,
        "up_near8_act": n8_act,
        "up_is_bind": is_bind,
        "up_dist3d_bind": d_bind,
        "up_near8_bind": n8_bind,
        "up_is_disulf": is_dis,
        "up_dist3d_disulf": d_dis,
        "up_near8_disulf": n8_dis,
        "up_is_ptm": is_ptm,
        "up_dist3d_ptm": d_ptm,
        "up_near8_ptm": n8_ptm,
        "up_is_tm": is_tm,
        "up_dist3d_tm": d_tm,
        "up_is_dna_znf": is_dna,
        "up_dist3d_dna_znf": d_dna,
        "up_is_extracell": is_ext,
        "up_is_cytoplasm": is_cyt,
        "up_is_coiled": is_coil,
        "up_is_domain": is_dom,
        "up_is_sig_propep": is_sig,
        "up_is_motif_reg": is_mot,
        "up_dist3d_any_func": d_any_func,
        "up_near8_any_func": n8_any_func,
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
