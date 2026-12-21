"""3d structural biophysics, elastic network dynamics, and amino acid deltas.

computes per-residue 3d geometry, shrake-rupley solvent accessibility,
gaussian network model (gnm) slow-mode dynamics and perturbation response
scanning (prs), 3d contact graph topology, and physicochemical deltas from
any alphafold or experimental pdb structure.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree

# standard 20 amino acid alphabet
AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")
AA_TO_IDX = {a: i for i, a in enumerate(AA_LIST)}

THREE_TO_ONE = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}

# tien et al. (2013) theoretical maximum solvent accessible surface area (angstrom^2)
MAX_ASA = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "E": 223.0, "Q": 225.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}

# kyte-doolittle hydropathy index
HYDROPATHY = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "E": -3.5, "Q": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}

# formal charge at physiological ph 7.4
CHARGE = {
    "A": 0.0, "R": 1.0, "N": 0.0, "D": -1.0, "C": 0.0,
    "E": -1.0, "Q": 0.0, "G": 0.0, "H": 0.1, "I": 0.0,
    "L": 0.0, "K": 1.0, "M": 0.0, "F": 0.0, "P": 0.0,
    "S": 0.0, "T": 0.0, "W": 0.0, "Y": 0.0, "V": 0.0,
}

# zamyatnin side-chain residue volume (angstrom^3)
VOLUME = {
    "A": 88.6, "R": 173.4, "N": 114.1, "D": 111.1, "C": 108.5,
    "E": 138.4, "Q": 143.8, "G": 60.1, "H": 153.2, "I": 166.7,
    "L": 166.7, "K": 168.6, "M": 162.9, "F": 189.9, "P": 112.7,
    "S": 89.0, "T": 116.1, "W": 227.8, "Y": 193.6, "V": 140.0,
}

# grantham polarity
POLARITY = {
    "A": 8.1, "R": 10.5, "N": 11.6, "D": 13.0, "C": 5.5,
    "E": 12.3, "Q": 10.5, "G": 9.0, "H": 10.4, "I": 5.2,
    "L": 4.9, "K": 11.3, "M": 5.7, "F": 5.2, "P": 8.0,
    "S": 9.2, "T": 8.6, "W": 5.4, "Y": 6.2, "V": 5.9,
}

# grantham composition
COMPOSITION = {
    "A": 0.00, "R": 0.65, "N": 1.33, "D": 1.38, "C": 2.75,
    "E": 0.92, "Q": 0.89, "G": 0.74, "H": 0.58, "I": 0.00,
    "L": 0.00, "K": 0.33, "M": 0.00, "F": 0.00, "P": 0.39,
    "S": 1.42, "T": 0.71, "W": 0.13, "Y": 0.20, "V": 0.00,
}

# grantham molecular volume scale (for exact grantham distance formula)
GRANTHAM_VOL = {
    "A": 31, "R": 124, "N": 56, "D": 54, "C": 55,
    "E": 83, "Q": 85, "G": 3, "H": 96, "I": 111,
    "L": 111, "K": 119, "M": 105, "F": 132, "P": 32.5,
    "S": 32, "T": 61, "W": 170, "Y": 136, "V": 84,
}

AROMATIC = {"F", "W", "Y", "H"}
HBOND_CAPACITY = {
    "A": 0, "R": 5, "N": 3, "D": 2, "C": 1, "E": 2, "Q": 3, "G": 0,
    "H": 2, "I": 0, "L": 0, "K": 3, "M": 0, "F": 0, "P": 0, "S": 2,
    "T": 2, "W": 1, "Y": 2, "V": 0,
}

# blosum62 substitution matrix rows in AA_LIST order (A C D E F G H I K L M N P Q R S T V W Y)
_BLOSUM62_MAT = np.array([
    [ 4,  0, -2, -1, -2,  0, -2, -1, -1, -1, -1, -2, -1, -1, -1,  1,  0,  0, -3, -2],
    [ 0,  9, -3, -4, -2, -3, -3, -1, -3, -1, -1, -3, -3, -3, -3, -1, -1, -1, -2, -2],
    [-2, -3,  6,  2, -3, -1, -1, -3, -1, -4, -3,  1, -1,  0, -2,  0, -1, -3, -4, -3],
    [-1, -4,  2,  5, -3, -2,  0, -3,  1, -3, -2,  0, -1,  2,  0,  0, -1, -2, -3, -2],
    [-2, -2, -3, -3,  6, -3, -1,  0, -3,  0,  0, -3, -4, -3, -3, -2, -2, -1,  1,  3],
    [ 0, -3, -1, -2, -3,  6, -2, -4, -2, -4, -3,  0, -2, -2, -2,  0, -2, -3, -2, -3],
    [-2, -3, -1,  0, -1, -2,  8, -3, -1, -3, -2,  1, -2,  0,  0, -1, -2, -3, -2,  2],
    [-1, -1, -3, -3,  0, -4, -3,  4, -3,  2,  1, -3, -3, -3, -3, -2, -1,  3, -3, -1],
    [-1, -3, -1,  1, -3, -2, -1, -3,  5, -2, -1,  0, -1,  1,  2,  0, -1, -2, -3, -2],
    [-1, -1, -4, -3,  0, -4, -3,  2, -2,  4,  2, -3, -3, -2, -2, -2, -1,  1, -2, -1],
    [-1, -1, -3, -2,  0, -3, -2,  1, -1,  2,  5, -2, -2,  0, -1, -1, -1,  1, -1, -1],
    [-2, -3,  1,  0, -3,  0,  1, -3,  0, -3, -2,  6, -2,  0,  0,  1,  0, -3, -4, -2],
    [-1, -3, -1, -1, -4, -2, -2, -3, -1, -3, -2, -2,  7, -1, -2, -1, -1, -2, -4, -3],
    [-1, -3,  0,  2, -3, -2,  0, -3,  1, -2,  0,  0, -1,  5,  1,  0, -1, -2, -2, -1],
    [-1, -3, -2,  0, -3, -2,  0, -3,  2, -2, -1,  0, -2,  1,  5, -1, -1, -3, -3, -2],
    [ 1, -1,  0,  0, -2,  0, -1, -2,  0, -2, -1,  1, -1,  0, -1,  4,  1, -2, -3, -2],
    [ 0, -1, -1, -1, -2, -2, -2, -1, -1, -1, -1,  0, -1, -1, -1,  1,  5,  0, -2, -2],
    [ 0, -1, -3, -2, -1, -3, -3,  3, -2,  1,  1, -3, -2, -2, -3, -2,  0,  4, -3, -1],
    [-3, -2, -4, -3,  1, -2, -2, -3, -3, -2, -1, -4, -4, -2, -3, -3, -2, -3, 11,  2],
    [-2, -2, -3, -2,  3, -3,  2, -1, -2, -1, -1, -2, -3, -1, -2, -2, -2, -1,  2,  7],
], dtype=np.float32)


def blosum62_score(ref: str, alt: str) -> float:
    """return blosum62 score for ref->alt amino acid substitution."""
    i = AA_TO_IDX.get(ref, -1)
    j = AA_TO_IDX.get(alt, -1)
    if i < 0 or j < 0:
        return 0.0
    return float(_BLOSUM62_MAT[i, j])


def grantham_distance(ref: str, alt: str) -> float:
    """return grantham physicochemical distance between two amino acids."""
    if ref not in COMPOSITION or alt not in COMPOSITION:
        return 0.0
    dc = COMPOSITION[ref] - COMPOSITION[alt]
    dp = POLARITY[ref] - POLARITY[alt]
    dv = GRANTHAM_VOL[ref] - GRANTHAM_VOL[alt]
    return float(math.sqrt(1.833 * dc * dc + 0.1018 * dp * dp + 0.000399 * dv * dv) * 50.723)


def compute_aa_substitution_features(ref: str, alt: str) -> Dict[str, float]:
    """compute physicochemical substitution descriptors for ref -> alt."""
    h_ref = HYDROPATHY.get(ref, 0.0)
    h_alt = HYDROPATHY.get(alt, 0.0)
    q_ref = CHARGE.get(ref, 0.0)
    q_alt = CHARGE.get(alt, 0.0)
    v_ref = VOLUME.get(ref, 120.0)
    v_alt = VOLUME.get(alt, 120.0)
    p_ref = POLARITY.get(ref, 8.0)
    p_alt = POLARITY.get(alt, 8.0)
    hb_ref = float(HBOND_CAPACITY.get(ref, 0))
    hb_alt = float(HBOND_CAPACITY.get(alt, 0))
    aro_ref = 1.0 if ref in AROMATIC else 0.0
    aro_alt = 1.0 if alt in AROMATIC else 0.0

    return {
        "aa_hydro_ref": h_ref,
        "aa_hydro_alt": h_alt,
        "aa_hydro_delta": h_alt - h_ref,
        "aa_hydro_abs_delta": abs(h_alt - h_ref),
        "aa_charge_ref": q_ref,
        "aa_charge_alt": q_alt,
        "aa_charge_delta": q_alt - q_ref,
        "aa_charge_abs_delta": abs(q_alt - q_ref),
        "aa_charge_reversal": 1.0 if (q_ref * q_alt < -0.5) else 0.0,
        "aa_charge_gain": 1.0 if (abs(q_ref) < 0.5 and abs(q_alt) >= 0.5) else 0.0,
        "aa_charge_loss": 1.0 if (abs(q_ref) >= 0.5 and abs(q_alt) < 0.5) else 0.0,
        "aa_vol_ref": v_ref,
        "aa_vol_alt": v_alt,
        "aa_vol_delta": v_alt - v_ref,
        "aa_vol_abs_delta": abs(v_alt - v_ref),
        "aa_pol_delta": p_alt - p_ref,
        "aa_pol_abs_delta": abs(p_alt - p_ref),
        "aa_hbond_delta": hb_alt - hb_ref,
        "aa_aro_ref": aro_ref,
        "aa_aro_alt": aro_alt,
        "aa_aro_delta": aro_alt - aro_ref,
        "aa_to_pro": 1.0 if alt == "P" else 0.0,
        "aa_from_pro": 1.0 if ref == "P" else 0.0,
        "aa_to_gly": 1.0 if alt == "G" else 0.0,
        "aa_from_gly": 1.0 if ref == "G" else 0.0,
        "aa_to_cys": 1.0 if alt == "C" else 0.0,
        "aa_from_cys": 1.0 if ref == "C" else 0.0,
        "aa_blosum62": blosum62_score(ref, alt),
        "aa_grantham": grantham_distance(ref, alt),
    }


def _dihedral(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """compute signed dihedral angle in radians for four 3d points."""
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    norm_b1 = np.linalg.norm(b1)
    if norm_b1 < 1e-6:
        return 0.0
    b1 = b1 / norm_b1
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = np.dot(v, w)
    y = np.dot(np.cross(b1, v), w)
    return float(math.atan2(y, x))


def parse_pdb_backbone_and_sasa(pdb_path: str | Path) -> Dict[str, np.ndarray]:
    """parse pdb coordinates, plddt, and exact shrake-rupley per-residue rsa.

    handles standard alphafold and experimental single-chain pdbs cleanly.
    """
    from Bio.PDB import PDBParser
    from Bio.PDB.SASA import ShrakeRupley

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("prot", str(pdb_path))
    model = next(structure.get_models())
    chain = next(model.get_chains())

    # compute shrake-rupley exact atomic sasa
    sr = ShrakeRupley(n_points=100)
    sr.compute(chain, level="R")

    resnums: List[int] = []
    aas: List[str] = []
    n_coords: List[np.ndarray] = []
    ca_coords: List[np.ndarray] = []
    c_coords: List[np.ndarray] = []
    cb_coords: List[np.ndarray] = []
    plddts: List[float] = []
    sasa_vals: List[float] = []
    rsa_vals: List[float] = []

    for res in chain.get_residues():
        hetflag, resseq, _ = res.id
        if hetflag != " ":
            continue
        resname = res.get_resname().strip()
        aa = THREE_TO_ONE.get(resname)
        if aa is None:
            continue
        if "CA" not in res or "N" not in res or "C" not in res:
            continue

        ca = res["CA"].get_coord().astype(np.float32)
        n_xyz = res["N"].get_coord().astype(np.float32)
        c_xyz = res["C"].get_coord().astype(np.float32)

        # use true cb if present, else reconstruct virtual cb for glycine
        if "CB" in res:
            cb = res["CB"].get_coord().astype(np.float32)
        else:
            b = ca - n_xyz
            c_vec = c_xyz - ca
            a = np.cross(b, c_vec)
            cb = (-0.58273431 * a + 0.56802827 * b - 0.54067466 * c_vec + ca).astype(np.float32)

        sasa = float(getattr(res, "sasa", 0.0))
        rsa = min(1.5, sasa / MAX_ASA.get(aa, 180.0))

        resnums.append(int(resseq))
        aas.append(aa)
        n_coords.append(n_xyz)
        ca_coords.append(ca)
        c_coords.append(c_xyz)
        cb_coords.append(cb)
        plddts.append(float(res["CA"].get_bfactor()))
        sasa_vals.append(sasa)
        rsa_vals.append(rsa)

    return {
        "resnums": np.array(resnums, dtype=np.int32),
        "aas": np.array(aas),
        "N": np.stack(n_coords, axis=0) if n_coords else np.zeros((0, 3), dtype=np.float32),
        "CA": np.stack(ca_coords, axis=0) if ca_coords else np.zeros((0, 3), dtype=np.float32),
        "C": np.stack(c_coords, axis=0) if c_coords else np.zeros((0, 3), dtype=np.float32),
        "CB": np.stack(cb_coords, axis=0) if cb_coords else np.zeros((0, 3), dtype=np.float32),
        "plddt": np.array(plddts, dtype=np.float32),
        "sasa": np.array(sasa_vals, dtype=np.float32),
        "rsa": np.array(rsa_vals, dtype=np.float32),
    }


def _compute_gnm_dynamics(ca: np.ndarray, cutoff: float = 10.0, n_modes: int = 10) -> Dict[str, np.ndarray]:
    """compute gaussian network model slow-mode mobility, hinge strain, and prs allostery."""
    L = len(ca)
    zeros = np.zeros(L, dtype=np.float32)
    if L < 15:
        return {
            "gnm_msf_slow": zeros,
            "gnm_hinge_strain": zeros,
            "gnm_mode1_amp": zeros,
            "gnm_prs_eff": zeros,
            "gnm_prs_sens": zeros,
        }

    # build sparse kirchhoff contact matrix with c-alpha cutoff
    tree = cKDTree(ca)
    pairs = tree.query_pairs(r=cutoff, output_type="ndarray")
    if len(pairs) == 0:
        return {
            "gnm_msf_slow": zeros,
            "gnm_hinge_strain": zeros,
            "gnm_mode1_amp": zeros,
            "gnm_prs_eff": zeros,
            "gnm_prs_sens": zeros,
        }

    # ensure sequential chain connectivity so graph stays connected
    seq_i = np.arange(L - 1, dtype=np.int32)
    seq_j = seq_i + 1
    rows = np.concatenate([pairs[:, 0], pairs[:, 1], seq_i, seq_j])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0], seq_j, seq_i])
    adj = sparse.coo_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(L, L)).tocsr()
    adj.data[:] = 1.0
    adj.setdiag(0.0)
    adj.eliminate_zeros()

    deg = np.asarray(adj.sum(axis=1)).ravel()
    kirchhoff = sparse.diags(deg, format="csr") - adj

    # compute smallest non-trivial eigenvalues via shift-invert around tiny negative shift
    k = min(n_modes + 2, L - 2)
    try:
        evals, evecs = eigsh(kirchhoff, k=k, sigma=-1e-4, which="LM", maxiter=2000, tol=1e-4)
    except Exception:
        try:
            evals, evecs = eigsh(kirchhoff, k=k, which="SM", maxiter=2000, tol=1e-3)
        except Exception:
            return {
                "gnm_msf_slow": zeros,
                "gnm_hinge_strain": zeros,
                "gnm_mode1_amp": zeros,
                "gnm_prs_eff": zeros,
                "gnm_prs_sens": zeros,
            }

    order = np.argsort(evals)
    evals = evals[order]
    evecs = evecs[:, order]

    # keep strictly positive non-trivial modes
    pos = evals > 1e-4
    evals = evals[pos][:n_modes]
    evecs = evecs[:, pos][:, :n_modes]
    if len(evals) == 0:
        return {
            "gnm_msf_slow": zeros,
            "gnm_hinge_strain": zeros,
            "gnm_mode1_amp": zeros,
            "gnm_prs_eff": zeros,
            "gnm_prs_sens": zeros,
        }

    inv_evals = 1.0 / evals
    # slow-mode mean square fluctuation: sum_k (u_ki^2 / lambda_k)
    msf = (evecs ** 2) @ inv_evals
    msf = msf / (np.median(msf) + 1e-8)

    # mode-1 amplitude (hinges have near-zero mode1 amplitude yet high neighbor shear)
    m1 = np.abs(evecs[:, 0])
    m1 = m1 / (np.median(m1) + 1e-8)

    # mechanical hinge strain: neighbor shear across top 3 slow modes
    n_h = min(3, evecs.shape[1])
    u_top = evecs[:, :n_h]
    # shear_i = mean_{j in N(i)} sum_k ((u_kj - u_ki)^2 / lambda_k)
    coo = adj.tocoo()
    diff_sq = ((u_top[coo.row] - u_top[coo.col]) ** 2) @ inv_evals[:n_h]
    strain = np.bincount(coo.row, weights=diff_sq, minlength=L) / np.maximum(deg, 1.0)
    strain = strain / (np.median(strain) + 1e-8)

    # perturbation response scanning (prs) in low-rank slow-mode covariance G = U diag(1/lambda) U^T
    # exact row-wise sum of squares: sum_j G_ij^2 = sum_k sum_m (u_ki u_mi / (lambda_k lambda_m)) * delta_km
    # since columns of U are orthonormal, sum_j G_ij^2 = sum_k (u_ki^2 / lambda_k^2)!!
    # and normalized prs effectiveness (row mean of G_ij^2 / G_ii^2) vs sensitivity (col mean)
    row_g2 = (evecs ** 2) @ (inv_evals ** 2)
    g_diag = np.maximum(msf * (np.median(msf) + 1e-8), 1e-8)
    prs_eff = row_g2 / (np.median(row_g2) + 1e-8)
    # sensitivity = how strongly residue i responds to perturbations averaged over source normalization
    prs_sens = np.sqrt(row_g2) / (np.sqrt(g_diag) + 1e-8)
    prs_sens = prs_sens / (np.median(prs_sens) + 1e-8)

    return {
        "gnm_msf_slow": np.log1p(np.maximum(msf, 0.0)).astype(np.float32),
        "gnm_hinge_strain": np.log1p(np.maximum(strain, 0.0)).astype(np.float32),
        "gnm_mode1_amp": np.log1p(np.maximum(m1, 0.0)).astype(np.float32),
        "gnm_prs_eff": np.log1p(np.maximum(prs_eff, 0.0)).astype(np.float32),
        "gnm_prs_sens": np.log1p(np.maximum(prs_sens, 0.0)).astype(np.float32),
    }


def _compute_contact_graph_topology(cb: np.ndarray, resnums: np.ndarray, cutoff: float = 8.0) -> Dict[str, np.ndarray]:
    """compute 3d contact graph clustering, closeness, betweenness, and pagerank."""
    L = len(cb)
    zeros = np.zeros(L, dtype=np.float32)
    if L < 5:
        return {
            "graph_clustering": zeros,
            "graph_closeness": zeros,
            "graph_betweenness": zeros,
            "graph_pagerank": zeros,
            "graph_long_range_ratio": zeros,
        }

    tree = cKDTree(cb)
    pairs = tree.query_pairs(r=cutoff, output_type="ndarray")
    adj_list: List[List[int]] = [[] for _ in range(L)]
    long_range = np.zeros(L, dtype=np.float32)
    total_deg = np.zeros(L, dtype=np.float32)

    for u, v in pairs:
        adj_list[u].append(v)
        adj_list[v].append(u)
        total_deg[u] += 1.0
        total_deg[v] += 1.0
        if abs(int(resnums[u]) - int(resnums[v])) >= 12:
            long_range[u] += 1.0
            long_range[v] += 1.0

    # ensure sequential backbone connectivity for shortest-path centrality
    for i in range(L - 1):
        if (i + 1) not in adj_list[i]:
            adj_list[i].append(i + 1)
            adj_list[i + 1].append(i)

    # local clustering coefficient via sparse A^3 diagonal
    rows = []
    cols = []
    for u, nbrs in enumerate(adj_list):
        for v in nbrs:
            rows.append(u)
            cols.append(v)
    A = sparse.coo_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(L, L)).tocsr()
    deg = np.asarray(A.sum(axis=1)).ravel()
    A2 = A @ A
    tri = np.asarray(A2.multiply(A).sum(axis=1)).ravel()
    clustering = np.where(deg >= 2, tri / np.maximum(deg * (deg - 1.0), 1.0), 0.0).astype(np.float32)

    # power-iteration pagerank on 3d contact graph (15 iterations)
    pr = np.full(L, 1.0 / L, dtype=np.float64)
    inv_deg = 1.0 / np.maximum(deg, 1.0)
    for _ in range(15):
        pr = 0.15 / L + 0.85 * (A @ (pr * inv_deg))
    pr = (pr * L).astype(np.float32)  # scale to mean 1.0 across proteins of varying length

    # fast brandes sampled betweenness & harmonic closeness (deterministic evenly spaced pivots)
    n_pivots = min(L, 48)
    pivots = np.linspace(0, L - 1, n_pivots, dtype=int)
    betweenness = np.zeros(L, dtype=np.float64)
    closeness = np.zeros(L, dtype=np.float64)

    from collections import deque
    for s in pivots:
        stack: List[int] = []
        pred: List[List[int]] = [[] for _ in range(L)]
        sigma = np.zeros(L, dtype=np.float64)
        sigma[s] = 1.0
        dist = np.full(L, -1, dtype=np.int32)
        dist[s] = 0
        q = deque([int(s)])
        while q:
            v = q.popleft()
            stack.append(v)
            dv = dist[v]
            for w in adj_list[v]:
                if dist[w] < 0:
                    q.append(w)
                    dist[w] = dv + 1
                if dist[w] == dv + 1:
                    sigma[w] += sigma[v]
                    pred[w].append(v)
        # harmonic closeness accumulation from pivot s
        valid = dist > 0
        closeness[valid] += 1.0 / dist[valid]
        # brandes back-propagation
        delta = np.zeros(L, dtype=np.float64)
        while stack:
            w = stack.pop()
            sw = sigma[w]
            if sw > 0:
                coeff = (1.0 + delta[w]) / sw
                for v in pred[w]:
                    delta[v] += sigma[v] * coeff
            if w != s:
                betweenness[w] += delta[w]

    # normalize by pivot count and protein size so values are comparable across lengths
    scale = (L / max(n_pivots, 1)) / max((L - 1) * (L - 2), 1)
    betweenness = (betweenness * scale * L).astype(np.float32)
    closeness = (closeness / max(n_pivots, 1)).astype(np.float32)
    long_range_ratio = (long_range / np.maximum(total_deg, 1.0)).astype(np.float32)

    return {
        "graph_clustering": clustering,
        "graph_closeness": closeness,
        "graph_betweenness": np.log1p(np.maximum(betweenness, 0.0)).astype(np.float32),
        "graph_pagerank": pr,
        "graph_long_range_ratio": long_range_ratio,
    }


def extract_protein_3d_features(pdb_path: str | Path) -> Dict[str, np.ndarray]:
    """compute full per-residue 3d structural, dynamical, and topological features for one pdb."""
    parsed = parse_pdb_backbone_and_sasa(pdb_path)
    resnums = parsed["resnums"]
    ca = parsed["CA"]
    cb = parsed["CB"]
    n_xyz = parsed["N"]
    c_xyz = parsed["C"]
    plddt = parsed["plddt"]
    rsa = parsed["rsa"]
    sasa = parsed["sasa"]
    L = len(resnums)

    if L == 0:
        return parsed

    # 1. multi-shell contact counts (cb) and long-range tertiary contacts
    tree_cb = cKDTree(cb)
    cn6 = np.zeros(L, dtype=np.float32)
    cn8 = np.zeros(L, dtype=np.float32)
    cn10 = np.zeros(L, dtype=np.float32)
    cn12 = np.zeros(L, dtype=np.float32)
    cn15 = np.zeros(L, dtype=np.float32)
    cn8_long = np.zeros(L, dtype=np.float32)
    cn12_long = np.zeros(L, dtype=np.float32)
    hse_up = np.zeros(L, dtype=np.float32)
    hse_down = np.zeros(L, dtype=np.float32)
    dir_occlusion = np.zeros(L, dtype=np.float32)
    plddt_shell8_mean = np.zeros(L, dtype=np.float32)
    plddt_shell8_std = np.zeros(L, dtype=np.float32)
    rsa_shell8_mean = np.zeros(L, dtype=np.float32)

    # side-chain direction unit vectors (ca -> cb)
    sc_vec = cb - ca
    sc_norm = np.linalg.norm(sc_vec, axis=1, keepdims=True)
    sc_unit = sc_vec / np.maximum(sc_norm, 1e-6)

    nbrs15 = tree_cb.query_ball_tree(tree_cb, r=15.0)
    for i, js in enumerate(nbrs15):
        if len(js) <= 1:
            plddt_shell8_mean[i] = plddt[i]
            rsa_shell8_mean[i] = rsa[i]
            continue
        js_arr = np.array([j for j in js if j != i], dtype=np.int32)
        diff = cb[js_arr] - cb[i]
        dists = np.linalg.norm(diff, axis=1)
        seq_sep = np.abs(resnums[js_arr] - resnums[i])

        m6 = dists <= 6.0
        m8 = dists <= 8.0
        m10 = dists <= 10.0
        m12 = dists <= 12.0

        cn6[i] = float(m6.sum())
        cn8[i] = float(m8.sum())
        cn10[i] = float(m10.sum())
        cn12[i] = float(m12.sum())
        cn15[i] = float(len(js_arr))
        cn8_long[i] = float((m8 & (seq_sep >= 12)).sum())
        cn12_long[i] = float((m12 & (seq_sep >= 12)).sum())

        # half-sphere exposure within 12 angstrom sphere
        if m12.any():
            d12 = diff[m12]
            proj = d12 @ sc_unit[i]
            hse_up[i] = float((proj >= 0).sum())
            hse_down[i] = float((proj < 0).sum())
            # vector-sum occlusion (0=buried isotropic, 1=exposed convex tip, mid=concave pocket)
            u12 = d12 / np.maximum(dists[m12, None], 1e-6)
            dir_occlusion[i] = float(np.linalg.norm(u12.mean(axis=0)))

        # local 3d microenvironment plddt and rsa statistics
        if m8.any():
            p8 = plddt[js_arr[m8]]
            plddt_shell8_mean[i] = float(p8.mean())
            plddt_shell8_std[i] = float(p8.std())
            rsa_shell8_mean[i] = float(rsa[js_arr[m8]].mean())
        else:
            plddt_shell8_mean[i] = plddt[i]
            rsa_shell8_mean[i] = rsa[i]

    # 2. exact depth to exposed surface (rsa > 0.25) and distance to protein centroid
    surf_mask = rsa > 0.25
    if surf_mask.any():
        surf_tree = cKDTree(cb[surf_mask])
        depth_to_surface, _ = surf_tree.query(cb, k=1)
        depth_to_surface = depth_to_surface.astype(np.float32)
    else:
        depth_to_surface = np.zeros(L, dtype=np.float32)

    centroid = ca.mean(axis=0, keepdims=True)
    dist_centroid = np.linalg.norm(ca - centroid, axis=1)
    rg = float(np.sqrt(np.mean(dist_centroid ** 2)) + 1e-6)
    dist_centroid_norm = (dist_centroid / rg).astype(np.float32)

    # concave pocket score: solvent accessible yet densely surrounded in 12a bowl
    pocket_concavity = (np.clip(rsa, 0.0, 1.0) * (1.0 - dir_occlusion) * (cn12 / (np.median(cn12) + 1.0))).astype(np.float32)

    # 3. backbone phi/psi dihedrals and local secondary structure proxy (pure geometry)
    phi = np.zeros(L, dtype=np.float32)
    psi = np.zeros(L, dtype=np.float32)
    is_helix = np.zeros(L, dtype=np.float32)
    is_sheet = np.zeros(L, dtype=np.float32)
    is_coil = np.ones(L, dtype=np.float32)
    for i in range(L):
        if i > 0 and resnums[i] - resnums[i - 1] == 1:
            phi[i] = _dihedral(c_xyz[i - 1], n_xyz[i], ca[i], c_xyz[i])
        if i < L - 1 and resnums[i + 1] - resnums[i] == 1:
            psi[i] = _dihedral(n_xyz[i], ca[i], c_xyz[i], n_xyz[i + 1])
        phi_deg = math.degrees(phi[i])
        psi_deg = math.degrees(psi[i])
        # standard ramachandran alpha-helix and beta-strand basins
        if -100.0 <= phi_deg <= -30.0 and -75.0 <= psi_deg <= -5.0:
            is_helix[i] = 1.0
            is_coil[i] = 0.0
        elif -170.0 <= phi_deg <= -70.0 and (psi_deg >= 85.0 or psi_deg <= -150.0):
            is_sheet[i] = 1.0
            is_coil[i] = 0.0

    # 4. sequence-window plddt gradients (captures order-disorder regulatory boundaries)
    plddt_w5 = np.zeros(L, dtype=np.float32)
    plddt_w15 = np.zeros(L, dtype=np.float32)
    plddt_grad = np.zeros(L, dtype=np.float32)
    for i in range(L):
        lo5, hi5 = max(0, i - 5), min(L, i + 6)
        lo15, hi15 = max(0, i - 15), min(L, i + 16)
        plddt_w5[i] = float(plddt[lo5:hi5].mean())
        plddt_w15[i] = float(plddt[lo15:hi15].mean())
        plddt_grad[i] = float(plddt[lo15:hi15].std())

    # 5. gnm elastic network dynamics and prs allostery
    gnm = _compute_gnm_dynamics(ca)

    # 6. 3d contact graph topology
    topo = _compute_contact_graph_topology(cb, resnums)

    # relative sequence position (n-terminus / c-terminus regulatory tails)
    rel_pos = (np.arange(L, dtype=np.float32) / max(L - 1, 1))
    dist_termini = np.minimum(rel_pos, 1.0 - rel_pos).astype(np.float32)

    out = {
        "resnums": resnums,
        "aas": parsed["aas"],
        "CA": ca,
        "CB": cb,
        "N": n_xyz,
        "C": c_xyz,
        "plddt": plddt,
        "plddt_w5": plddt_w5,
        "plddt_w15": plddt_w15,
        "plddt_grad": plddt_grad,
        "plddt_shell8_mean": plddt_shell8_mean,
        "plddt_shell8_std": plddt_shell8_std,
        "sasa": sasa,
        "rsa": rsa,
        "rsa_shell8_mean": rsa_shell8_mean,
        "cn6": cn6,
        "cn8": cn8,
        "cn10": cn10,
        "cn12": cn12,
        "cn15": cn15,
        "cn8_long": cn8_long,
        "cn12_long": cn12_long,
        "hse_up": hse_up,
        "hse_down": hse_down,
        "hse_ratio": (hse_up / np.maximum(hse_up + hse_down, 1.0)).astype(np.float32),
        "dir_occlusion": dir_occlusion,
        "depth_to_surface": depth_to_surface,
        "dist_centroid_norm": dist_centroid_norm,
        "pocket_concavity": pocket_concavity,
        "phi_sin": np.sin(phi).astype(np.float32),
        "phi_cos": np.cos(phi).astype(np.float32),
        "psi_sin": np.sin(psi).astype(np.float32),
        "psi_cos": np.cos(psi).astype(np.float32),
        "is_helix": is_helix,
        "is_sheet": is_sheet,
        "is_coil": is_coil,
        "rel_pos": rel_pos,
        "dist_termini": dist_termini,
        "protein_len": np.full(L, float(L), dtype=np.float32),
        **gnm,
        **topo,
    }
    return out


def within_protein_normalize(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """compute gene-invariant within-protein robust z-score and percentile rank."""
    x = np.asarray(arr, dtype=np.float64)
    if len(x) <= 1:
        return np.zeros_like(x, dtype=np.float32), np.full_like(x, 0.5, dtype=np.float32)
    med = np.nanmedian(x)
    q75, q25 = np.nanpercentile(x, [75, 25])
    iqr = (q75 - q25) / 1.349  # match std for normal distribution
    std = np.nanstd(x)
    scale = iqr if iqr > 1e-6 else (std if std > 1e-6 else 1.0)
    z = np.clip((x - med) / scale, -6.0, 6.0).astype(np.float32)
    # fractional rank percentile in [0, 1]
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64) / max(len(x) - 1, 1)
    return z, ranks.astype(np.float32)
