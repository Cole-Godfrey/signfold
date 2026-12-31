"""shared, lazily loaded feature models for the live prediction path."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from signfold.biophysics import (
    AA_LIST,
    AA_TO_IDX,
    extract_protein_3d_features,
    within_protein_normalize,
)


def normalized_structure(pdb_file: Path) -> dict[str, np.ndarray]:
    """apply the same per-protein normalization to both checkpoint formats."""
    d3d = extract_protein_3d_features(pdb_file)
    norm_keys = [
        "plddt",
        "plddt_grad",
        "rsa",
        "rsa_shell8_mean",
        "cn8",
        "cn12",
        "cn8_long",
        "hse_ratio",
        "dir_occlusion",
        "depth_to_surface",
        "dist_centroid_norm",
        "pocket_concavity",
        "gnm_msf_slow",
        "gnm_hinge_strain",
        "gnm_prs_eff",
        "gnm_prs_sens",
        "graph_clustering",
        "graph_closeness",
        "graph_betweenness",
        "graph_pagerank",
        "graph_long_range_ratio",
    ]
    for k in norm_keys:
        z, pct = within_protein_normalize(d3d[k])
        d3d[f"{k}_z"] = z
        d3d[f"{k}_pct"] = pct
    return d3d


class ProteinProfile(NamedTuple):
    alphabet: dict[str, int]
    indices: np.ndarray
    ddg: np.ndarray
    backbone: np.ndarray
    context: np.ndarray
    nodes: torch.Tensor


class FeatureExtractor:
    """keep external model state separate from the trained signfold weights."""

    def __init__(self, cache_dir: str | Path, thermompnn_dir: Path | str | None, device: str | None):
        self.cache_dir = Path(cache_dir)

        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        self.thermompnn_dir = Path(thermompnn_dir) if thermompnn_dir else self._find_thermompnn_dir()
        self._thermo_model = None
        self._pesto_model = None
        self._saprot_tok = None
        self._saprot_model = None
        self._saprot_aa_3di_ids = None
        self._esm_tok = None
        self._esm_model = None
        self._esm_aa_ids = None

    def _find_thermompnn_dir(self) -> Path | None:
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
        # precomputed predictions and verification don't need a writable cache.
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if self._thermo_model is None:
            if self.thermompnn_dir is None:
                # clone lightweight thermompnn repo into cache automatically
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

            cfg = OmegaConf.create(
                {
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
                }
            )
            tm = TransferModel(cfg)
            ckpt = torch.load(
                self.thermompnn_dir / "models" / "thermoMPNN_default.pt", map_location="cpu", weights_only=False
            )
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
    ) -> tuple[dict[str, np.ndarray], dict[str, float]]:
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
                subprocess.run(
                    ["git", "clone", "--depth", "1", "https://github.com/LBM-EPFL/PeSTo.git", str(pesto_root)],
                    check=True,
                )
            save_path = pesto_root / "model" / "save" / "i_v4_1_2021-09-07_11-21"
            for p in (str(pesto_root), str(save_path)):
                if p not in sys.path:
                    sys.path.insert(0, p)

            from config import config_model
            from model import Model as PeSToModel
            from src.data_encoding import (
                encode_features,
                encode_structure,
                extract_topology,
            )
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
            run_dev = (
                self.device if (self.device.type == "cuda" and st["xyz"].shape[0] <= 24000) else torch.device("cpu")
            )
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
                "pesto_any_max": p_any,
                "pesto_nonprot_max": p_nonprot,
                "pesto_any_shell8": shell8.max(axis=1),
                "pesto_any_z": az,
                "pesto_any_pct": ap,
                "pesto_nonprot_z": nz,
                "pesto_nonprot_pct": npct,
            }
            out_p = {
                "prot_pesto_any_mean": float(p_any.mean()),
                "prot_pesto_any_frac50": float((p_any >= 0.5).mean()),
            }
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
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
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
                subprocess.run(
                    [fs_bin, "structureto3didescriptor", str(pdb_file), str(out_tsv), "-v", "0"], check=True
                )
                line = out_tsv.read_text().strip().splitlines()[0]
                parts = line.split("\t")
                fs_aa, fs_3di = parts[1], parts[2].lower()

            if self._saprot_model is None:
                from transformers import AutoModelForMaskedLM, AutoTokenizer

                sname = "westlake-repl/SaProt_650M_AF2"
                self._saprot_tok = AutoTokenizer.from_pretrained(sname)
                dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
                self._saprot_model = (
                    AutoModelForMaskedLM.from_pretrained(sname, torch_dtype=dtype).to(self.device).eval()
                )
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
                    logits = self._saprot_model(**enc).logits[0, 1 : 1 + (en - st)].float()
                    lp_v = F.log_softmax(logits, dim=-1)
                    sub_lp = lp_v[:, self._saprot_aa_3di_ids]
                    m_lp = F.log_softmax(torch.logsumexp(sub_lp, dim=-1), dim=-1).cpu().numpy()
                    s_cols = torch.tensor(
                        [s3di_to_col[masked_3di[st + k]] for k in range(en - st)], device=self.device
                    )
                    f_lp = (
                        F.log_softmax(sub_lp[torch.arange(en - st, device=self.device), :, s_cols], dim=-1)
                        .cpu()
                        .numpy()
                    )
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

    def _protein_profile(self, pdb_file: Path) -> ProteinProfile:
        """compute the shared protein profile once per live prediction."""
        from protein_mpnn_utils import (
            alt_parse_PDB,
            cat_neighbors_nodes,
            gather_nodes,
            tied_featurize,
        )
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
            mpnn_hid = torch.cat(all_hid[: self._thermo_model.num_final_layers], dim=-1)
            lin_all = torch.cat([mpnn_hid[0], mpnn_emb_s[0]], dim=-1)
            if self._thermo_model.lightattn:
                x_in = lin_all.unsqueeze(-1)
                o = self._thermo_model.light_attention.dropout(
                    self._thermo_model.light_attention.feature_convolution(x_in)
                )
                att = self._thermo_model.light_attention.attention_convolution(x_in)
                lin_all = (o * self._thermo_model.light_attention.softmax(att)).squeeze(-1)
            raw_ddg = self._thermo_model.ddg_out(self._thermo_model.both_out(lin_all).unsqueeze(-1)).squeeze(-1)
            wt_idx_t = S[0].long()
            ddg_mat = (
                (raw_ddg - raw_ddg[torch.arange(L_pdb, device=self.device), wt_idx_t].unsqueeze(-1))[:, :20]
                .float()
                .cpu()
                .numpy()
            )

            E, E_idx = pm.features(X, mask, residue_idx, chain_enc)
            h_V_enc = torch.zeros((E.shape[0], E.shape[1], E.shape[-1]), device=self.device)
            h_E = pm.W_e(E)
            m_att = mask.unsqueeze(-1) * gather_nodes(mask.unsqueeze(-1), E_idx).squeeze(-1)
            for layer in pm.encoder_layers:
                h_V_enc, h_E = layer(h_V_enc, h_E, E_idx, mask, m_att)

            h_EXV_zero = cat_neighbors_nodes(
                h_V_enc, cat_neighbors_nodes(torch.zeros_like(h_V_enc), h_E, E_idx), E_idx
            )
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
        mpnn_map = {a: i for i, a in enumerate(ALPHABET[:20])}
        wt_i_arr = np.clip([mpnn_map.get(a, 0) for a in pdb_dict["seq"]], 0, 19)
        return ProteinProfile(mpnn_map, wt_i_arr, ddg_mat, logp_bb, logp_ctx, h_V_enc[0])
