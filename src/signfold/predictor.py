"""public entry points for prediction from variants or existing feature tables."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from signfold._inference.backends import FeatureExtractor
from signfold._inference.checkpoints import (
    _LGBMJsonForest,
    load_neural_ensemble,
    load_tree_models,
)
from signfold._inference.sources import (
    _compute_uniprot_3d_site_features,
    fetch_alphafold_pdb,
    fetch_uniprot_physical_sites,
    parse_variant_string,
    resolve_uniprot_and_sequence,
)
from signfold.conformal import (
    DEFAULT_CALIBRATION_GOF_BASE_RATE,
    MondrianConformalCalibrator,
    SelectiveRiskCalibrator,
    evaluate_conflict_and_prior_guard,
)
from signfold.paths import DEFAULT_ARTIFACT_DIR, DEFAULT_CACHE_DIR
from signfold.report import build_biophysical_rationale, render_variant_html_report

# keep the original audit and notebook imports working after the split.
__all__ = [
    "DEFAULT_ARTIFACT_DIR",
    "DEFAULT_CACHE_DIR",
    "SignFoldPredictor",
    "fetch_alphafold_pdb",
    "fetch_uniprot_physical_sites",
    "parse_variant_string",
    "resolve_uniprot_and_sequence",
    "_LGBMJsonForest",
    "_compute_uniprot_3d_site_features",
]


class SignFoldPredictor(FeatureExtractor):
    """load a checkpoint once and reuse it across predictions."""

    def __init__(
        self,
        artifact_dir: str | Path = DEFAULT_ARTIFACT_DIR,
        thermompnn_dir: str | Path | None = None,
        cache_dir: str | Path = DEFAULT_CACHE_DIR,
        device: str | None = None,
    ):
        self.artifact_dir = Path(artifact_dir)
        super().__init__(cache_dir, thermompnn_dir, device)

        manifest_path = self.artifact_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"signfold model manifest not found at {manifest_path}; run training or pass --artifact-dir"
            )
        self.manifest = json.loads(manifest_path.read_text())
        self.version = str(self.manifest.get("version", "1.0"))
        self.site_cols: list[str] = self.manifest["site_cols"]
        self.prot_cols: list[str] = self.manifest.get("prot_cols", self.manifest.get("gene_cols", []))
        self.gnomad_cols: list[str] = self.manifest.get("gnomad_cols", [])
        self.gene_cols: list[str] = self.manifest.get("gene_cols", self.prot_cols)
        self.rel_cols: list[str] = self.manifest.get("rel_cols", self.site_cols)
        self.fusion = self.manifest["fusion"]
        self.calibrators = {
            k: MondrianConformalCalibrator.from_dict(v) for k, v in self.manifest["conformal_calibrators"].items()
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

        # optional bundled gnomad v4.1 unsupervised human gene constraint table
        self.gnomad_map: dict[str, dict[str, float]] = {}
        gn_path = self.artifact_dir / "gnomad_v4_lookup.parquet"
        if gn_path.exists():
            gdf = pd.read_parquet(gn_path)
            if "gene" in gdf.columns:
                self.gnomad_map = gdf.set_index("gene").to_dict("index")

        self.gbdt = load_tree_models(self.artifact_dir, self.manifest)
        self.nn_models = load_neural_ensemble(self.artifact_dir, self.manifest, self.device)

    def predict_variant(
        self,
        variant: str,
        gene: str | None = None,
        uniprot_id: str | None = None,
        pdb_path: str | Path | None = None,
        sequence: str | None = None,
        alpha: float = 0.10,
        prior_gof: float | None = None,
        html_out: str | Path | None = None,
    ) -> dict[str, Any]:
        """full end-to-end prediction for a novel missense variant from sequence + 3d pdb."""
        ref_aa, pos, alt_aa = parse_variant_string(variant)
        if sequence is None or (uniprot_id is None and pdb_path is None):
            uid, gsym, seq = resolve_uniprot_and_sequence(
                gene=gene, uniprot_id=uniprot_id, cache_dir=self.cache_dir
            )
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

        # both checkpoint families return the same public report format.
        if self.version.startswith("3"):
            from signfold._inference.features import extract_v3_features

            features = extract_v3_features(self, pdb_file, sequence, ref_aa, pos, alt_aa, uniprot_id)
            result = self.predict_v3_from_features(
                **features,
                ref_aa=ref_aa,
                pos=pos,
                alt_aa=alt_aa,
                gene=gene,
                uniprot_id=uniprot_id,
                alpha=alpha,
                prior_gof=prior_gof,
            )
        else:
            from signfold._inference.legacy import extract_legacy_features

            features = extract_legacy_features(self, pdb_file, sequence, ref_aa, pos, alt_aa)
            result = self.predict_from_precomputed_features(
                **features,
                ref_aa=ref_aa,
                pos=pos,
                alt_aa=alt_aa,
                gene=gene,
                uniprot_id=uniprot_id,
                alpha=alpha,
            )

        if html_out is not None:
            render_variant_html_report(result, pdb_file.read_text(), html_out)
            result["html_report"] = str(html_out)
        return result

    def predict_from_precomputed_features(
        self,
        site_feat_dict: dict[str, float],
        gene_feat_dict: dict[str, float],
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
        h_prot_std: np.ndarray | None = None,
        prior_gof: float | None = None,
    ) -> dict[str, Any]:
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

        from signfold._inference.legacy import predict_from_features

        return predict_from_features(
            self,
            site_feat_dict,
            gene_feat_dict,
            h_wt_site,
            dh_site,
            dh_3d,
            h_prot_mean,
            nbr_nodes,
            nbr_edges,
            nbr_mask,
            ref_aa,
            pos,
            alt_aa,
            gene,
            uniprot_id,
            alpha,
            h_prot_std,
        )

    def predict_v3_from_features(
        self,
        site_feat_dict: dict[str, float],
        prot_feat_dict: dict[str, float],
        h_prot_mean: np.ndarray,
        h_prot_std: np.ndarray,
        ref_aa: str,
        pos: int,
        alt_aa: str,
        gene: str = "",
        uniprot_id: str = "",
        gnomad_feat_dict: dict[str, float] | None = None,
        alpha: float = 0.10,
        prior_gof: float | None = None,
    ) -> dict[str, Any]:
        """score a precomputed v3 feature packet and apply the checkpoint calibration."""
        eps = 1e-5
        x_site = np.array([[float(site_feat_dict.get(c, 0.0)) for c in self.site_cols]], dtype=np.float32)
        x_site = np.nan_to_num(x_site, nan=0.0, posinf=0.0, neginf=0.0)

        sc_scale = np.where(self.gbdt["site_sc_scale"] > 1e-8, self.gbdt["site_sc_scale"], 1.0)
        x_site_s = np.clip((x_site - self.gbdt["site_sc_mean"]) / sc_scale, -6.0, 6.0).astype(np.float32)
        rel_idx = self.gbdt["rel_idx"].astype(np.int64)

        # 5 trained site experts + 3 zero-shot foundation axes
        s_clogit = float((x_site_s @ self.gbdt["w_clogit"])[0])
        s_pcat = float(self.gbdt["site_pair_cat"].predict(x_site, thread_count=1)[0])
        s_plgb = float(
            logit(np.clip(self.gbdt["site_pair_lgb"].predict_proba_row(x_site[:, rel_idx]), eps, 1 - eps))
        )
        s_slgb = float(logit(np.clip(self.gbdt["site_lgb"].predict_proba_row(x_site), eps, 1 - eps)))
        s_scat = float(
            logit(np.clip(self.gbdt["site_cat"].predict_proba(x_site, thread_count=1)[0, 1], eps, 1 - eps))
        )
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

        def eval_gp(prefix: str, cols: list[str]) -> float:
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
        raw_vec = np.array(
            [
                s_clogit,
                s_pcat,
                s_plgb,
                s_slgb,
                s_scat,
                z_mpnn,
                z_saprot,
                z_esm2,
                float(logit(np.clip(p_gp_nogn, eps, 1 - eps))),
                float(logit(np.clip(p_gp_full, eps, 1 - eps))),
            ],
            dtype=np.float64,
        )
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
        p_gof_full_nogn = float(
            expit(float(np.array([l_site, z_vec[8]]) @ w_fn + float(self.fusion["b_full_nogn"])))
        )
        p_gof_full = float(expit(float(np.array([l_site, z_vec[9]]) @ w_fu + float(self.fusion["b_full"]))))

        cal_key = f"alpha_{alpha:.2f}"
        if cal_key not in self.calibrators:
            cal_key = sorted(self.calibrators.keys())[0]
        cal = self.calibrators[cal_key]
        in_lof, in_gof, _ = cal.predict_sets(np.array([p_gof_full]))
        mondrian_set: list[str] = []
        if bool(in_lof[0]):
            mondrian_set.append("LOF")
        if bool(in_gof[0]):
            mondrian_set.append("GOF")

        # precision-controlled directional calling (never conflates mondrian coverage with ppv)
        if self.selective_calibrators:
            sel_key = (
                cal_key if cal_key in self.selective_calibrators else sorted(self.selective_calibrators.keys())[0]
            )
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
                    "ddg_pred",
                    "mpnn_ctx_llr",
                    "saprot_llr",
                    "esm2_wt_llr",
                    "contrast_ev_minus_ddg_z",
                    "pesto_any_max",
                    "pesto_prot",
                    "pesto_lig",
                    "pesto_ion",
                    "pesto_dna",
                    "up_dist3d_any_func",
                    "up_dist3d_bind",
                    "rsa",
                    "plddt",
                    "cn8",
                    "gnm_hinge_strain_pct",
                    "gnm_prs_eff_pct",
                    "pocket_concavity_pct",
                ]
            },
        }
