"""load the portable checkpoint and the optional older ensemble formats."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from scipy.special import expit

from signfold.models import CompactSignFold3D, SignFoldNet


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
    def _eval_tree(node: dict[str, Any], row: np.ndarray) -> float:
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


def load_tree_models(artifact_dir: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """prefer the portable format when the checkpoint supplies it."""
    directory = artifact_dir / manifest.get("portable_dir", "portable_models")
    current = str(manifest.get("version", "")).startswith("3") and (directory / "linear_v3.npz").is_file()
    transforms = directory / ("linear_v3.npz" if current else "linear_transforms.npz")
    if not transforms.is_file():
        return joblib.load(artifact_dir / manifest["gbdt_bundle"])

    from catboost import CatBoostClassifier, CatBoostRanker

    def load_catboost(name: str, *, ranker: bool = False):
        model = CatBoostRanker() if ranker else CatBoostClassifier()
        model.load_model(str(directory / f"{name}.cbm"))
        return model

    def load_forest(name: str) -> _LGBMJsonForest:
        return _LGBMJsonForest(directory / f"{name}.lgb.json")

    # v3 stores one pair of models for each output.
    if current:
        models: dict[str, Any] = {"portable_v3": True}
        for name in ("site_pair", "site", "path", "gp_nogn", "gp_full"):
            models[f"{name}_cat"] = load_catboost(f"{name}_cat", ranker=name == "site_pair")
            models[f"{name}_lgb"] = load_forest(f"{name}_lgb")
    else:
        models = {
            "portable": True,
            "clf_path_forest": load_forest("clf_path"),
            "clf_site_lgb_forest": load_forest("clf_site_lgb"),
            "clf_site_cat": load_catboost("clf_site_cat"),
            "cb_rank": load_catboost("cb_rank", ranker=True),
            "cat_gp": load_catboost("cat_gp"),
        }

    with np.load(transforms, allow_pickle=False) as arrays:
        models.update({k: arrays[k] for k in arrays.files})
    return models


def load_neural_ensemble(
    artifact_dir: Path, manifest: dict[str, Any], device: torch.device
) -> list[dict[str, Any]]:
    """only v1 and v2 checkpoints include a neural ensemble."""
    models: list[dict[str, Any]] = []
    for entry in manifest.get("nn_checkpoints", []):
        if isinstance(entry, dict):
            pt_path = artifact_dir / entry["pt"]
            svd_path = artifact_dir / entry["svd"]
            ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
            net = CompactSignFold3D(
                site_scalar_dim=int(ckpt["site_scalar_dim"]),
                svd_esm_dim=192,
                d_model=160,
                dropout=0.32,
            )
            net.load_state_dict(ckpt["state_dict"])
            net.to(device).eval()
            models.append(
                {
                    "kind": "compact",
                    "net": net,
                    "sc_site_mean": ckpt["sc_site_mean"],
                    "sc_site_scale": ckpt["sc_site_scale"],
                    "platt_site": ckpt["platt_site"],
                    "platt_path": ckpt["platt_path"],
                    "svd_pack": joblib.load(svd_path),
                }
            )
        else:
            ckpt = torch.load(artifact_dir / entry, map_location="cpu", weights_only=False)
            net = SignFoldNet(
                site_scalar_dim=int(ckpt["site_scalar_dim"]),
                gene_scalar_dim=int(ckpt["gene_scalar_dim"]),
                use_3d_graph=True,
                use_esm_vecs=True,
                d_model=192,
                dropout=0.30,
            )
            net.load_state_dict(ckpt["state_dict"])
            net.to(device).eval()
            models.append(
                {
                    "kind": "full3d",
                    "net": net,
                    "sc_site_mean": ckpt["sc_site_mean"],
                    "sc_site_scale": ckpt["sc_site_scale"],
                    "sc_gene_mean": ckpt["sc_gene_mean"],
                    "sc_gene_scale": ckpt["sc_gene_scale"],
                }
            )
    return models
