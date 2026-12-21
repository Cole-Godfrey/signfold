"""mondrian split conformal selective prediction for clinical mechanism safety.

provides class-conditional (mondrian) conformal calibration so both rare
gain-of-function and common loss-of-function variants satisfy finite-sample
coverage guarantees on unseen genes, automatically deferring ambiguous calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class MondrianConformalCalibrator:
    """class-conditional split conformal calibrator for binary gof vs lof direction.

    convention: y=1 denotes GOF, y=0 denotes LOF; score p = P(GOF | pathogenic).
    """

    q_lof: float
    q_gof: float
    alpha: float
    n_cal_lof: int
    n_cal_gof: int

    @classmethod
    def fit(cls, y_dir: np.ndarray, p_gof: np.ndarray, alpha: float = 0.10) -> "MondrianConformalCalibrator":
        """calibrate class-conditional nonconformity quantiles on unseen-gene calibration set."""
        y_dir = np.asarray(y_dir, dtype=np.int32)
        p_gof = np.clip(np.asarray(p_gof, dtype=np.float64), 1e-6, 1.0 - 1e-6)

        # nonconformity score for true class c is 1 - P(Y = c | x)
        s_lof = p_gof[y_dir == 0]         # 1 - p_lof = p_gof
        s_gof = 1.0 - p_gof[y_dir == 1]   # 1 - p_gof

        def finite_sample_quantile(scores: np.ndarray, a: float) -> float:
            n = len(scores)
            if n == 0:
                return 1.0
            # standard split-conformal finite-sample level ceil((n + 1)(1 - a)) / n
            level = min(1.0, np.ceil((n + 1) * (1.0 - a)) / n)
            return float(np.quantile(scores, level, method="higher"))

        return cls(
            q_lof=finite_sample_quantile(s_lof, alpha),
            q_gof=finite_sample_quantile(s_gof, alpha),
            alpha=float(alpha),
            n_cal_lof=int(len(s_lof)),
            n_cal_gof=int(len(s_gof)),
        )

    def predict_sets(self, p_gof: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """return inclusion masks (in_lof, in_gof) and clinical call strings."""
        p_gof = np.clip(np.asarray(p_gof, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        in_lof = p_gof <= self.q_lof
        in_gof = (1.0 - p_gof) <= self.q_gof

        calls: List[str] = []
        for il, ig in zip(in_lof, in_gof):
            if ig and not il:
                calls.append("CONFIDENT_GOF")
            elif il and not ig:
                calls.append("CONFIDENT_LOF")
            else:
                calls.append("DEFER_AMBIGUOUS")
        return in_lof, in_gof, calls

    def evaluate(self, y_dir: np.ndarray, p_gof: np.ndarray) -> Dict[str, float]:
        """evaluate empirical coverage, selective accuracy, and deferral rate."""
        y_dir = np.asarray(y_dir, dtype=np.int32)
        in_lof, in_gof, calls = self.predict_sets(p_gof)

        covered = np.where(y_dir == 1, in_gof, in_lof)
        cov_all = float(covered.mean()) if len(y_dir) else float("nan")
        cov_lof = float(covered[y_dir == 0].mean()) if (y_dir == 0).any() else float("nan")
        cov_gof = float(covered[y_dir == 1].mean()) if (y_dir == 1).any() else float("nan")

        # singleton (decisive) calls
        singleton = in_lof ^ in_gof
        pred_singleton = np.where(in_gof, 1, 0)
        n_sing = int(singleton.sum())
        defer_rate = float(1.0 - singleton.mean()) if len(y_dir) else float("nan")

        if n_sing > 0:
            sel_acc = float((pred_singleton[singleton] == y_dir[singleton]).mean())
            sel_err = 1.0 - sel_acc
            gof_called = singleton & in_gof
            lof_called = singleton & in_lof
            gof_prec = float((y_dir[gof_called] == 1).mean()) if gof_called.any() else float("nan")
            lof_prec = float((y_dir[lof_called] == 0).mean()) if lof_called.any() else float("nan")
            gof_recall_called = float((gof_called & (y_dir == 1)).sum() / max((y_dir == 1).sum(), 1))
            lof_recall_called = float((lof_called & (y_dir == 0)).sum() / max((y_dir == 0).sum(), 1))
        else:
            sel_acc = sel_err = gof_prec = lof_prec = gof_recall_called = lof_recall_called = float("nan")

        return {
            "alpha": self.alpha,
            "target_coverage": 1.0 - self.alpha,
            "empirical_coverage_all": round(cov_all, 4),
            "empirical_coverage_lof": round(cov_lof, 4),
            "empirical_coverage_gof": round(cov_gof, 4),
            "singleton_rate": round(1.0 - defer_rate, 4),
            "defer_rate": round(defer_rate, 4),
            "selective_accuracy": round(sel_acc, 4),
            "selective_error": round(sel_err, 4),
            "gof_precision_called": round(gof_prec, 4),
            "lof_precision_called": round(lof_prec, 4),
            "gof_recall_called": round(gof_recall_called, 4),
            "lof_recall_called": round(lof_recall_called, 4),
            "avg_set_size": round(float((in_lof.astype(float) + in_gof.astype(float)).mean()), 4),
            "q_lof": round(self.q_lof, 5),
            "q_gof": round(self.q_gof, 5),
        }

    def to_dict(self) -> Dict[str, float]:
        return {
            "q_lof": self.q_lof,
            "q_gof": self.q_gof,
            "alpha": self.alpha,
            "n_cal_lof": self.n_cal_lof,
            "n_cal_gof": self.n_cal_gof,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, float]) -> "MondrianConformalCalibrator":
        return cls(
            q_lof=float(d["q_lof"]),
            q_gof=float(d["q_gof"]),
            alpha=float(d["alpha"]),
            n_cal_lof=int(d.get("n_cal_lof", 0)),
            n_cal_gof=int(d.get("n_cal_gof", 0)),
        )
