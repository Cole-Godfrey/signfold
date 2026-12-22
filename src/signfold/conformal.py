"""conformal coverage and precision-controlled selective calling for mechanism safety.

separates two distinct uncertainty guarantees that must never be conflated under
class imbalance (88% lof / 12% gof):
  1. MondrianConformalCalibrator: class-conditional prediction-set coverage
     (P(Y in C(x) | Y = c) >= 1 - alpha). under 88:12 imbalance, a {GOF} coverage
     singleton does not imply 1 - alpha gof precision (ppv).
  2. SelectiveRiskCalibrator: asymmetric gene-clustered selective precision control
     (P(Y = c | called CONFIDENT_c) >= 1 - alpha) with a mandatory variant-level
     posterior floor (tau_lof <= min(0.50, alpha), tau_gof >= 0.50) and gene-level
     95% lower confidence bound, honestly abstaining when rare-class precision
     cannot be guaranteed on unseen genes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class MondrianConformalCalibrator:
    """class-conditional split conformal calibrator for binary gof vs lof coverage sets.

    convention: y=1 denotes GOF, y=0 denotes LOF; score p = P(GOF | pathogenic).
    warning: singleton sets guarantee class-conditional coverage (recall), not
    positive predictive value (precision) under class imbalance.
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


@dataclass
class SelectiveRiskCalibrator:
    """asymmetric gene-clustered selective precision calibrator for gof vs lof calls.

    guarantees that confident calls satisfy both a variant-level posterior floor
    (p_gof <= min(0.50, alpha) for CONFIDENT_LOF; p_gof >= 0.50 for CONFIDENT_GOF)
    and a whole-gene bootstrap lower confidence bound on empirical class precision
    >= 1 - alpha across at least min_genes unseen calibration genes. when rare-class
    precision cannot meet 1 - alpha on unseen genes, tau_gof is set above 1.0 and
    gof calling abstains cleanly to DEFER_AMBIGUOUS instead of emitting false alarms.
    """

    alpha: float
    target_precision: float
    tau_lof: float
    tau_gof: float
    min_genes: int
    lof_calling_supported: bool
    gof_calling_supported: bool
    cal_lof_precision_emp: Optional[float] = None
    cal_lof_precision_gene_lcb95: Optional[float] = None
    cal_lof_boundary_precision_emp: Optional[float] = None
    cal_lof_n_variants: int = 0
    cal_lof_n_genes: int = 0
    cal_gof_precision_emp: Optional[float] = None
    cal_gof_precision_gene_lcb95: Optional[float] = None
    cal_gof_n_variants: int = 0
    cal_gof_n_genes: int = 0
    cal_gof_max_precision_tau: Optional[float] = None
    cal_gof_max_precision_emp: Optional[float] = None
    cal_gof_max_precision_gene_lcb95: Optional[float] = None
    cal_gof_max_precision_n_genes: int = 0

    @classmethod
    def fit(
        cls,
        y_dir: np.ndarray,
        p_gof: np.ndarray,
        genes: np.ndarray,
        alpha: float = 0.10,
        min_genes: int = 10,
        n_boot: int = 1000,
        lcb_quantile: float = 0.05,
        seed: int = 42,
    ) -> "SelectiveRiskCalibrator":
        """fit precision-controlled thresholds strictly on unseen-gene calibration data."""
        y = np.asarray(y_dir, dtype=np.int32)
        p = np.clip(np.asarray(p_gof, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        g = np.asarray(genes)
        target = 1.0 - float(alpha)

        # pre-sample whole-gene bootstrap replicates so gene correlation is respected
        rng = np.random.default_rng(seed)
        unique_genes = np.unique(g)
        g2idx = {gg: np.where(g == gg)[0] for gg in unique_genes}
        boots = [
            np.concatenate([g2idx[gg] for gg in rng.choice(unique_genes, len(unique_genes), replace=True)])
            for _ in range(n_boot)
        ]

        # 1. lof threshold: require p <= min(0.50, alpha), boundary precision >= target,
        # and whole-gene bootstrap lcb of cumulative lof precision >= target
        max_lof = min(0.50, float(alpha))
        n_lof_grid = max(int(round(max_lof * 100)), 1)
        tau_lof = -0.01
        lof_meta: Dict[str, Any] = {
            "emp": None, "lcb": None, "b_emp": None, "n": 0, "ng": 0, "ok": False,
        }
        for cand in np.round(np.linspace(max_lof, 0.01, n_lof_grid), 4):
            m = p <= cand
            ng = int(len(np.unique(g[m]))) if m.any() else 0
            if ng < min_genes:
                continue
            emp = float((y[m] == 0).mean())
            mb = (p > max(0.0, cand - 0.05)) & (p <= cand)
            b_emp = float((y[mb] == 0).mean()) if int(mb.sum()) >= 20 else emp
            bvals = [float((y[b][p[b] <= cand] == 0).mean()) for b in boots if (p[b] <= cand).any()]
            lcb = float(np.quantile(bvals, lcb_quantile)) if bvals else 0.0
            if lcb >= target and b_emp >= target:
                tau_lof = float(cand)
                lof_meta = {
                    "emp": round(emp, 4), "lcb": round(lcb, 4), "b_emp": round(b_emp, 4),
                    "n": int(m.sum()), "ng": ng, "ok": True,
                }
                break

        # 2. gof threshold: strictly require p >= 0.50 and whole-gene lcb >= target
        tau_gof = 1.01
        gof_meta: Dict[str, Any] = {"emp": None, "lcb": None, "n": 0, "ng": 0, "ok": False}
        for cand in np.round(np.linspace(0.50, 0.99, 50), 4):
            m = p >= cand
            ng = int(len(np.unique(g[m]))) if m.any() else 0
            if ng < min_genes:
                continue
            emp = float((y[m] == 1).mean())
            bvals = [float((y[b][p[b] >= cand] == 1).mean()) for b in boots if (p[b] >= cand).any()]
            lcb = float(np.quantile(bvals, lcb_quantile)) if bvals else 0.0
            if lcb >= target:
                tau_gof = float(cand)
                gof_meta = {"emp": round(emp, 4), "lcb": round(lcb, 4), "n": int(m.sum()), "ng": ng, "ok": True}
                break

        # 3. record best achievable gof empirical precision (p >= 0.45, >= min_genes) for transparency
        best_gof: Dict[str, Any] = {"tau": None, "emp": None, "lcb": None, "ng": 0}
        best_emp = -1.0
        for cand in np.round(np.linspace(0.45, 0.95, 51), 4):
            m = p >= cand
            ng = int(len(np.unique(g[m]))) if m.any() else 0
            if ng < min_genes:
                continue
            emp = float((y[m] == 1).mean())
            if emp > best_emp:
                best_emp = emp
                bvals = [float((y[b][p[b] >= cand] == 1).mean()) for b in boots if (p[b] >= cand).any()]
                best_gof = {
                    "tau": float(cand),
                    "emp": round(emp, 4),
                    "lcb": round(float(np.quantile(bvals, lcb_quantile)), 4) if bvals else None,
                    "ng": ng,
                }

        return cls(
            alpha=float(alpha),
            target_precision=round(target, 4),
            tau_lof=tau_lof,
            tau_gof=tau_gof,
            min_genes=int(min_genes),
            lof_calling_supported=bool(lof_meta["ok"]),
            gof_calling_supported=bool(gof_meta["ok"]),
            cal_lof_precision_emp=lof_meta["emp"],
            cal_lof_precision_gene_lcb95=lof_meta["lcb"],
            cal_lof_boundary_precision_emp=lof_meta["b_emp"],
            cal_lof_n_variants=int(lof_meta["n"]),
            cal_lof_n_genes=int(lof_meta["ng"]),
            cal_gof_precision_emp=gof_meta["emp"],
            cal_gof_precision_gene_lcb95=gof_meta["lcb"],
            cal_gof_n_variants=int(gof_meta["n"]),
            cal_gof_n_genes=int(gof_meta["ng"]),
            cal_gof_max_precision_tau=best_gof["tau"],
            cal_gof_max_precision_emp=best_gof["emp"],
            cal_gof_max_precision_gene_lcb95=best_gof["lcb"],
            cal_gof_max_precision_n_genes=int(best_gof["ng"]),
        )

    def predict_calls(self, p_gof: np.ndarray) -> List[str]:
        """map calibrated p_gof scores to precision-controlled directional calls."""
        p = np.clip(np.asarray(p_gof, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        calls: List[str] = []
        for pv in p:
            if self.gof_calling_supported and pv >= self.tau_gof:
                calls.append("CONFIDENT_GOF")
            elif self.lof_calling_supported and pv <= self.tau_lof:
                calls.append("CONFIDENT_LOF")
            else:
                calls.append("DEFER_AMBIGUOUS")
        return calls

    def evaluate(self, y_dir: np.ndarray, p_gof: np.ndarray) -> Dict[str, Any]:
        """evaluate empirical call precision, recall, and deferral rate on a test cohort."""
        y = np.asarray(y_dir, dtype=np.int32)
        calls = np.asarray(self.predict_calls(p_gof))
        m_gof = calls == "CONFIDENT_GOF"
        m_lof = calls == "CONFIDENT_LOF"
        m_cal = m_gof | m_lof
        n = len(y)

        gof_prec = float((y[m_gof] == 1).mean()) if m_gof.any() else float("nan")
        lof_prec = float((y[m_lof] == 0).mean()) if m_lof.any() else float("nan")
        sel_acc = (
            float(((m_gof[m_cal]).astype(int) == y[m_cal]).mean())
            if m_cal.any() else float("nan")
        )
        return {
            "alpha": self.alpha,
            "target_precision": self.target_precision,
            "tau_lof": round(self.tau_lof, 4),
            "tau_gof": round(self.tau_gof, 4),
            "lof_calling_supported": self.lof_calling_supported,
            "gof_calling_supported": self.gof_calling_supported,
            "n_variants": int(n),
            "n_called": int(m_cal.sum()),
            "n_called_lof": int(m_lof.sum()),
            "n_called_gof": int(m_gof.sum()),
            "called_rate": round(float(m_cal.mean()), 4) if n else float("nan"),
            "defer_rate": round(float(1.0 - m_cal.mean()), 4) if n else float("nan"),
            "selective_accuracy": round(sel_acc, 4) if np.isfinite(sel_acc) else None,
            "lof_precision_called": round(lof_prec, 4) if np.isfinite(lof_prec) else None,
            "gof_precision_called": round(gof_prec, 4) if np.isfinite(gof_prec) else None,
            "lof_recall_called": round(float((m_lof & (y == 0)).sum() / max(int((y == 0).sum()), 1)), 4),
            "gof_recall_called": round(float((m_gof & (y == 1)).sum() / max(int((y == 1).sum()), 1)), 4),
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "alpha": self.alpha,
            "target_precision": self.target_precision,
            "tau_lof": self.tau_lof,
            "tau_gof": self.tau_gof,
            "min_genes": self.min_genes,
            "lof_calling_supported": self.lof_calling_supported,
            "gof_calling_supported": self.gof_calling_supported,
            "cal_lof_precision_emp": self.cal_lof_precision_emp,
            "cal_lof_precision_gene_lcb95": self.cal_lof_precision_gene_lcb95,
            "cal_lof_boundary_precision_emp": self.cal_lof_boundary_precision_emp,
            "cal_lof_n_variants": self.cal_lof_n_variants,
            "cal_lof_n_genes": self.cal_lof_n_genes,
            "cal_gof_precision_emp": self.cal_gof_precision_emp,
            "cal_gof_precision_gene_lcb95": self.cal_gof_precision_gene_lcb95,
            "cal_gof_n_variants": self.cal_gof_n_variants,
            "cal_gof_n_genes": self.cal_gof_n_genes,
            "cal_gof_max_precision_tau": self.cal_gof_max_precision_tau,
            "cal_gof_max_precision_emp": self.cal_gof_max_precision_emp,
            "cal_gof_max_precision_gene_lcb95": self.cal_gof_max_precision_gene_lcb95,
            "cal_gof_max_precision_n_genes": self.cal_gof_max_precision_n_genes,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SelectiveRiskCalibrator":
        return cls(
            alpha=float(d["alpha"]),
            target_precision=float(d["target_precision"]),
            tau_lof=float(d["tau_lof"]),
            tau_gof=float(d["tau_gof"]),
            min_genes=int(d.get("min_genes", 10)),
            lof_calling_supported=bool(d.get("lof_calling_supported", float(d["tau_lof"]) >= 0.0)),
            gof_calling_supported=bool(d.get("gof_calling_supported", float(d["tau_gof"]) <= 1.0)),
            cal_lof_precision_emp=d.get("cal_lof_precision_emp"),
            cal_lof_precision_gene_lcb95=d.get("cal_lof_precision_gene_lcb95"),
            cal_lof_boundary_precision_emp=d.get("cal_lof_boundary_precision_emp"),
            cal_lof_n_variants=int(d.get("cal_lof_n_variants", 0)),
            cal_lof_n_genes=int(d.get("cal_lof_n_genes", 0)),
            cal_gof_precision_emp=d.get("cal_gof_precision_emp"),
            cal_gof_precision_gene_lcb95=d.get("cal_gof_precision_gene_lcb95"),
            cal_gof_n_variants=int(d.get("cal_gof_n_variants", 0)),
            cal_gof_n_genes=int(d.get("cal_gof_n_genes", 0)),
            cal_gof_max_precision_tau=d.get("cal_gof_max_precision_tau"),
            cal_gof_max_precision_emp=d.get("cal_gof_max_precision_emp"),
            cal_gof_max_precision_gene_lcb95=d.get("cal_gof_max_precision_gene_lcb95"),
            cal_gof_max_precision_n_genes=int(d.get("cal_gof_max_precision_n_genes", 0)),
        )


# exact pathogenic gof prevalence in the 3d-mapped glof calibration cohort (2,701 / 22,920)
DEFAULT_CALIBRATION_GOF_BASE_RATE = 2701.0 / (20219.0 + 2701.0)


def bayes_likelihood_ratio(
    p_gof: float,
    base_rate: float = DEFAULT_CALIBRATION_GOF_BASE_RATE,
) -> float:
    """convert a base-rate-calibrated p_gof into a prior-free bayes likelihood ratio.

    lr > 1.0 shifts odds toward gof relative to the calibration base rate;
    lr < 1.0 shifts odds toward lof; lr == 1.0 is neutral.
    """
    eps = 1e-6
    p = float(np.clip(p_gof, eps, 1.0 - eps))
    pi0 = float(np.clip(base_rate, eps, 1.0 - eps))
    odds_post = p / (1.0 - p)
    odds_prior = pi0 / (1.0 - pi0)
    return float(odds_post / odds_prior)


def adjust_probability_for_prior(
    p_gof: float,
    target_prior: float,
    base_rate: float = DEFAULT_CALIBRATION_GOF_BASE_RATE,
) -> float:
    """reweight a calibrated p_gof to a user-specified cohort gof prior via exact bayes rule."""
    eps = 1e-6
    lr = bayes_likelihood_ratio(p_gof, base_rate=base_rate)
    pi_t = float(np.clip(target_prior, eps, 1.0 - eps))
    odds_new = lr * (pi_t / (1.0 - pi_t))
    return float(odds_new / (1.0 + odds_new))


def evaluate_conflict_and_prior_guard(
    p_gof_full: float,
    p_gof_within_gene: float,
    tau_lof: float,
    tau_gof: float,
    lof_supported: bool,
    gof_supported: bool,
    base_rate: float = DEFAULT_CALIBRATION_GOF_BASE_RATE,
    prior_gof: Optional[float] = None,
) -> Dict[str, Any]:
    """compute prior-free bayes likelihood ratios, prior-adjusted probabilities, and zero-parameter conflict guard.

    flags site_vs_prior_conflict when the clinical full model wants to call CONFIDENT_LOF
    (p_gof_full <= tau_lof) while pure 3d site biophysics opposes lof (lr_gof_within_gene > 1.0).
    """
    eff_prior = float(base_rate) if prior_gof is None else float(np.clip(prior_gof, 1e-4, 1.0 - 1e-4))
    lr_wg = bayes_likelihood_ratio(p_gof_within_gene, base_rate=base_rate)
    lr_full = bayes_likelihood_ratio(p_gof_full, base_rate=base_rate)
    p_wg_adj = adjust_probability_for_prior(p_gof_within_gene, eff_prior, base_rate=base_rate)
    p_full_adj = adjust_probability_for_prior(p_gof_full, eff_prior, base_rate=base_rate)

    # zero-tuned-parameter physics conflict check: site biophysics points toward gof (lr > 1)
    # while the gene prior drags p_gof_full below the confident-lof threshold
    site_vs_prior_conflict = bool(lof_supported and (p_gof_full <= tau_lof) and (lr_wg > 1.0))

    if site_vs_prior_conflict:
        guarded_call = "DEFER_SITE_PRIOR_CONFLICT"
    elif gof_supported and p_full_adj >= tau_gof:
        guarded_call = "CONFIDENT_GOF"
    elif lof_supported and p_full_adj <= tau_lof:
        guarded_call = "CONFIDENT_LOF"
    else:
        guarded_call = "DEFER_AMBIGUOUS"

    return {
        "calibration_gof_base_rate": round(float(base_rate), 4),
        "assumed_prior_gof": round(eff_prior, 4),
        "lr_gof_within_gene": round(lr_wg, 3),
        "lr_gof_full": round(lr_full, 3),
        "p_gof_within_gene_prior_adjusted": round(p_wg_adj, 4),
        "p_gof_full_prior_adjusted": round(p_full_adj, 4),
        "site_vs_prior_conflict": site_vs_prior_conflict,
        "prior_adjusted_selective_call": guarded_call,
    }
