"""render figures from the saved benchmark and study reports."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
V3_AUDIT = ROOT / "results" / "v3_audit" / "v3_full_audit.json"
SHIP_AUDIT = ROOT / "results" / "v4_audit" / "v4_shipped_401_audit.json"
FRESH_AUDIT = ROOT / "results" / "v4_audit" / "v4_fresh_independent_audit.json"
NOVELTY_AUDIT = ROOT / "results" / "v5_novelty_utility" / "novelty_and_added_value_audit.json"
UTILITY_AUDIT = ROOT / "results" / "v5_novelty_utility" / "decision_utility_evaluation.json"
PILOT1_RES = ROOT / "results" / "v5_novelty_utility" / "blinded_pilot_unblinded_results.json"
PILOT2_RES = ROOT / "results" / "v5_novelty_utility" / "blinded_pilot2_unblinded_results.json"
MM80_RES = ROOT / "results" / "v5_novelty_utility" / "mm80_unblinded_results.json"
FIG = ROOT / "results" / "figures"

plt.rcParams.update({
    "font.size": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 180,
})


def plot_fig1_shipped_vs_cv5_401(ship: dict) -> None:
    """fig 1: exact shipped model vs 5-fold cv ensemble on 401 unseen genes and within-gene/path tasks."""
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.6))

    # panel a: 401 unseen clinical genes (equal-gene auroc & pooled auroc)
    ax = axes[0]
    u401 = ship["unseen_401_all"]
    sc = u401["scores"]
    eq_t = u401["equal_gene_auroc_tests"]

    order = [
        ("AlphaMissense", "AlphaMissense", "#94a3b8", f"eqG p={eq_t['Shipped_SignFold_Full_vs_AlphaMissense']['p_value']:.4f}"),
        ("SaProt 650M", "SaProt_LLR", "#94a3b8", f"eqG p={eq_t['Shipped_SignFold_Full_vs_SaProt_LLR']['p_value']:.4f}"),
        ("Actual JENNIE", "Actual_JENNIE", "#ef4444", f"eqG p={eq_t['Shipped_SignFold_Full_vs_Actual_JENNIE']['p_value']:.4f}"),
        ("ProteinMPNN", "ProteinMPNN_ctx_LLR", "#f59e0b", f"eqG p={eq_t['Shipped_SignFold_Full_vs_ProteinMPNN_ctx_LLR']['p_value']:.4f}"),
        ("ESM-2 650M", "ESM2_LLR", "#64748b", f"eqG p={eq_t['Shipped_SignFold_Full_vs_ESM2_LLR']['p_value']:.3f}"),
        ("Shipped Site", "Shipped_SignFold_Site", "#8b5cf6", ""),
        ("Shipped No-gnomAD", "Shipped_SignFold_Full_NoGnomAD", "#0284c7", ""),
        ("CV5 Ensemble (v3.0)", "CV5_SignFold_Full", "#475569", f"eqG p={eq_t['Shipped_SignFold_Full_vs_CV5_SignFold_Full']['p_value']:.2f}"),
        ("Shipped Model (v3.1)", "Shipped_SignFold_Full", "#0ea5e9", "shipped"),
    ]
    labels = [o[0] for o in order]
    eq_auc = [sc[o[1]]["eq_gene_auroc"] for o in order]
    pool_auc = [sc[o[1]]["auroc"] for o in order]
    cols = [o[2] for o in order]

    y = np.arange(len(labels))
    h = 0.36
    ax.barh(y - h / 2, eq_auc, height=h, color=cols, alpha=0.92, label="equal-gene auroc")
    ax.barh(y + h / 2, pool_auc, height=h, color=cols, alpha=0.42, hatch="///", edgecolor="#334155", linewidth=0.4, label="pooled auroc")
    for i, (ev, pv, (_, _, _, tag)) in enumerate(zip(eq_auc, pool_auc, order)):
        suf = f" ({tag})" if tag and tag != "shipped" else ""
        ax.text(ev + 0.008, i - h / 2, f"{ev:.3f}{suf}", va="center", fontsize=7.6, fontweight="bold" if tag == "shipped" else "normal")
        ax.text(pv + 0.008, i + h / 2, f"{pv:.3f}", va="center", fontsize=7.4, color="#334155")

    ax.axvline(0.5, color="#cbd5e1", linestyle="--", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlim(0.35, 0.90)
    ax.set_xlabel("auroc across 401 unseen clinical genes (n=1,475 variants, 218 gof)")
    ax.set_title("a. exact shipped model vs 5-fold cv on 401 unseen genes", pad=28)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=2, frameon=False, fontsize=8.2)
    ax.grid(axis="x", alpha=0.25)

    # panel b: shipped vs cv5 parity across within-gene (69 / 27 genes) and unseen pathogenicity (141 genes)
    ax = axes[1]
    wg69 = ship["within_gene_69_all_non_glof"]["within_gene_scores"]
    wg27 = ship["within_gene_non_glof_ge3"]["within_gene_scores"]
    hp = ship["unseen_hgmd_pathogenicity_141"]["scores"]

    tasks = [
        "Within-Gene\nAll Non-GLOF\n(69 genes)",
        "Within-Gene\n>=3/class\n(27 genes)",
        "HGMD Path\nUnseen Genes\n(141 genes)",
    ]
    series = [
        ("Actual JENNIE", "#ef4444", [wg69["Actual_JENNIE"]["mean"], wg27["Actual_JENNIE"]["mean"], hp["Actual_JENNIE"]["auroc"]]),
        ("ProteinMPNN", "#f59e0b", [wg69["ProteinMPNN_ctx_LLR"]["mean"], wg27["ProteinMPNN_ctx_LLR"]["mean"], hp["ProteinMPNN_neg_ctx"]["auroc"]]),
        ("ESM-2 650M", "#64748b", [wg69["ESM2_LLR"]["mean"], wg27["ESM2_LLR"]["mean"], hp["ESM2_neg_LLR"]["auroc"]]),
        ("CV5 Ensemble", "#475569", [wg69["CV5_SignFold_Site"]["mean"], wg27["CV5_SignFold_Site"]["mean"], hp["CV5_SignFold_Path"]["auroc"]]),
        ("Shipped v3.1", "#0ea5e9", [wg69["Shipped_SignFold_Site"]["mean"], wg27["Shipped_SignFold_Site"]["mean"], hp["Shipped_SignFold_Path"]["auroc"]]),
    ]
    x = np.arange(len(tasks))
    w = 0.155
    for si, (sname, col, vals) in enumerate(series):
        off = (si - 2) * w
        bars = ax.bar(x + off, vals, width=w, color=col, label=sname)
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv + 0.006, f"{hv:.3f}", ha="center", va="bottom", fontsize=6.6)

    # overlay AlphaMissense diamond on HGMD pathogenicity
    am_p = hp["AlphaMissense"]["auroc"]
    ax.scatter([2], [am_p], color="#d946ef", marker="D", s=55, zorder=6, edgecolors="black", linewidth=0.6, label=f"AlphaMissense path ({am_p:.3f})")
    ax.annotate("single-seed drop\n-0.017 (p=0.021)", xy=(0 + 2 * w, wg69["Shipped_SignFold_Site"]["mean"] + 0.028),
                xytext=(0.15, 0.72), fontsize=7.5, color="#b91c1c",
                arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=0.9))

    ax.axhline(0.5, color="#cbd5e1", linestyle="--", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(tasks, fontsize=8.3)
    ax.set_ylim(0.45, 0.87)
    ax.set_ylabel("auroc")
    ax.set_title("b. shipped vs cv5 on bidirectional genes and unseen pathogenicity", pad=38)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3, frameon=False, fontsize=7.6)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG / "fig1_shipped_vs_cv5_401_genes.png", bbox_inches="tight")
    plt.close()


def plot_fig2_calibration_and_postmortem(ship: dict, fresh: dict) -> None:
    """fig 2: reliability diagram and v3.0 mondrian precision collapse vs v3.1 selective risk control."""
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.5))

    # panel a: reliability curves across glof oof, 401 unseen clinical genes, and 1,193 fresh uniprot genes
    ax = axes[0]
    ax.plot([0, 0.65], [0, 0.65], "k--", linewidth=1.1, label="perfect calibration")
    for lbl, blk, col, mk in [
        ("GLOF OOF (1,891 genes, ECE=0.030)", ship["calibration_audit"]["glof_oof"], "#2563eb", "o"),
        ("Shipped on 401 unseen clinical (ECE=0.063)", ship["calibration_audit"]["shipped_401_unseen"], "#f97316", "s"),
        ("Shipped on 1,193 fresh UniProt (ECE=0.016)", fresh["fresh_uniprot_calibration"]["all_unseen"], "#10b981", "^"),
    ]:
        rb = [b for b in blk["reliability_bins"] if b["n_variants"] >= 10]
        xs = [b["mean_pred"] for b in rb]
        ys = [b["empirical_gof_rate"] for b in rb]
        ax.plot(xs, ys, f"{mk}-", color=col, linewidth=1.8, markersize=5.5, label=lbl)

    # annotate the exact v3.0 mondrian q_lof cutoff and the two clinical errors
    ax.axvline(0.2073, color="#ef4444", linestyle=":", linewidth=1.4, label="v3.0 Mondrian q_lof = 0.207 (old GOF cutoff)")
    ax.axvspan(0.0, 0.10, color="#0ea5e9", alpha=0.10, label="v3.1 CONFIDENT_LOF zone (p <= 0.10)")
    ax.annotate("KCNJ11 R301C & CASR R185Q\n(true LOF at p=0.275 & 0.281)",
                xy=(0.278, 0.31), xytext=(0.285, 0.56), fontsize=7.5, color="#b91c1c",
                arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.0))

    ax.set_xlim(0.0, 0.60)
    ax.set_ylim(0.0, 0.96)
    ax.set_xlabel("predicted p_gof_full")
    ax.set_ylabel("empirical gof fraction")
    ax.set_title("a. probability calibration & why p=0.28 is not confident gof", pad=14)
    ax.legend(loc="upper left", fontsize=7.4, framealpha=0.95)
    ax.grid(alpha=0.25)

    # panel b: v3.0 mondrian singleton ppv vs v3.1 selective precision across 3 cohorts (alpha=0.10, target 90%)
    ax = axes[1]
    cohorts = [
        "GLOF OOF\n(1,891 genes)",
        "401 Unseen\nClinical",
        "1,193 Fresh\nUniProt All",
        "673 Fresh\nNon-Ala/Phos",
    ]
    c_blks = [
        ship["calibration_audit"]["glof_oof"],
        ship["calibration_audit"]["shipped_401_unseen"],
        fresh["fresh_uniprot_calibration"]["all_unseen"],
        fresh["fresh_uniprot_calibration"]["non_artifact_unseen"],
    ]
    v30_gof = [b["v3_0_mondrian_singletons"]["alpha_0.10"]["gof_precision_called"] for b in c_blks]
    v30_lof = [b["v3_0_mondrian_singletons"]["alpha_0.10"]["lof_precision_called"] for b in c_blks]
    v31_lof = [b["v3_1_selective_precision"]["alpha_0.10"]["lof_precision_called"] for b in c_blks]
    v31_n = [b["v3_1_selective_precision"]["alpha_0.10"]["n_called_lof"] for b in c_blks]

    x = np.arange(len(cohorts))
    w = 0.24
    b1 = ax.bar(x - w, v30_gof, width=w, color="#ef4444", label="v3.0 Mondrian CONFIDENT_GOF PPV (broken)")
    b2 = ax.bar(x, v30_lof, width=w, color="#94a3b8", label="v3.0 Mondrian CONFIDENT_LOF PPV")
    b3 = ax.bar(x + w, v31_lof, width=w, color="#0ea5e9", label="v3.1 Selective CONFIDENT_LOF PPV (0 false GOF)")

    for bar, v in zip(b1, v30_gof):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v*100:.1f}%", ha="center", va="bottom", fontsize=7.6, color="#b91c1c", fontweight="bold")
    for bar, v in zip(b2, v30_lof):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v*100:.1f}%", ha="center", va="bottom", fontsize=7.3, color="#475569")
    for bar, v, nc in zip(b3, v31_lof, v31_n):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v*100:.1f}%\n(n={nc})", ha="center", va="bottom", fontsize=7.1, color="#0369a1", fontweight="bold")

    ax.axhline(0.90, color="#0f172a", linestyle="--", linewidth=1.2, label="target precision (90%, alpha=0.10)")
    ax.set_xticks(x)
    ax.set_xticklabels(cohorts, fontsize=8.3)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("empirical call precision (ppv)")
    ax.set_title("b. v3.0 mondrian gof collapse vs v3.1 selective precision control", pad=38)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=2, frameon=False, fontsize=7.5)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG / "fig2_calibration_and_confident_error_postmortem.png", bbox_inches="tight")
    plt.close()


def plot_fig3_fresh_independent_validation(fresh: dict) -> None:
    """fig 3: fresh 3-domain independent validation (uniprot 1,193 unseen genes, civic, card11 & 14 dms)."""
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.8))

    # panel a: fresh 1,193 strictly unseen uniprot genes (all & non-ala/non-phos) showing WG win & Full domain-shift drop
    ax = axes[0]
    u_all = fresh["fresh_uniprot_mutagenesis"]["strictly_unseen_all"]["scores"]
    u_na = fresh["fresh_uniprot_mutagenesis"]["strictly_unseen_non_ala_non_phos"]["scores"]

    order = [
        ("ThermoMPNN -ddG", "ThermoMPNN_neg_ddG", "#94a3b8", "p=0.0003"),
        ("Actual JENNIE", "Actual_JENNIE", "#ef4444", "p=0.0003"),
        ("Shipped Full\n(clinical prior shift)", "Shipped_SignFold_Full", "#f97316", "p=0.0003"),
        ("AF2 -pLDDT", "AF2_neg_pLDDT", "#94a3b8", "p=0.0003"),
        ("ProteinMPNN", "ProteinMPNN_ctx_LLR", "#f59e0b", "p=0.0003"),
        ("ESM-2 650M", "ESM2_LLR", "#64748b", "p=0.0003"),
        ("Shipped Site", "Shipped_SignFold_Site", "#8b5cf6", ""),
        ("Shipped WithinGene\n(pure 3d biophysics)", "Shipped_SignFold_WithinGene", "#0ea5e9", "best"),
    ]
    labels = [o[0] for o in order]
    all_v = [u_all[o[1]]["auroc"] for o in order]
    na_v = [u_na[o[1]]["auroc"] for o in order]
    cols = [o[2] for o in order]

    y = np.arange(len(labels))
    h = 0.36
    ax.barh(y - h / 2, all_v, height=h, color=cols, alpha=0.92, label="all 1,193 unseen genes (n=2,714)")
    ax.barh(y + h / 2, na_v, height=h, color=cols, alpha=0.45, hatch="///", edgecolor="#334155", linewidth=0.4, label="non-Ala/PhosMim 673 genes (n=1,153)")
    for i, (av, nv, (_, _, _, tag)) in enumerate(zip(all_v, na_v, order)):
        suf = f" ({tag})" if tag and tag != "best" else ""
        ax.text(av + 0.006, i - h / 2, f"{av:.3f}{suf}", va="center", fontsize=7.6, fontweight="bold" if tag == "best" else "normal")
        ax.text(nv + 0.006, i + h / 2, f"{nv:.3f}", va="center", fontsize=7.4, color="#334155")

    ax.axvline(0.5, color="#cbd5e1", linestyle="--", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.1)
    ax.invert_yaxis()
    ax.set_xlim(0.48, 0.89)
    ax.set_xlabel("auroc on fresh uniprotkb experimental mutagenesis (zero gene overlap)")
    ax.set_title("a. fresh 1,193 unseen genes: site biophysics wins, clinical prior shifts", pad=28)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=2, frameon=False, fontsize=7.8)
    ax.grid(axis="x", alpha=0.25)

    # panel b: fresh civic oncology, explicit paired card11 gof vs lof, and 14 untouched proteingym human dms
    ax = axes[1]
    civ = fresh["fresh_civic_oncology"]["novel_zero_overlap"]["scores"]
    card = fresh["fresh_card11_paired_gof_vs_lof"]
    dms = list(fresh["fresh_proteingym_dms"].values())
    dms_u = [x for x in dms if x["unseen_in_all_prev"]]

    groups = [
        "CIViC Novel\nOncology\n(n=39, 12g)",
        "CARD11 Paired\nWet-Lab GOF/LOF\n(n=447)",
        "14 Fresh DMS\nExtreme Dir\n(mean)",
        "6 Unseen DMS\nExtreme Dir\n(mean)",
        "14 Fresh DMS\nPathogenicity\n(mean)",
    ]
    sf_vals = [
        civ["Shipped_SignFold_Full"]["auroc"],
        card["auroc"]["SignFold3.1_WG"],
        float(np.mean([x["dir_all_variants"]["SignFold3.1_WG"] for x in dms])),
        float(np.mean([x["dir_all_variants"]["SignFold3.1_WG"] for x in dms_u])),
        float(np.mean([x["path_all_variants"]["SignFold3.1_Path"] for x in dms])),
    ]
    jn_vals = [
        civ["Actual_JENNIE"]["auroc"],
        card["auroc_jennie_matched"]["Actual_JENNIE"],
        float(np.mean([x["dir_jennie_matched"]["Actual_JENNIE"] for x in dms])),
        float(np.mean([x["dir_jennie_matched"]["Actual_JENNIE"] for x in dms_u])),
        float(np.mean([x["path_jennie_matched"]["Actual_JENNIE"] for x in dms])),
    ]
    mp_vals = [
        civ["ProteinMPNN_ctx_LLR"]["auroc"],
        card["auroc"]["ProteinMPNN"],
        float(np.mean([x["dir_all_variants"]["ProteinMPNN"] for x in dms])),
        float(np.mean([x["dir_all_variants"]["ProteinMPNN"] for x in dms_u])),
        float(np.mean([x["path_all_variants"]["ProteinMPNN"] for x in dms])),
    ]
    es_vals = [
        civ["ESM2_LLR"]["auroc"],
        card["auroc"]["ESM2_LLR"],
        float(np.mean([x["dir_all_variants"]["ESM2_LLR"] for x in dms])),
        float(np.mean([x["dir_all_variants"]["ESM2_LLR"] for x in dms_u])),
        float(np.mean([x["path_all_variants"]["ESM2_LLR"] for x in dms])),
    ]

    x = np.arange(len(groups))
    w = 0.19
    for off, name, col, vals in [
        (-1.5 * w, "Actual JENNIE", "#ef4444", jn_vals),
        (-0.5 * w, "ProteinMPNN", "#f59e0b", mp_vals),
        (0.5 * w, "ESM-2 650M", "#64748b", es_vals),
        (1.5 * w, "Shipped SignFold v3.1", "#0ea5e9", sf_vals),
    ]:
        bars = ax.bar(x + off, vals, width=w, color=col, label=name)
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv + 0.010, f"{hv:.2f}", ha="center", va="bottom", fontsize=6.6)

    # show AF2 -pLDDT where it beats all trained models (CIViC 0.960, CARD11 0.912)
    ax.scatter([0, 1], [civ["AF2_neg_pLDDT"]["auroc"], card["auroc"]["AF2_neg_pLDDT"]],
               color="#10b981", marker="D", s=48, zorder=6, edgecolors="black", linewidth=0.6,
               label="AF2 -pLDDT (0.96 CIViC, 0.91 CARD11)")

    ax.axhline(0.5, color="#cbd5e1", linestyle="--", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=7.8)
    ax.set_ylim(0.42, 1.04)
    ax.set_ylabel("auroc")
    ax.set_title("b. fresh civic oncology, paired card11, and 14 untouched dms assays", pad=46)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, frameon=False, fontsize=7.3)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG / "fig3_fresh_independent_validation.png", bbox_inches="tight")
    plt.close()


def plot_fig4_ablation_and_within_gene_forest(v3: dict, ship: dict, fresh: dict) -> None:
    """fig 4: 6-modality ablation ladder and paired within-gene forest plot (clinical + fresh uniprot)."""
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.6))

    # panel a: controlled 6-modality biophysical ablation ladder
    ax = axes[0]
    ab = v3["ablation_ladder"]
    labels = [
        "1. sequence only\n(esm-2 + aa)",
        "2. + 3d geometry,\ngnm & contact graph",
        "3. + thermompnn ddg\n& proteinmpnn",
        "4. + saprot 650m af2\n(3di+aa plm)",
        "5. + pesto 5-ch\n3d interfaces",
        "6. + uniprot 3d\nfunctional distances",
    ]
    site_dir = [r["site_dir_auroc"] for r in ab]
    clogit_wg = [r["clogit_wg_mean"] for r in ab]

    y = np.arange(len(labels))
    h = 0.36
    ax.barh(y - h / 2, site_dir, height=h, color="#0ea5e9", label="site direction auroc (unseen glof genes)")
    ax.barh(y + h / 2, clogit_wg, height=h, color="#7c3aed", label="within-gene clogit auroc (81 bidir genes)")
    for i, (sd, wg) in enumerate(zip(site_dir, clogit_wg)):
        ax.text(sd + 0.004, i - h / 2, f"{sd:.4f}", va="center", fontsize=7.9)
        ax.text(wg + 0.004, i + h / 2, f"{wg:.4f}", va="center", fontsize=7.9)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlim(0.50, 0.80)
    ax.set_xlabel("auroc (5-fold gene-disjoint cv on glof, n=82,150)")
    ax.set_title("a. controlled 6-modality biophysical ablation ladder", pad=28)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=2, frameon=False, fontsize=8.0)
    ax.grid(axis="x", alpha=0.25)

    # panel b: paired gene-level within-gene forest plot (shipped model on clinical & fresh uniprot!)
    ax = axes[1]
    t63 = ship["within_gene_63_non_itan"]["paired_gene_tests"]
    t27 = ship["within_gene_non_glof_ge3"]["paired_gene_tests"]
    t86 = fresh["fresh_uniprot_mutagenesis"]["within_gene_unseen_all"]["paired_gene_tests"]
    t33 = fresh["fresh_uniprot_mutagenesis"]["within_gene_unseen_non_artifact"]["paired_gene_tests"]

    rows = [
        ("Clinical (n=63): Ship Site vs Actual JENNIE", t63["Ship_Site_vs_Actual_JENNIE"]),
        ("Clinical (n=63): Ship WG vs ProteinMPNN", t63["Ship_WG_vs_ProteinMPNN_ctx_LLR"]),
        ("Clinical (n=63): Ship Site vs ESM-2 LLR", t63["Ship_Site_vs_ESM2_LLR"]),
        ("Clinical >=3/cl (n=27): Ship Site vs JENNIE", t27["Ship_Site_vs_Actual_JENNIE"]),
        ("Clinical >=3/cl (n=27): Ship WG vs MPNN", t27["Ship_WG_vs_ProteinMPNN_ctx_LLR"]),
        ("Fresh UniProt (n=86): Ship WG vs JENNIE", t86["Ship_WG_vs_Actual_JENNIE"]),
        ("Fresh UniProt (n=86): Ship WG vs ThermoMPNN", t86["Ship_WG_vs_ThermoMPNN_neg_ddG"]),
        ("Fresh UniProt (n=86): Ship WG vs AF2 -pLDDT", t86["Ship_WG_vs_AF2_neg_pLDDT"]),
        ("Fresh UniProt (n=86): Ship WG vs ProteinMPNN", t86["Ship_WG_vs_ProteinMPNN_ctx_LLR"]),
        ("Fresh UniProt (n=86): Ship WG vs ESM-2 LLR", t86["Ship_WG_vs_ESM2_LLR"]),
        ("Fresh Non-Ala (n=33): Ship WG vs JENNIE", t33["Ship_WG_vs_Actual_JENNIE"]),
    ]
    yp = np.arange(len(rows))
    for i, (lbl, t) in enumerate(rows):
        d = t["delta_mean"]
        lo, hi = t["ci_low"], t["ci_high"]
        wp = t["wilcoxon_p"]
        sig = wp < 0.05
        col = "#0ea5e9" if sig else "#64748b"
        ax.errorbar(d, i, xerr=[[max(0.0, d - lo)], [max(0.0, hi - d)]], fmt="o", color=col, ecolor=col, elinewidth=1.9, capsize=3.2, markersize=5.5)
        ax.text(hi + 0.012, i, f"{d:+.3f} (p={wp:.4f})", va="center", fontsize=7.6, color="#0f172a", fontweight="bold" if sig else "normal")

    ax.axvline(0.0, color="#ef4444", linestyle="--", linewidth=1.1)
    ax.set_yticks(yp)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlim(-0.15, 0.65)
    ax.set_xlabel("paired mean per-gene auroc delta (95% gene-bootstrap ci, wilcoxon p)")
    ax.set_title("b. exact shipped model within-gene paired tests (clinical & fresh)", pad=14)
    ax.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG / "fig4_ablation_and_within_gene_fresh.png", bbox_inches="tight")
    plt.close()


def plot_fig5_novelty_and_orthogonal_value(nov: dict) -> None:
    """fig 5: novelty vs frontier 2025/2026 foundation models, official logofunc, orthogonal added value, and selective risk."""
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4))

    # panel a: glof oof equal-gene auroc vs frontier foundation models (1,891 unseen genes, n=22,920)
    ax = axes[0]
    gf = nov["frontier_and_logofunc_benchmarks"]["glof_oof_vs_frontier_models"]["scores"]
    order = [
        ("AlphaMissense", "AlphaMissense_neg", "#94a3b8"),
        ("Evo2 7B", "Evo2_LLR", "#94a3b8"),
        ("ESM-1v 650M", "ESM1v_650M_LLR", "#94a3b8"),
        ("SaProt 650M", "SaProt_650M_LLR", "#64748b"),
        ("ESM-3 1.4B", "ESM3_1.4B_LLR", "#64748b"),
        ("ESM-2 650M", "ESM2_650M_LLR", "#64748b"),
        ("ThermoMPNN", "ThermoMPNN_neg_ddG", "#f59e0b"),
        ("ProteinMPNN", "ProteinMPNN_ctx_LLR", "#f59e0b"),
        ("ESM-IF1", "ESM_IF1_LLR", "#f59e0b"),
        ("AF2 -pLDDT", "AF2_neg_pLDDT", "#10b981"),
        ("SignFold WG OOF", "SignFold_WithinGene_OOF", "#8b5cf6"),
        ("SignFold Site OOF", "SignFold_Site_OOF", "#0284c7"),
        ("SignFold Full OOF", "SignFold_Full_OOF", "#0ea5e9"),
    ]
    y = np.arange(len(order))
    vals = [gf[k]["eq_gene_auroc"] for _, k, _ in order]
    cols = [c for _, _, c in order]
    ax.barh(y, vals, color=cols, height=0.72)
    for i, v in enumerate(vals):
        ax.text(v + 0.008, i, f"{v:.3f}", va="center", fontsize=7.6, fontweight="bold" if i >= 11 else "normal")
    ax.axvline(0.5, color="#cbd5e1", linestyle="--", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([o[0] for o in order], fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(0.38, 0.88)
    ax.set_xlabel("equal-gene auroc (glof 5-fold oof, 1,891 unseen genes)")
    ax.set_title("a. signfold vs frontier foundation models", pad=12)
    ax.grid(axis="x", alpha=0.25)

    # panel b: orthogonal incremental oof auroc when adding signfold on top of existing baselines
    ax = axes[1]
    o401 = nov["orthogonal_incremental_added_value"]["unseen_401_clinical_incremental"]
    o153 = nov["orthogonal_incremental_added_value"]["unseen_153_non_itan_vs_logofunc_incremental"]
    oup = nov["orthogonal_incremental_added_value"]["fresh_uniprot_unseen_incremental"]
    rows = [
        ("401 Clin: +SF on JENNIE", o401["Actual_JENNIE"]["oof_eq_auroc_base"], o401["Actual_JENNIE"]["oof_eq_auroc_plus_signfold"], o401["Actual_JENNIE"]["delta_eq_auroc_p"]),
        ("401 Clin: +SF on ALL 6 stacked", o401["ALL_6_EXISTING_BASELINES_STACKED"]["oof_eq_auroc_base"], o401["ALL_6_EXISTING_BASELINES_STACKED"]["oof_eq_auroc_plus_signfold"], o401["ALL_6_EXISTING_BASELINES_STACKED"]["delta_eq_auroc_p"]),
        ("153 Non-Itan: +SF on LoGoFunc", o153["Official_LoGoFunc"]["oof_auroc_base"], o153["Official_LoGoFunc"]["oof_auroc_plus_signfold"], o153["Official_LoGoFunc"]["delta_auroc_p"]),
        ("153 Non-Itan: +SF on ALL 6+LF", o153["ALL_6_INCLUDING_LOGOFUNC_STACKED"]["oof_auroc_base"], o153["ALL_6_INCLUDING_LOGOFUNC_STACKED"]["oof_auroc_plus_signfold"], o153["ALL_6_INCLUDING_LOGOFUNC_STACKED"]["delta_auroc_p"]),
        ("774 UniProt: +SF on LoGoFunc", oup["Official_LoGoFunc"]["oof_auroc_base"], oup["Official_LoGoFunc"]["oof_auroc_plus_signfold"], oup["Official_LoGoFunc"]["delta_auroc_p"]),
        ("774 UniProt: +SF on JENNIE", oup["Actual_JENNIE"]["oof_auroc_base"], oup["Actual_JENNIE"]["oof_auroc_plus_signfold"], oup["Actual_JENNIE"]["delta_auroc_p"]),
        ("774 UniProt: +SF on ALL 6+LF", oup["ALL_6_EXISTING_BASELINES_STACKED"]["oof_auroc_base"], oup["ALL_6_EXISTING_BASELINES_STACKED"]["oof_auroc_plus_signfold"], oup["ALL_6_EXISTING_BASELINES_STACKED"]["delta_auroc_p"]),
    ]
    yp = np.arange(len(rows))
    h = 0.36
    base_v = [r[1] for r in rows]
    plus_v = [r[2] for r in rows]
    ax.barh(yp - h / 2, base_v, height=h, color="#94a3b8", label="existing baseline(s) oof")
    ax.barh(yp + h / 2, plus_v, height=h, color="#0ea5e9", label="+ signfold oof")
    for i, (_, bv, pv, pval) in enumerate(rows):
        d = pv - bv
        sig = "*" if pval < 0.05 else ""
        ax.text(max(bv, pv) + 0.008, i, f"{d:+.3f} (p={pval:.3f}){sig}", va="center", fontsize=7.4, fontweight="bold" if pval < 0.05 else "normal")
    ax.set_yticks(yp)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlim(0.45, 1.03)
    ax.set_xlabel("5-fold gene-disjoint oof auroc")
    ax.set_title("b. orthogonal added value beyond existing methods", pad=26)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=2, frameon=False, fontsize=7.8)
    ax.grid(axis="x", alpha=0.25)

    # panel c: selective precision >=90% pass/fail matrix across 4 independent cohorts
    ax = axes[2]
    scoh = nov["selective_calibration_novelty"]["cohorts"]
    methods = [
        ("SignFold v3.1\n(gene-clustered)", "signfold_v31_gene_clustered_selective"),
        ("i.i.d. Selective\n(no gene cluster)", "iid_variant_selective_no_gene_cluster"),
        ("Mondrian\nSingletons", "mondrian_conformal_singletons"),
        ("Actual JENNIE\n(naive 0.1/0.9)", "actual_jennie_naive_0.10_0.90"),
        ("Official LoGoFunc\n(naive 0.1/0.9)", "official_logofunc_naive_0.10_0.90"),
    ]
    c_keys = [
        ("GLOF\nOOF", "glof_oof_1891_genes"),
        ("401\nClin", "unseen_401_clinical"),
        ("1,193\nUniProt", "fresh_uniprot_1193_genes"),
        ("CIViC\nShift", "fresh_civic_shift_39"),
    ]
    mat = np.full((len(methods), len(c_keys)), np.nan)
    ann = [[""] * len(c_keys) for _ in range(len(methods))]
    for r, (_, mk) in enumerate(methods):
        for c, (_, ck) in enumerate(c_keys):
            entry = scoh[ck].get(mk)
            if entry is None:
                ann[r][c] = "n/a"
                continue
            ok = bool(entry["meets_90pct_precision_on_all_called_classes"])
            mat[r, c] = 1.0 if ok else 0.0
            if entry["n_called"] == 0:
                ann[r][c] = "PASS\n(0 err)"
            else:
                ppv = min(x for x in (entry["lof_ppv"], entry["gof_ppv"]) if x is not None)
                ann[r][c] = f"{'PASS' if ok else 'FAIL'}\n{ppv*100:.1f}%"

    cmap = plt.matplotlib.colors.ListedColormap(["#fca5a5", "#86efac"])
    ax.imshow(np.nan_to_num(mat, nan=-1.0), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for r in range(len(methods)):
        for c in range(len(c_keys)):
            if np.isnan(mat[r, c]):
                ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color="#e2e8f0"))
            ax.text(c, r, ann[r][c], ha="center", va="center", fontsize=7.6,
                    fontweight="bold" if r == 0 else "normal",
                    color="#065f46" if mat[r, c] == 1.0 else ("#991b1b" if mat[r, c] == 0.0 else "#475569"))
    ax.set_xticks(np.arange(len(c_keys)))
    ax.set_xticklabels([ck[0] for ck in c_keys], fontsize=8.0)
    ax.set_yticks(np.arange(len(methods)))
    ax.set_yticklabels([m[0] for m in methods], fontsize=8.0)
    ax.set_title("c. >=90% precision guarantee (worst called class)", pad=12)

    plt.tight_layout()
    plt.savefig(FIG / "fig5_novelty_and_orthogonal_value.png", bbox_inches="tight")
    plt.close()


def plot_fig6_decision_utility_and_blinded_study(ut: dict, p1: dict, p2: dict, mm80: dict | None = None) -> None:
    """fig 6: clinical decision curves, wet-lab assays saved, and blinded crossover studies."""
    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.5))

    # panel a: clinical decision curve net benefit at harm ratios H=2:1, 4:1, 9:1 on 401 unseen genes
    ax = axes[0]
    d401 = ut["clinical_decision_curve_401_unseen"]
    d153 = ut["clinical_decision_curve_153_non_itan_vs_logofunc"]
    hs = ["H_2to1", "H_4to1", "H_9to1"]
    x = np.arange(len(hs))
    strats = [
        ("SignFold Sel (a=0.20, H<=4)", d401["signfold_v31_selective_alpha20"], "#0284c7", "p-"),
        ("SignFold Sel (a=0.10)", d401["signfold_v31_selective_alpha10"], "#38bdf8", "o--"),
        ("SignFold v3.2 Conflict-Guard", d401["signfold_v32_conflict_guarded_alpha10"], "#10b981", "s-"),
        ("Actual JENNIE (0.1/0.9)", d401["actual_jennie_p10_p90"], "#ef4444", "^-"),
        ("Official LoGoFunc (153g)", d153["official_logofunc_p10_p90"], "#f59e0b", "D-"),
        ("Treat-All-LOF", d401["treat_all_as_LOF"], "#64748b", "x:"),
    ]
    for lbl, blk, col, fmt in strats:
        ys = [blk["net_benefit"][h]["net_benefit_per_variant"] for h in hs]
        ax.plot(x, ys, fmt, color=col, lw=2.0, markersize=6, label=lbl)
    ax.axhline(0.0, color="#0f172a", linestyle="--", lw=1.1, label="Defer-All-to-Assay (NB=0)")
    ax.set_xticks(x)
    ax.set_xticklabels(["H = 2:1\n(low risk)", "H = 4:1\n(moderate)", "H = 9:1\n(high stakes)"], fontsize=8.3)
    ax.set_ylim(-0.60, 0.72)
    ax.set_ylabel("net decision benefit per variant")
    ax.set_title("a. clinical decision curve (401 & 153 unseen genes)", pad=12)
    ax.legend(loc="lower left", fontsize=7.3, framealpha=0.95)
    ax.grid(alpha=0.25)

    # panel b: wet-lab gof screening assays saved vs random to reach 50% gof recall
    ax = axes[1]
    wu = ut["wetlab_gof_screening_1193_unseen_uniprot"]
    wc = ut["wetlab_gof_screening_card11_paired"]
    models = [
        ("Actual JENNIE", "Actual_JENNIE", "#ef4444"),
        ("AF2 -pLDDT", "AF2_neg_pLDDT", "#10b981"),
        ("ProteinMPNN", "ProteinMPNN_ctx_LLR", "#f59e0b"),
        ("Official LoGoFunc", "Official_LoGoFunc", "#8b5cf6"),
        ("ESM-2 650M", "ESM2_650M_LLR", "#64748b"),
        ("SignFold WithinGene", "Shipped_SignFold_WithinGene", "#0ea5e9"),
    ]
    ym = np.arange(len(models))
    h = 0.36
    u_saved = [wu[k]["assays_saved_vs_random_for_50pct_recall"] for _, k, _ in models]
    c_saved = [wc[k]["assays_saved_vs_random_for_50pct_recall"] for _, k, _ in models]
    ax.barh(ym - h / 2, u_saved, height=h, color=[m[2] for m in models], alpha=0.92, label="774 unseen UniProt genes (n=1,269)")
    ax.barh(ym + h / 2, c_saved, height=h, color=[m[2] for m in models], alpha=0.42, hatch="///", edgecolor="#334155", lw=0.4, label="paired CARD11 screen (n=498)")
    for i, (us, cs) in enumerate(zip(u_saved, c_saved)):
        ax.text(max(us, 0) + 6, i - h / 2, f"+{us}", va="center", fontsize=7.6, fontweight="bold" if i == 5 else "normal")
        if cs >= 0:
            ax.text(cs + 6, i + h / 2, f"+{cs}", va="center", fontsize=7.4, color="#334155")
        else:
            ax.text(6, i + h / 2, f"{cs}", va="center", fontsize=7.4, color="#b91c1c")
    ax.axvline(0, color="#0f172a", lw=0.9)
    ax.set_yticks(ym)
    ax.set_yticklabels([m[0] for m in models], fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(-25, 465)
    ax.set_xlabel("wet-lab assays saved vs random for 50% gof recall")
    ax.set_title("b. wet-lab gof discovery efficiency", pad=26)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=1, frameon=False, fontsize=7.6)
    ax.grid(axis="x", alpha=0.25)

    # panel c: blinded crossover ai-analyst studies (Pilot 1 50:50 regression, Pilot 2 v3.2 fix, and MultiModel-80 480 decisions)
    ax = axes[2]
    if mm80 is not None:
        groups = [
            "Pilot 1 (v3.1)\n50:50 Shift\nClin NB H4",
            "Pilot 2 (v3.2)\n40g Real\nClin NB H4",
            "MM80 (3 Mod)\n80g High-Risk\nNB H9",
            "MM80 (3 Mod)\nWDER %\n(p=0.007*)",
            "MM80 (3 Mod)\nAssay Acc\n(p=0.0005*)",
        ]
        ctrl_vals = [
            p1["by_domain"]["clinical_unseen_gene"]["control"]["net_benefit_H4"],
            p2["by_domain"]["clinical_unseen_gene"]["control"]["net_benefit_H4"],
            mm80["high_stakes_H9_summary"]["overall_control_nb_H9"],
            mm80["overall_control"]["wrong_direction_error_rate"],
            mm80["overall_control"]["assay_selection_accuracy"],
        ]
        trt_vals = [
            p1["by_domain"]["clinical_unseen_gene"]["treatment"]["net_benefit_H4"],
            p2["by_domain"]["clinical_unseen_gene"]["treatment"]["net_benefit_H4"],
            mm80["high_stakes_H9_summary"]["overall_treatment_nb_H9"],
            mm80["overall_treatment"]["wrong_direction_error_rate"],
            mm80["overall_treatment"]["assay_selection_accuracy"],
        ]
        pct_cols = {3, 4}
        t_colors = ["#ef4444", "#0ea5e9", "#0ea5e9", "#10b981", "#10b981"]
        title_c = "c. blinded ai-analyst crossover studies (800 decisions)"
    else:
        groups = [
            "Pilot 1 (v3.1)\n50:50 Shift\nClin NB",
            "Pilot 1 (v3.1)\n50:50 Shift\nExp NB",
            "Pilot 2 (v3.2)\n20% Real\nClin NB",
            "Pilot 2 (v3.2)\n20% Real\nOverall NB",
            "Pilot 2 (v3.2)\nAssay Acc\n(p=0.0005)",
        ]
        ctrl_vals = [
            p1["by_domain"]["clinical_unseen_gene"]["control"]["net_benefit_H4"],
            p1["by_domain"]["experimental_mutagenesis_unseen_gene"]["control"]["net_benefit_H4"],
            p2["by_domain"]["clinical_unseen_gene"]["control"]["net_benefit_H4"],
            p2["overall_control"]["net_benefit_H4"],
            p2["overall_control"]["assay_selection_accuracy"],
        ]
        trt_vals = [
            p1["by_domain"]["clinical_unseen_gene"]["treatment"]["net_benefit_H4"],
            p1["by_domain"]["experimental_mutagenesis_unseen_gene"]["treatment"]["net_benefit_H4"],
            p2["by_domain"]["clinical_unseen_gene"]["treatment"]["net_benefit_H4"],
            p2["overall_treatment"]["net_benefit_H4"],
            p2["overall_treatment"]["assay_selection_accuracy"],
        ]
        pct_cols = {4}
        t_colors = ["#ef4444", "#0ea5e9", "#0ea5e9", "#0ea5e9", "#10b981"]
        title_c = "c. blinded ai-analyst pilots (160 + 160 decisions)"

    xg = np.arange(len(groups))
    w = 0.34
    b_c = ax.bar(xg - w / 2, ctrl_vals, width=w, color="#94a3b8")
    b_t = ax.bar(xg + w / 2, trt_vals, width=w, color=t_colors)
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor="#94a3b8", label="Control (LoGoFunc + JENNIE + 3D)"),
        Patch(facecolor="#0ea5e9", label="Treatment (+ SignFold; green = p<0.01, red = 50:50 shift)"),
    ]
    for bars in (b_c, b_t):
        for bi, bar in enumerate(bars):
            hv = bar.get_height()
            va = "bottom" if hv >= 0 else "top"
            off = 0.02 if hv >= 0 else -0.02
            txt_v = f"{hv*100:.1f}%" if bi in pct_cols else f"{hv:+.2f}"
            ax.text(bar.get_x() + bar.get_width() / 2, hv + off, txt_v, ha="center", va=va, fontsize=6.8, fontweight="bold")
    ax.axhline(0.0, color="#0f172a", lw=0.9)
    ax.set_xticks(xg)
    ax.set_xticklabels(groups, fontsize=7.0)
    ax.set_ylim(-0.78, 0.98)
    ax.set_ylabel("net benefit, error rate, or accuracy")
    ax.set_title(title_c, pad=26)
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=1, frameon=False, fontsize=7.0)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG / "fig6_decision_utility_and_blinded_study.png", bbox_inches="tight")
    plt.close()


def plot_fig7_signfold_added_value(nov: dict) -> None:
    """show the change in pooled auroc on the same uniprot variants for every row."""
    rows = nov["orthogonal_incremental_added_value"]["fresh_uniprot_unseen_incremental"]
    labels = {
        "ThermoMPNN_neg_ddG": "thermompnn",
        "Actual_JENNIE": "jennie",
        "AF2_neg_pLDDT": "af2 confidence",
        "ProteinMPNN_ctx_LLR": "proteinmpnn",
        "ESM2_650M_LLR": "esm-2 650m",
        "Official_LoGoFunc": "logofunc",
        "ALL_6_EXISTING_BASELINES_STACKED": "all six",
    }

    # keep the zero line, estimates and both confidence limits on the same scale.
    def x(value: float) -> float:
        return 180 + 1400 * value

    svg = ['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 360" width="800" height="450"
    role="img" aria-labelledby="title description">
<title id="title">change in auroc after adding signfold on uniprot</title>
<desc id="description">dots mark changes in cross-validated auroc. lines show 95% confidence intervals from resampling genes.</desc>
<style>
  svg { font: 18px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        font-variant-numeric: tabular-nums; color: #33475b; background: var(--paper);
        --paper: #fff; --highlight: #e6f6f3 }
  text { fill: currentColor; dominant-baseline: middle }
  .grid { stroke: #dee5ed }
  .zero { stroke: #8293a6; stroke-width: 1.5 }
  .axis { font-size: 17px; text-anchor: middle }
  .value { paint-order: stroke; stroke: var(--paper); stroke-width: 5px }
  .interval { stroke: currentColor; stroke-width: 1.8; fill: none }
  .combined { color: #006d68; font-weight: 600; --paper: var(--highlight) }
  .combined .interval { stroke-width: 2.7 }
  .band { fill: var(--highlight) }
  @media (prefers-color-scheme: dark) {
    svg { color: #d1d9e0; --paper: #0d1117; --highlight: #10302e }
    .grid { stroke: #303d49 }
    .combined { color: #69dfcb }
  }
</style>
<rect class="band" x="0" y="284" width="640" height="40" rx="5"/>
<g font-weight="600">
  <text x="14" y="22">baseline</text>
  <text x="180" y="22">change in auroc with signfold (95% ci)</text>
</g>
<path class="grid" d="M0 43H640"/>''']
    for tick in range(0, 26, 5):
        pos = x(tick / 100)
        style = "grid" if tick else "zero"
        label = f"+{tick / 100:.2f}" if tick else "0"
        svg.append(f'<path class="{style}" d="M{pos:g} 43V324"/>')
        svg.append(f'<text class="axis" x="{pos:g}" y="344">{label}</text>')

    for i, (key, name) in enumerate(labels.items()):
        row = rows[key]
        delta = row["delta_auroc"]
        lo, hi = row["delta_auroc_ci"]
        left, right = x(lo), x(hi)
        style = "combined" if key == "ALL_6_EXISTING_BASELINES_STACKED" else "single"
        svg.append(f'''<g class="{style}" transform="translate(0 {64 + 40 * i})">
  <title>{name}, {delta:+.4f} (95% ci {lo:+.4f} to {hi:+.4f})</title>
  <text x="14" y="1">{name}</text>
  <path class="interval" d="M{left:g} -5v10m0 -5H{right:g}m0 -5v10"/>
  <circle cx="{x(delta):g}" cy="0" r="5" fill="currentColor"/>
  <text class="value" x="{right + 12:g}" y="1">{delta:+.3f}</text>
</g>''')
    svg.append("</svg>\n")
    (FIG / "fig7_signfold_added_value.svg").write_text("\n".join(svg), encoding="utf-8")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    v3 = json.loads(V3_AUDIT.read_text())
    ship = json.loads(SHIP_AUDIT.read_text())
    fresh = json.loads(FRESH_AUDIT.read_text())

    plot_fig1_shipped_vs_cv5_401(ship)
    plot_fig2_calibration_and_postmortem(ship, fresh)
    plot_fig3_fresh_independent_validation(fresh)
    plot_fig4_ablation_and_within_gene_forest(v3, ship, fresh)
    n_gen = 4
    if NOVELTY_AUDIT.exists():
        novelty = json.loads(NOVELTY_AUDIT.read_text())
        plot_fig5_novelty_and_orthogonal_value(novelty)
        plot_fig7_signfold_added_value(novelty)
        n_gen += 2
    if UTILITY_AUDIT.exists() and PILOT1_RES.exists() and PILOT2_RES.exists():
        plot_fig6_decision_utility_and_blinded_study(
            json.loads(UTILITY_AUDIT.read_text()),
            json.loads(PILOT1_RES.read_text()),
            json.loads(PILOT2_RES.read_text()),
            json.loads(MM80_RES.read_text()) if MM80_RES.exists() else None,
        )
        n_gen += 1
    print(f"generated {n_gen} signfold v3.2 figures in {FIG}")


if __name__ == "__main__":
    main()
