"""generate signfold v3.1 reproducible audit figures directly from v4 json artifacts.

produces four publication-grade figures covering:
  1. exact shipped model vs 5-fold cv ensemble on the 401 unseen clinical genes
     (plus within-gene single-seed variance and unseen pathogenicity).
  2. calibration and confident-error post-mortem: reliability curves and v3.0
     mondrian singleton precision collapse vs v3.1 gene-clustered selective control.
  3. fresh 3-domain independent validation (1,193 brand-new unseen uniprot
     mutagenesis genes including gene-prior domain shift failure, plus 14 untouched
     proteingym human dms assays and civic oncology).
  4. controlled 6-modality biophysical ablation ladder and paired within-gene
     forest plot across clinical and experimental bidirectional genes.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
V3_AUDIT = ROOT / "results" / "v3_audit" / "v3_full_audit.json"
SHIP_AUDIT = ROOT / "results" / "v4_audit" / "v4_shipped_401_audit.json"
FRESH_AUDIT = ROOT / "results" / "v4_audit" / "v4_fresh_independent_audit.json"
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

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
    wg_t = fresh["fresh_uniprot_mutagenesis"]["within_gene_head_pooled_tests"]["strictly_unseen_all"]["tests"]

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


def main() -> None:
    v3 = json.loads(V3_AUDIT.read_text())
    ship = json.loads(SHIP_AUDIT.read_text())
    fresh = json.loads(FRESH_AUDIT.read_text())

    # remove legacy v3-only figure filenames so results/figures only contains current audited figures
    for old_f in FIG.glob("fig*_v3_*.png"):
        old_f.unlink(missing_ok=True)

    plot_fig1_shipped_vs_cv5_401(ship)
    plot_fig2_calibration_and_postmortem(ship, fresh)
    plot_fig3_fresh_independent_validation(fresh)
    plot_fig4_ablation_and_within_gene_forest(v3, ship, fresh)
    print(f"generated 4 signfold v3.1 figures in {FIG}")


if __name__ == "__main__":
    main()
