"""generate signfold v3.0 benchmark, ablation, gene-level validation, and conformal figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATH = ROOT / "results" / "v3_audit" / "v3_full_audit.json"
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 180,
})


def plot_fig1_ablation_and_glof(audit: dict) -> None:
    """fig 1: controlled 6-modality ablation ladder and glof gene/family-disjoint generalization."""
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4))

    # panel a: controlled 6-modality ablation ladder
    ax = axes[0]
    ab = audit["ablation_ladder"]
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
    b1 = ax.barh(y - h / 2, site_dir, height=h, color="#0ea5e9", label="site direction auroc (unseen genes)")
    b2 = ax.barh(y + h / 2, clogit_wg, height=h, color="#7c3aed", label="within-gene clogit auroc (81 bidir genes)")
    for i, (sd, wg) in enumerate(zip(site_dir, clogit_wg)):
        ax.text(sd + 0.004, i - h / 2, f"{sd:.4f}", va="center", fontsize=8.1)
        ax.text(wg + 0.004, i + h / 2, f"{wg:.4f}", va="center", fontsize=8.1)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlim(0.50, 0.80)
    ax.set_xlabel("auroc (5-fold gene-disjoint cv on glof, n=82,150)")
    ax.set_title("a. controlled 6-modality biophysical ablation ladder", pad=28)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=2, frameon=False, fontsize=8.2)
    ax.grid(axis="x", alpha=0.25)

    # panel b: glof 5-fold gene-disjoint vs paralog-family-disjoint
    ax = axes[1]
    gm = audit["glof_cv"]["models"]
    fam = audit["glof_cv"]["family_disjoint"]
    names = [
        "ProteinMPNN\n(0-shot)",
        "SaProt 650M\n(0-shot)",
        "ESM-2 650M\n(0-shot)",
        "AF2 -pLDDT\n(0-shot)",
        "SignFold v3\nSite",
        "SignFold v3\nNo-gnomAD",
        "SignFold v3\nFull",
    ]
    dir_v = [
        gm["ProteinMPNN_ctx_LLR"]["dir_auroc"],
        gm["SaProt_LLR"]["dir_auroc"],
        gm["ESM2_LLR"]["dir_auroc"],
        gm["AF2_neg_pLDDT"]["dir_auroc"],
        gm["SignFold3_Site"]["dir_auroc"],
        gm["SignFold3_Full_NoGnomAD"]["dir_auroc"],
        gm["SignFold3_Full"]["dir_auroc"],
    ]
    wg_v = [
        gm["ProteinMPNN_ctx_LLR"]["wg_mean"],
        gm["SaProt_LLR"]["wg_mean"],
        gm["ESM2_LLR"]["wg_mean"],
        gm["AF2_neg_pLDDT"]["wg_mean"],
        gm["SignFold3_Site"]["wg_mean"],
        gm["SignFold3_Full_NoGnomAD"]["wg_mean"],
        gm["SignFold3_Full"]["wg_mean"],
    ]
    x = np.arange(len(names))
    w = 0.36
    ax.bar(x - w / 2, dir_v, width=w, color="#0ea5e9", label="unseen-gene direction auroc")
    ax.bar(x + w / 2, wg_v, width=w, color="#7c3aed", label="within-gene bidirectional auroc (81 genes)")
    for xi, (dv, wv) in enumerate(zip(dir_v, wg_v)):
        ax.text(xi - w / 2, dv + 0.008, f"{dv:.3f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(xi + w / 2, wv + 0.008, f"{wv:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.axhline(fam["full_dir"], color="#0284c7", linestyle=":", linewidth=1.2, label=f"paralog-disjoint full dir ({fam['full_dir']:.3f})")
    ax.axhline(0.7409, color="#ef4444", linestyle="--", linewidth=1.1, label="published jennie glof dir (0.741)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.0)
    ax.set_ylim(0.48, 0.91)
    ax.set_ylabel("auroc")
    ax.set_title("b. glof unseen-gene and within-gene performance", pad=40)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, frameon=False, fontsize=7.8)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG / "fig1_v3_ablation_and_glof.png", bbox_inches="tight")
    plt.close()


def plot_fig2_untouched_unseen_genes(audit: dict) -> None:
    """fig 2: untouched multi-cohort unseen-gene validation (401 genes + oncology & electrophysiology)."""
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4))

    # panel a: all 401 completely unseen human genes (equal-gene-weighted auroc & auprc)
    ax = axes[0]
    s401 = audit["pooled_all_unseen_vs_glof"]["all_unseen_genes_all"]
    sc = s401["scores"]
    eq_t = s401["equal_gene_auroc_tests"]

    order = [
        ("AlphaMissense", "AlphaMissense", "#94a3b8", f"p={eq_t['SignFold3_Full_vs_AlphaMissense']['p_value']:.4f}"),
        ("SaProt 650M", "SaProt_LLR", "#94a3b8", f"p={eq_t['SignFold3_Full_vs_SaProt_LLR']['p_value']:.4f}"),
        ("Actual JENNIE", "Actual_JENNIE", "#ef4444", f"p={eq_t['SignFold3_Full_vs_Actual_JENNIE']['p_value']:.4f}"),
        ("ProteinMPNN", "ProteinMPNN_ctx_LLR", "#f59e0b", f"p={eq_t['SignFold3_Full_vs_ProteinMPNN_ctx_LLR']['p_value']:.4f}"),
        ("ESM-2 650M", "ESM2_LLR", "#64748b", f"p={eq_t['SignFold3_Full_vs_ESM2_LLR']['p_value']:.3f}"),
        ("SignFold v3 Site", "SignFold3_Site", "#8b5cf6", ""),
        ("SignFold v3 No-gnomAD", "SignFold3_Full_NoGnomAD", "#0284c7", ""),
        ("SignFold v3 Full", "SignFold3_Full", "#0ea5e9", "best"),
    ]
    labels = [o[0] for o in order]
    eq_auc = [sc[o[1]]["eq_gene_auroc"] for o in order]
    eq_ap = [sc[o[1]]["eq_gene_auprc"] for o in order]
    cols = [o[2] for o in order]

    y = np.arange(len(labels))
    h = 0.36
    ax.barh(y - h / 2, eq_auc, height=h, color=cols, alpha=0.92, label="equal-gene auroc")
    ax.barh(y + h / 2, eq_ap, height=h, color=cols, alpha=0.45, hatch="///", edgecolor="#334155", linewidth=0.4, label="equal-gene auprc")
    for i, (av, pv, (_, _, _, ptxt)) in enumerate(zip(eq_auc, eq_ap, order)):
        suffix = f" ({ptxt})" if ptxt and ptxt != "best" else ""
        ax.text(av + 0.008, i - h / 2, f"{av:.3f}{suffix}", va="center", fontsize=7.9, fontweight="bold" if ptxt == "best" else "normal")
        ax.text(pv + 0.008, i + h / 2, f"{pv:.3f}", va="center", fontsize=7.6, color="#334155")

    ax.axvline(0.5, color="#cbd5e1", linestyle="--", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlim(0.05, 0.85)
    ax.set_xlabel("equal-gene-weighted score across 401 unseen genes (n=1,475 variants)")
    ax.set_title("a. pooled unseen-gene direction (gene-clustered bootstrap p vs full)", pad=28)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=2, frameon=False, fontsize=8.2)
    ax.grid(axis="x", alpha=0.25)

    # panel b: strictly non-itan oncology (152 unseen genes) & electrophysiology (heyne, 11 genes) vs logofunc & jennie
    ax = axes[1]
    onc = audit["untouched_oncology_ckb_cancer"]["unseen_genes_all"]["scores"]
    hey = audit["untouched_electrophysiology_heyne"]["all_heyne_direction"]["scores"]
    hey_u = audit["untouched_electrophysiology_heyne"]["unseen_genes"]["scores"]

    cohorts = [
        "Oncology CKB+Cancer\n152 Unseen Genes\n(AUROC)",
        "Oncology CKB+Cancer\n152 Unseen Genes\n(AUPRC)",
        "Heyne Ion Channels\nAll 11 Genes\n(AUROC)",
        "Heyne Ion Channels\n5 Unseen Genes\n(AUROC)",
    ]
    series = [
        ("Official LoGoFunc", "#f97316", [onc["Official_LoGoFunc"]["auroc"], onc["Official_LoGoFunc"]["auprc"], hey["Official_LoGoFunc"]["auroc"], hey_u["Official_LoGoFunc"]["auroc"]]),
        ("Actual JENNIE", "#ef4444", [onc["Actual_JENNIE"]["auroc"], onc["Actual_JENNIE"]["auprc"], hey["Actual_JENNIE"]["auroc"], hey_u["Actual_JENNIE"]["auroc"]]),
        ("ProteinMPNN (0-shot)", "#eab308", [onc["ProteinMPNN_ctx_LLR"]["auroc"], onc["ProteinMPNN_ctx_LLR"]["auprc"], hey["ProteinMPNN_ctx_LLR"]["auroc"], hey_u["ProteinMPNN_ctx_LLR"]["auroc"]]),
        ("SignFold v3 No-gnomAD", "#6366f1", [onc["SignFold3_Full_NoGnomAD"]["auroc"], onc["SignFold3_Full_NoGnomAD"]["auprc"], hey["SignFold3_Full_NoGnomAD"]["auroc"], hey_u["SignFold3_Full_NoGnomAD"]["auroc"]]),
        ("SignFold v3 Full", "#0ea5e9", [onc["SignFold3_Full"]["auroc"], onc["SignFold3_Full"]["auprc"], hey["SignFold3_Full"]["auroc"], hey_u["SignFold3_Full"]["auroc"]]),
    ]
    x = np.arange(len(cohorts))
    w = 0.16
    for si, (sname, col, vals) in enumerate(series):
        offset = (si - 2) * w
        bars = ax.bar(x + offset, vals, width=w, color=col, label=sname)
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv + 0.012, f"{hv:.2f}", ha="center", va="bottom", fontsize=6.5)

    ax.axhline(0.5, color="#cbd5e1", linestyle="--", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(cohorts, fontsize=8.0)
    ax.set_ylim(0.08, 1.00)
    ax.set_ylabel("score (auroc / auprc)")
    ax.set_title("b. strictly non-itan oncology & electrophysiology vs published models", pad=40)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=3, frameon=False, fontsize=7.6)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG / "fig2_v3_untouched_unseen_genes.png", bbox_inches="tight")
    plt.close()


def plot_fig3_within_gene_bidirectional(audit: dict) -> None:
    """fig 3: pure within-gene bidirectional separation across all cohorts + paired gene-level deltas."""
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4))

    # panel a: mean per-gene within-gene auroc across 4 bidirectional suites
    ax = axes[0]
    glof_m = audit["glof_cv"]["models"]
    ni63 = audit["pooled_untouched_meta"]["within_gene_non_glof_all"]["within_gene_scores"]
    all69 = audit["pooled_all_unseen_vs_glof"]["all_non_glof_within_gene"]["within_gene_scores"]
    ge3_27 = audit["pooled_all_unseen_vs_glof"]["all_non_glof_within_gene_ge3"]["within_gene_scores"]

    suites = [
        "GLOF CV\n(81 genes)",
        "Untouched Non-Itan\n(63 genes)",
        "All Untouched\n(69 genes)",
        "High-Power >=3/cl\n(27 genes)",
    ]
    models = [
        ("Actual JENNIE", "#ef4444", [0.5000, ni63["Actual_JENNIE"]["mean"], all69["Actual_JENNIE"]["mean"], ge3_27["Actual_JENNIE"]["mean"]]),
        ("ProteinMPNN", "#f59e0b", [glof_m["ProteinMPNN_ctx_LLR"]["wg_mean"], ni63["ProteinMPNN_ctx_LLR"]["mean"], all69["ProteinMPNN_ctx_LLR"]["mean"], ge3_27["ProteinMPNN_ctx_LLR"]["mean"]]),
        ("SaProt 650M", "#10b981", [glof_m["SaProt_LLR"]["wg_mean"], ni63["SaProt_LLR"]["mean"], all69["SaProt_LLR"]["mean"], ge3_27["SaProt_LLR"]["mean"]]),
        ("ESM-2 650M", "#64748b", [glof_m["ESM2_LLR"]["wg_mean"], ni63["ESM2_LLR"]["mean"], all69["ESM2_LLR"]["mean"], ge3_27["ESM2_LLR"]["mean"]]),
        ("SignFold v3 WG", "#8b5cf6", [glof_m["SignFold3_WithinGene"]["wg_mean"], ni63["SignFold3_WithinGene"]["mean"], all69["SignFold3_WithinGene"]["mean"], ge3_27["SignFold3_WithinGene"]["mean"]]),
        ("SignFold v3 Site", "#0ea5e9", [glof_m["SignFold3_Site"]["wg_mean"], ni63["SignFold3_Site"]["mean"], all69["SignFold3_Site"]["mean"], ge3_27["SignFold3_Site"]["mean"]]),
    ]
    x = np.arange(len(suites))
    w = 0.135
    for mi, (mname, col, vals) in enumerate(models):
        off = (mi - 2.5) * w
        bars = ax.bar(x + off, vals, width=w, color=col, label=mname)
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv + 0.005, f"{hv:.2f}", ha="center", va="bottom", fontsize=6.6, rotation=0)

    ax.axhline(0.5, color="#cbd5e1", linestyle="--", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(suites, fontsize=8.0)
    ax.set_ylim(0.45, 0.74)
    ax.set_ylabel("mean per-gene within-gene auroc")
    ax.set_title("a. within-gene separation: signfold v3 leads across all suites", pad=40)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=3, frameon=False, fontsize=7.8)
    ax.grid(axis="y", alpha=0.25)

    # panel b: paired gene-level delta forest plot (95% gene-bootstrap CI + wilcoxon p)
    ax = axes[1]
    t_ni = audit["pooled_untouched_meta"]["within_gene_non_glof_all"]["paired_gene_tests"]
    t_27 = audit["pooled_all_unseen_vs_glof"]["all_non_glof_within_gene_ge3"]["paired_gene_tests"]
    t_gl = audit["glof_cv"]["within_gene_tests"]

    rows = [
        ("External (n=63): SF3 Site vs AlphaMissense", t_ni["SF3_Site_vs_AlphaMissense"]),
        ("External (n=63): SF3 Site vs Actual JENNIE", t_ni["SF3_Site_vs_Actual_JENNIE"]),
        ("External (n=63): SF3 WG vs ProteinMPNN", t_ni["SF3_WG_vs_ProteinMPNN_ctx_LLR"]),
        ("External >=3/cl (n=27): SF3 Site vs JENNIE", t_27["SF3_Site_vs_Actual_JENNIE"]),
        ("External >=3/cl (n=27): SF3 WG vs MPNN", t_27["SF3_WG_vs_ProteinMPNN_ctx_LLR"]),
        ("External >=3/cl (n=27): SF3 Site vs AF2 pLDDT", t_27["SF3_Site_vs_AF2_neg_pLDDT"]),
        ("External >=3/cl (n=27): SF3 Site vs ESM-2", t_27["SF3_Site_vs_ESM2_LLR"]),
        ("GLOF (n=81): SF3 WG vs ESM-2 LLR", t_gl["SF3_WG_vs_ESM2_LLR_ge1"]),
        ("GLOF (n=81): SF3 WG vs SaProt 650M", t_gl["SF3_WG_vs_SaProt_LLR_ge1"]),
    ]
    yp = np.arange(len(rows))
    for i, (lbl, t) in enumerate(rows):
        d = t["delta_mean"]
        lo, hi = t["ci_low"], t["ci_high"]
        wp = t["wilcoxon_p"]
        sig = wp < 0.05
        col = "#0ea5e9" if sig else "#64748b"
        ax.errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt="o", color=col, ecolor=col, elinewidth=2.0, capsize=3.5, markersize=6)
        ax.text(hi + 0.008, i, f"{d:+.3f} (p={wp:.4f})", va="center", fontsize=7.8, color="#0f172a", fontweight="bold" if sig else "normal")

    ax.axvline(0.0, color="#ef4444", linestyle="--", linewidth=1.1)
    ax.set_yticks(yp)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(-0.12, 0.44)
    ax.set_xlabel("paired mean per-gene auroc delta (95% gene-bootstrap ci, wilcoxon p)")
    ax.set_title("b. paired gene-level significance (within-gene bidirectional)", pad=14)
    ax.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG / "fig3_v3_within_gene_bidirectional.png", bbox_inches="tight")
    plt.close()


def plot_fig4_pathogenicity_dms_and_conformal(audit: dict) -> None:
    """fig 4: hgmd unseen-gene pathogenicity + 8 proteingym dms assays + mondrian conformal audit."""
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4))

    # panel a: hgmd unseen-gene pathogenicity + all 8 proteingym dms assays (pathogenicity)
    ax = axes[0]
    hp = audit["untouched_hgmd_pathogenicity"]["all_positions"]
    dms = audit["proteingym_dms"]

    tasks = ["HGMD\n141 Unseen\nGenes"] + [
        f"{v['gene']}\n({'UNSEEN' if v['unseen_in_glof'] else 'DMS'})"
        for v in dms.values()
    ]
    sf_v = [hp["scores"]["SignFold3_Path"]["auroc"]] + [v["path"]["SignFold3_Path"] for v in dms.values()]
    sa_v = [hp["scores"]["SaProt_neg_LLR"]["auroc"]] + [v["path"]["SaProt"] for v in dms.values()]
    es_v = [hp["scores"]["ESM2_neg_LLR"]["auroc"]] + [v["path"]["ESM2_LLR"] for v in dms.values()]
    jn_v = [hp["scores"]["Actual_JENNIE"]["auroc"]] + [v["path"]["Actual_JENNIE"] for v in dms.values()]

    x = np.arange(len(tasks))
    w = 0.20
    ax.bar(x - 1.5 * w, jn_v, width=w, color="#ef4444", label="Actual JENNIE")
    ax.bar(x - 0.5 * w, es_v, width=w, color="#64748b", label="ESM-2 650M")
    ax.bar(x + 0.5 * w, sa_v, width=w, color="#10b981", label="SaProt 650M")
    ax.bar(x + 1.5 * w, sf_v, width=w, color="#0ea5e9", label="SignFold v3 Path")
    # mark AlphaMissense on HGMD unseen genes
    am_hgmd = hp["scores"]["AlphaMissense"]["auroc"]
    ax.scatter([0], [am_hgmd], color="#f59e0b", marker="D", s=55, zorder=6, edgecolors="black", linewidth=0.6, label=f"AlphaMissense on HGMD ({am_hgmd:.3f}, p=0.0048)")

    ax.axhline(0.5, color="#cbd5e1", linestyle="--", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(tasks, fontsize=7.6)
    ax.set_ylim(0.42, 1.00)
    ax.set_ylabel("pathogenicity auroc")
    ax.set_title("a. unseen-gene clinical & wet-lab dms pathogenicity (wins 8/9)", pad=44)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2, frameon=False, fontsize=7.6)
    ax.grid(axis="y", alpha=0.25)

    # panel b: mondrian conformal calibration on glof unseen vs external domain shift
    ax = axes[1]
    cg = audit["conformal_glof"]
    ce = audit["conformal_pooled_unseen"]
    alphas = [0.05, 0.10, 0.15, 0.20]
    targets = [1.0 - a for a in alphas]

    glof_lof = [cg[f"alpha_{a:.2f}"]["cov_lof"] for a in alphas]
    glof_gof = [cg[f"alpha_{a:.2f}"]["cov_gof"] for a in alphas]
    glof_sel = [cg[f"alpha_{a:.2f}"]["sel_acc"] for a in alphas]
    ext_lof = [ce[f"alpha_{a:.2f}"]["empirical_coverage_lof"] for a in alphas]
    ext_gof = [ce[f"alpha_{a:.2f}"]["empirical_coverage_gof"] for a in alphas]

    ax.plot(targets, targets, "k--", linewidth=1.2, label="nominal target (1 - alpha)")
    ax.plot(targets, glof_lof, "o-", color="#2563eb", linewidth=2.0, label="GLOF unseen LOF coverage")
    ax.plot(targets, glof_gof, "s-", color="#d946ef", linewidth=2.0, label="GLOF unseen GOF coverage")
    ax.plot(targets, glof_sel, "D:", color="#0ea5e9", linewidth=1.8, label="GLOF selective accuracy (called)")
    ax.plot(targets, ext_lof, "^--", color="#64748b", linewidth=1.7, label="External somatic+germline LOF (shift)")
    ax.plot(targets, ext_gof, "v--", color="#f97316", linewidth=1.7, label="External somatic+germline GOF (shift)")
    ax.set_xlabel("target coverage (1 - alpha)")
    ax.set_ylabel("empirical coverage / selective accuracy")
    ax.set_title("b. mondrian conformal calibration & domain-shift audit", pad=14)
    ax.set_xlim(0.79, 0.96)
    ax.set_ylim(0.65, 0.99)
    ax.legend(loc="lower right", fontsize=7.6, framealpha=0.95)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG / "fig4_v3_pathogenicity_dms_and_conformal.png", bbox_inches="tight")
    plt.close()


def main() -> None:
    if not AUDIT_PATH.exists():
        raise FileNotFoundError(f"missing v3 audit json at {AUDIT_PATH}")
    audit = json.loads(AUDIT_PATH.read_text())
    plot_fig1_ablation_and_glof(audit)
    plot_fig2_untouched_unseen_genes(audit)
    plot_fig3_within_gene_bidirectional(audit)
    plot_fig4_pathogenicity_dms_and_conformal(audit)
    print(f"generated 4 signfold v3.0 figures in {FIG}")


if __name__ == "__main__":
    main()
