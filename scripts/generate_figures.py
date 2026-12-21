"""generate publication-quality benchmark, biophysics, ablation, and conformal safety figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 180,
})


def plot_fig1_pareto_and_shortcut(zs_data: dict, final_data: dict) -> None:
    """fig 1: pathogenicity vs unseen-gene direction AND unseen-gene vs within-gene bidirectional."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0))

    # panel a: pathogenicity auroc vs unseen-gene direction auroc
    ax = axes[0]
    zs = zs_data.get("zero_shot_and_published", {})
    hl = final_data.get("headline_gene_disjoint", {})

    pts_a = []
    for k, v in zs.items():
        if "(published)" in k:
            short = k.replace(" (published)", "")
            pts_a.append((short, v["path_auroc"], v["dir_auroc_oriented"], "#64748b", "o"))
    if "Zero-Shot: Fold-vs-Func Residual (ours!)" in zs:
        v = zs["Zero-Shot: Fold-vs-Func Residual (ours!)"]
        pts_a.append(("Fold-vs-Func Residual (0-shot)", v["path_auroc"], v["dir_auroc_oriented"], "#f59e0b", "D"))
    if "JENNIE_repro_WT_mean" in hl:
        v = hl["JENNIE_repro_WT_mean"]
        pts_a.append(("JENNIE baseline (WT-mean)", v["path_auroc"], v["dir_auroc"], "#ef4444", "s"))
    if "SignFold_Hybrid_Site" in hl:
        v = hl["SignFold_Hybrid_Site"]
        pts_a.append(("SignFold Site (gene-invariant)", v["path_auroc"], v["dir_auroc"], "#8b5cf6", "^"))
    if "SignFold_Hybrid_FullBayes" in hl:
        v = hl["SignFold_Hybrid_FullBayes"]
        pts_a.append(("SignFold Full (Bayes)", v["path_auroc"], v["dir_auroc"], "#0ea5e9", "*"))

    for label, px, py, col, mk in pts_a:
        sz = 180 if mk == "*" else 85
        ax.scatter(px, py, c=col, marker=mk, s=sz, zorder=4, edgecolors="white", linewidth=0.7)
        dx, dy = 0.006, 0.006
        if "SignFold Full" in label:
            dx, dy = -0.14, 0.012
        elif "SignFold Site" in label:
            dx, dy = -0.16, -0.025
        elif "AlphaMissense" in label:
            dx, dy = -0.10, -0.025
        ax.annotate(label, (px, py), xytext=(px + dx, py + dy), fontsize=8.5, color="#1e293b")

    ax.axhline(0.5, color="#cbd5e1", linestyle="--", linewidth=1)
    ax.set_xlabel("pathogenicity auroc (pathogenic vs neutral)")
    ax.set_ylabel("direction auroc on unseen genes (gof vs lof)")
    ax.set_title("a. solving the pathogenicity-direction tradeoff")
    ax.set_xlim(0.60, 1.00)
    ax.set_ylim(0.45, 0.96)
    ax.grid(alpha=0.25)

    # panel b: unseen-gene direction vs within-gene bidirectional auroc (exposing gene shortcut)
    ax = axes[1]
    pts_b = []
    for k, v in zs.items():
        if "(published)" in k:
            short = k.replace(" (published)", "")
            pts_b.append((short, v["dir_auroc_oriented"], v["within_gene_mean_oriented"], "#64748b", "o"))
    if "Zero-Shot: Fold-vs-Func Residual (ours!)" in zs:
        v = zs["Zero-Shot: Fold-vs-Func Residual (ours!)"]
        pts_b.append(("Fold-vs-Func Residual (0-shot)", v["dir_auroc_oriented"], v["within_gene_mean_oriented"], "#f59e0b", "D"))
    if "JENNIE_repro_WT_mean" in hl:
        v = hl["JENNIE_repro_WT_mean"]
        pts_b.append(("JENNIE baseline (gene shortcut)", v["dir_auroc"], v["wg_mean_auroc"], "#ef4444", "s"))
    if "SignFold3D_Site_RankNet" in hl:
        v = hl["SignFold3D_Site_RankNet"]
        pts_b.append(("SignFold-3D Site (+RankNet)", v["dir_auroc"], v["wg_mean_auroc"], "#a855f7", "P"))
    if "SignFold_Hybrid_Site" in hl:
        v = hl["SignFold_Hybrid_Site"]
        pts_b.append(("SignFold Site (gene-invariant)", v["dir_auroc"], v["wg_mean_auroc"], "#7c3aed", "^"))
    if "SignFold_Hybrid_FullBayes" in hl:
        v = hl["SignFold_Hybrid_FullBayes"]
        pts_b.append(("SignFold Full (Bayes)", v["dir_auroc"], v["wg_mean_auroc"], "#0ea5e9", "*"))

    for label, px, py, col, mk in pts_b:
        sz = 180 if mk == "*" else 85
        ax.scatter(px, py, c=col, marker=mk, s=sz, zorder=4, edgecolors="white", linewidth=0.7)
        dx, dy = 0.006, 0.006
        if "JENNIE" in label:
            dx, dy = -0.14, -0.025
        elif "SignFold Full" in label:
            dx, dy = -0.14, -0.028
        elif "SignFold Site" in label:
            dx, dy = -0.15, 0.012
        ax.annotate(label, (px, py), xytext=(px + dx, py + dy), fontsize=8.5, color="#1e293b")

    ax.axhline(0.5, color="#ef4444", linestyle="--", linewidth=1, alpha=0.6)
    ax.text(0.505, 0.505, "gene-shortcut chance floor (0.50)", fontsize=8, color="#dc2626")
    ax.set_xlabel("unseen-gene direction auroc (all genes)")
    ax.set_ylabel("within-gene bidirectional auroc (96 dual-mechanism genes)")
    ax.set_title("b. escaping the gene-shortcut trap")
    ax.set_xlim(0.48, 0.96)
    ax.set_ylim(0.46, 0.90)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG / "fig1_pareto_and_gene_shortcut.png", bbox_inches="tight")
    plt.close()


def plot_fig2_ablations_and_bidir(final_data: dict) -> None:
    """fig 2: controlled component ablation ladder and bidirectional gene spotlight."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # panel a: component ablations
    ax = axes[0]
    ab = final_data.get("ablation_table", [])
    hl = final_data.get("headline_gene_disjoint", {})
    labels = [r["ablation"] for r in ab]
    dir_vals = [r["dir_auroc_unseen_genes"] for r in ab]
    wg_vals = [r["within_gene_mean_auroc"] for r in ab]

    if "SignFold_Hybrid_Site" in hl:
        labels.append("7. + SignFold-3D Graph + RankNet (Site)")
        dir_vals.append(hl["SignFold_Hybrid_Site"]["dir_auroc"])
        wg_vals.append(hl["SignFold_Hybrid_Site"]["wg_mean_auroc"])
    if "SignFold_Hybrid_FullBayes" in hl:
        labels.append("8. + Isolated Gene Prior (SignFold Full)")
        dir_vals.append(hl["SignFold_Hybrid_FullBayes"]["dir_auroc"])
        wg_vals.append(hl["SignFold_Hybrid_FullBayes"]["wg_mean_auroc"])

    y_pos = np.arange(len(labels))
    h = 0.36
    ax.barh(y_pos - h / 2, dir_vals, height=h, color="#0ea5e9", label="unseen-gene direction auroc")
    ax.barh(y_pos + h / 2, wg_vals, height=h, color="#8b5cf6", label="within-gene bidirectional auroc")
    for i, (dv, wv) in enumerate(zip(dir_vals, wg_vals)):
        ax.text(dv + 0.005, i - h / 2, f"{dv:.3f}", va="center", fontsize=8)
        ax.text(wv + 0.005, i + h / 2, f"{wv:.3f}", va="center", fontsize=8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0.50, 0.96)
    ax.set_xlabel("auroc (5-fold gene-disjoint cv)")
    ax.set_title("a. biophysical component ablation ladder")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(axis="x", alpha=0.25)

    # panel b: spotlight on clinical bidirectional genes (>=5 gof & >=5 lof)
    ax = axes[1]
    spot = final_data.get("bidir_spotlight_ge5", [])[:16]
    if spot:
        gnames = [f"{r['gene']} ({r['n_gof']}G/{r['n_lof']}L)" for r in spot]
        sf_v = [r["signfold_site_auroc"] for r in spot]
        ddg_v = [r["thermompnn_neg_ddg_auroc"] for r in spot]
        jen_v = [r["jennie_repro_auroc"] for r in spot]

        yp = np.arange(len(gnames))
        ax.barh(yp - 0.22, sf_v, height=0.40, color="#7c3aed", label="SignFold-Site (unseen OOF)")
        ax.scatter(ddg_v, yp + 0.18, color="#f59e0b", marker="D", s=36, zorder=4, label="ThermoMPNN -ddG (0-shot)")
        ax.scatter(jen_v, yp + 0.18, color="#ef4444", marker="x", s=42, zorder=4, label="JENNIE baseline")
        ax.axvline(0.5, color="#94a3b8", linestyle="--", linewidth=1)
        ax.set_yticks(yp)
        ax.set_yticklabels(gnames, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlim(0.30, 1.02)
        ax.set_xlabel("within-gene direction auroc")
        ax.set_title("b. unseen-gene bidirectional clinical spotlight")
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG / "fig2_ablations_and_bidirectional_spotlight.png", bbox_inches="tight")
    plt.close()


def plot_fig3_conformal_and_dms(final_data: dict) -> None:
    """fig 3: mondrian conformal safety coverage & wet-lab experimental dms validation."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))

    # panel a: mondrian conformal empirical coverage vs target (1 - alpha)
    ax = axes[0]
    cg = final_data.get("conformal_glof_unseen", {})
    ce = final_data.get("conformal_gera_unseen152", {})
    alphas = [0.05, 0.10, 0.15, 0.20]
    targets = [1.0 - a for a in alphas]

    glof_lof = [cg[f"alpha_{a:.2f}"]["empirical_coverage_lof"] for a in alphas]
    glof_gof = [cg[f"alpha_{a:.2f}"]["empirical_coverage_gof"] for a in alphas]
    gera_all = [ce[f"alpha_{a:.2f}"]["empirical_coverage_all"] for a in alphas]
    glof_sel = [cg[f"alpha_{a:.2f}"]["selective_accuracy"] for a in alphas]

    ax.plot(targets, targets, "k--", linewidth=1.2, label="target guarantee (1 - alpha)")
    ax.plot(targets, glof_lof, "o-", color="#2563eb", linewidth=2, label="GLOF unseen LOF coverage")
    ax.plot(targets, glof_gof, "s-", color="#d946ef", linewidth=2, label="GLOF unseen GOF coverage")
    ax.plot(targets, gera_all, "^--", color="#16a34a", linewidth=2, label="External HGMD unseen-152 coverage")
    ax.plot(targets, glof_sel, "D:", color="#0ea5e9", linewidth=1.8, label="Selective accuracy on called set")
    ax.set_xlabel("target coverage (1 - alpha)")
    ax.set_ylabel("empirical coverage / selective accuracy")
    ax.set_title("a. mondrian split conformal clinical safety audit")
    ax.set_xlim(0.78, 0.97)
    ax.set_ylim(0.75, 1.01)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.25)

    # panel b: experimental wet-lab proteingym dms validation
    ax = axes[1]
    dms = final_data.get("experimental_dms", {})
    if dms:
        names = [f"{v['gene']}\n({k.split('_')[2]})" for k, v in dms.items()]
        sf_a = [v["auroc_signfold_site"] for v in dms.values()]
        rs_a = [v["auroc_foldfunc_resid_zs"] for v in dms.values()]
        dd_a = [v["auroc_thermompnn_neg_ddg"] for v in dms.values()]
        es_a = [v["auroc_esm2_llr"] for v in dms.values()]

        x = np.arange(len(names))
        w = 0.20
        ax.bar(x - 1.5 * w, sf_a, width=w, color="#7c3aed", label="SignFold-Site (unseen)")
        ax.bar(x - 0.5 * w, rs_a, width=w, color="#f59e0b", label="Fold-vs-Func Resid (0-shot)")
        ax.bar(x + 0.5 * w, dd_a, width=w, color="#0ea5e9", label="ThermoMPNN -ddG (0-shot)")
        ax.bar(x + 1.5 * w, es_a, width=w, color="#94a3b8", label="ESM-2 LLR (0-shot)")
        ax.axhline(0.5, color="#cbd5e1", linestyle="--", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=8.5)
        ax.set_ylim(0.35, 1.00)
        ax.set_ylabel("auroc (wet-lab hyperactive gof vs dead lof)")
        ax.set_title("b. zero-clinician-bias wet-lab dms validation")
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG / "fig3_conformal_and_wetlab_dms.png", bbox_inches="tight")
    plt.close()


def main() -> None:
    zs_path = RES / "05_gbdt_and_zeroshot_results.json"
    fn_path = RES / "06_signfold_final_report.json"
    if not zs_path.exists() or not fn_path.exists():
        raise FileNotFoundError("expected result json files under results/ before plotting")
    zs_data = json.loads(zs_path.read_text())
    fn_data = json.loads(fn_path.read_text())

    plot_fig1_pareto_and_shortcut(zs_data, fn_data)
    plot_fig2_ablations_and_bidir(fn_data)
    plot_fig3_conformal_and_dms(fn_data)
    print(f"generated figures in {FIG}")


if __name__ == "__main__":
    main()
