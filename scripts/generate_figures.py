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


def _annotate(ax, label: str, xy: tuple[float, float], xytext: tuple[float, float], ha: str = "left", weight: str = "normal"):
    ax.annotate(
        label,
        xy=xy,
        xytext=xytext,
        ha=ha,
        va="center",
        fontsize=8.3,
        fontweight=weight,
        color="#0f172a",
        arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.7, "shrinkA": 2, "shrinkB": 4},
    )


def plot_fig1_pareto_and_shortcut(zs_data: dict, final_data: dict) -> None:
    """fig 1: pathogenicity vs unseen-gene direction and unseen-gene vs within-gene bidirectional."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4))

    zs = zs_data.get("zero_shot_and_published", {})
    hl = final_data.get("headline_gene_disjoint", {})

    # panel a: pathogenicity auroc vs unseen-gene direction auroc
    ax = axes[0]
    pts_a = [
        ("AlphaMissense", zs["AlphaMissense (published)"]["path_auroc"], zs["AlphaMissense (published)"]["dir_auroc_oriented"], "#64748b", "o", (0.915, 0.542), "center", "normal"),
        ("ESM-1v", zs["ESM-1v LLR (published)"]["path_auroc"], zs["ESM-1v LLR (published)"]["dir_auroc_oriented"], "#64748b", "o", (0.895, 0.514), "left", "normal"),
        ("ESM-2 650M", zs["ESM-2 LLR (published)"]["path_auroc"], zs["ESM-2 LLR (published)"]["dir_auroc_oriented"], "#64748b", "o", (0.868, 0.618), "center", "normal"),
        ("ESM-3 1.4B", zs["ESM-3 1.4B LLR (published)"]["path_auroc"], zs["ESM-3 1.4B LLR (published)"]["dir_auroc_oriented"], "#64748b", "o", (0.820, 0.544), "center", "normal"),
        ("ESM-IF1", zs["ESM-IF1 LLR (published)"]["path_auroc"], zs["ESM-IF1 LLR (published)"]["dir_auroc_oriented"], "#64748b", "o", (0.712, 0.622), "right", "normal"),
        ("Evo2 1B", zs["Evo2-1B LLR (published)"]["path_auroc"], zs["Evo2-1B LLR (published)"]["dir_auroc_oriented"], "#64748b", "o", (0.692, 0.518), "center", "normal"),
        ("AF2 pLDDT", zs["AF2 pLDDT (published)"]["path_auroc"], zs["AF2 pLDDT (published)"]["dir_auroc_oriented"], "#64748b", "o", (0.778, 0.654), "center", "normal"),
        ("3D-Struct Index (0-shot)", zs["Zero-Shot: 3D-Struct GOF Index (ours!)"]["path_auroc"], zs["Zero-Shot: 3D-Struct GOF Index (ours!)"]["dir_auroc_oriented"], "#f59e0b", "D", (0.742, 0.556), "right", "bold"),
        ("JENNIE repro (WT-mean)", hl["JENNIE_repro_WT_mean"]["path_auroc"], hl["JENNIE_repro_WT_mean"]["dir_auroc"], "#ef4444", "s", (0.740, 0.768), "right", "bold"),
        ("SignFold Within-Gene", hl["SignFold_WithinGene_Spec"]["path_auroc"], hl["SignFold_WithinGene_Spec"]["dir_auroc"], "#a855f7", "P", (0.895, 0.642), "right", "bold"),
        ("SignFold Site (unconf)", hl["SignFold_Hybrid_Site"]["path_auroc"], hl["SignFold_Hybrid_Site"]["dir_auroc"], "#7c3aed", "^", (0.895, 0.684), "right", "bold"),
        ("SignFold Full (Bayes)", hl["SignFold_Hybrid_FullBayes"]["path_auroc"], hl["SignFold_Hybrid_FullBayes"]["dir_auroc"], "#0ea5e9", "*", (0.895, 0.786), "right", "bold"),
    ]
    for label, px, py, col, mk, xy_t, ha, wt in pts_a:
        sz = 220 if mk == "*" else 85
        ax.scatter(px, py, c=col, marker=mk, s=sz, zorder=4, edgecolors="white", linewidth=0.8)
        _annotate(ax, label, (px, py), xy_t, ha=ha, weight=wt)

    ax.axhline(0.5, color="#cbd5e1", linestyle="--", linewidth=1)
    ax.set_xlabel("pathogenicity auroc (pathogenic vs neutral, n=81,377)")
    ax.set_ylabel("direction auroc on unseen genes (gof vs lof, n=23,710)")
    ax.set_title("a. solving the pathogenicity vs direction tradeoff")
    ax.set_xlim(0.58, 0.97)
    ax.set_ylim(0.47, 0.82)
    ax.grid(alpha=0.25)

    # panel b: unseen-gene direction vs within-gene bidirectional auroc
    ax = axes[1]
    pts_b = [
        ("AlphaMissense", zs["AlphaMissense (published)"]["dir_auroc_oriented"], zs["AlphaMissense (published)"]["within_gene_mean_oriented"], "#64748b", "o", (0.548, 0.576), "center", "normal"),
        ("ESM-1v", zs["ESM-1v LLR (published)"]["dir_auroc_oriented"], zs["ESM-1v LLR (published)"]["within_gene_mean_oriented"], "#64748b", "o", (0.506, 0.562), "center", "normal"),
        ("ESM-2 650M", zs["ESM-2 LLR (published)"]["dir_auroc_oriented"], zs["ESM-2 LLR (published)"]["within_gene_mean_oriented"], "#64748b", "o", (0.628, 0.564), "left", "normal"),
        ("ESM-3 1.4B", zs["ESM-3 1.4B LLR (published)"]["dir_auroc_oriented"], zs["ESM-3 1.4B LLR (published)"]["within_gene_mean_oriented"], "#64748b", "o", (0.548, 0.618), "right", "normal"),
        ("ESM-IF1", zs["ESM-IF1 LLR (published)"]["dir_auroc_oriented"], zs["ESM-IF1 LLR (published)"]["within_gene_mean_oriented"], "#64748b", "o", (0.628, 0.594), "left", "normal"),
        ("Evo2 1B", zs["Evo2-1B LLR (published)"]["dir_auroc_oriented"], zs["Evo2-1B LLR (published)"]["within_gene_mean_oriented"], "#64748b", "o", (0.574, 0.520), "left", "normal"),
        ("AF2 pLDDT", zs["AF2 pLDDT (published)"]["dir_auroc_oriented"], zs["AF2 pLDDT (published)"]["within_gene_mean_oriented"], "#64748b", "o", (0.576, 0.678), "center", "normal"),
        ("3D-Struct Index (0-shot)", zs["Zero-Shot: 3D-Struct GOF Index (ours!)"]["dir_auroc_oriented"], zs["Zero-Shot: 3D-Struct GOF Index (ours!)"]["within_gene_mean_oriented"], "#f59e0b", "D", (0.538, 0.648), "center", "bold"),
        ("JENNIE repro\n(gene shortcut)", hl["JENNIE_repro_WT_mean"]["dir_auroc"], hl["JENNIE_repro_WT_mean"]["wg_mean_auroc"], "#ef4444", "s", (0.715, 0.528), "center", "bold"),
        ("SignFold Within-Gene", hl["SignFold_WithinGene_Spec"]["dir_auroc"], hl["SignFold_WithinGene_Spec"]["wg_mean_auroc"], "#a855f7", "P", (0.648, 0.678), "center", "bold"),
        ("SignFold Site (unconf)", hl["SignFold_Hybrid_Site"]["dir_auroc"], hl["SignFold_Hybrid_Site"]["wg_mean_auroc"], "#7c3aed", "^", (0.692, 0.616), "center", "bold"),
        ("SignFold Full (Bayes)", hl["SignFold_Hybrid_FullBayes"]["dir_auroc"], hl["SignFold_Hybrid_FullBayes"]["wg_mean_auroc"], "#0ea5e9", "*", (0.745, 0.672), "center", "bold"),
    ]
    for label, px, py, col, mk, xy_t, ha, wt in pts_b:
        sz = 220 if mk == "*" else 85
        ax.scatter(px, py, c=col, marker=mk, s=sz, zorder=4, edgecolors="white", linewidth=0.8)
        _annotate(ax, label, (px, py), xy_t, ha=ha, weight=wt)

    ax.axhline(0.5, color="#ef4444", linestyle="--", linewidth=1, alpha=0.6)
    ax.text(0.498, 0.504, "gene-shortcut chance floor (0.50)", fontsize=8, color="#dc2626")
    ax.set_xlabel("unseen-gene direction auroc (all genes)")
    ax.set_ylabel("within-gene bidirectional auroc (96 dual-mechanism genes)")
    ax.set_title("b. escaping the gene-shortcut trap")
    ax.set_xlim(0.475, 0.80)
    ax.set_ylim(0.48, 0.70)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG / "fig1_pareto_and_gene_shortcut.png", bbox_inches="tight")
    plt.close()


def plot_fig2_ablations_and_bidir(final_data: dict) -> None:
    """fig 2: controlled component ablation ladder and bidirectional gene spotlight."""
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.8))

    # panel a: component ablations
    ax = axes[0]
    ab = final_data.get("ablation_table", [])
    hl = final_data.get("headline_gene_disjoint", {})
    labels = [r["ablation"] for r in ab]
    dir_vals = [r["dir_auroc_unseen_genes"] for r in ab]
    wg_vals = [r["within_gene_mean_auroc"] for r in ab]

    if "SignFold_WithinGene_Spec" in hl:
        labels.append("7. + 3D Graph + Pairwise Rank (WG Spec)")
        dir_vals.append(hl["SignFold_WithinGene_Spec"]["dir_auroc"])
        wg_vals.append(hl["SignFold_WithinGene_Spec"]["wg_mean_auroc"])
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
    ax.set_yticklabels(labels, fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlim(0.50, 0.84)
    ax.set_xlabel("auroc (5-fold gene-disjoint cv)")
    ax.set_title("a. biophysical component ablation ladder", pad=32)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=2, frameon=False, fontsize=8.3)
    ax.grid(axis="x", alpha=0.25)

    # panel b: spotlight on clinical bidirectional genes (>=5 gof & >=5 lof)
    ax = axes[1]
    spot = final_data.get("bidir_spotlight_ge5", [])[:16]
    if spot:
        gnames = [f"{r['gene']} ({r['n_gof']}G/{r['n_lof']}L)" for r in spot]
        sf_v = [r["signfold_wg_auroc"] for r in spot]
        zs_v = [r["struct_3d_zs_auroc"] for r in spot]
        jen_v = [r["jennie_repro_auroc"] for r in spot]

        yp = np.arange(len(gnames))
        ax.barh(yp, sf_v, height=0.52, color="#7c3aed", alpha=0.88, label="SignFold Within-Gene (OOF)")
        ax.scatter(zs_v, yp, color="#f59e0b", marker="D", s=38, zorder=5, edgecolors="white", linewidth=0.5, label="3D-Struct Index (0-shot)")
        ax.scatter(jen_v, yp, color="#ef4444", marker="x", s=46, zorder=5, label="JENNIE repro (0.500)")
        ax.axvline(0.5, color="#94a3b8", linestyle="--", linewidth=1)
        ax.set_yticks(yp)
        ax.set_yticklabels(gnames, fontsize=8.3)
        ax.invert_yaxis()
        ax.set_xlim(0.30, 1.03)
        ax.set_xlabel("within-gene direction auroc")
        ax.set_title("b. unseen-gene bidirectional clinical spotlight (>=5 GOF & LOF)", pad=32)
        ax.legend(loc="upper center", bbox_to_anchor=(0.48, 1.07), ncol=3, frameon=False, fontsize=8)
        ax.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG / "fig2_ablations_and_bidirectional_spotlight.png", bbox_inches="tight")
    plt.close()


def plot_fig3_conformal_and_dms(final_data: dict) -> None:
    """fig 3: mondrian conformal safety coverage and wet-lab experimental dms validation."""
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.2))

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
    ax.set_xlim(0.79, 0.96)
    ax.set_ylim(0.70, 0.99)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.95)
    ax.grid(alpha=0.25)

    # panel b: experimental wet-lab proteingym dms validation
    ax = axes[1]
    dms = final_data.get("experimental_dms", {})
    if dms:
        names = [f"{v['gene']}\n({k.split('_')[2]})\n(nG={v['n_gof']}, nL={v['n_lof']})" for k, v in dms.items()]
        sf_a = [v["auroc_signfold_wg"] for v in dms.values()]
        zs_a = [v["auroc_3d_struct_zs"] for v in dms.values()]
        dd_a = [v["auroc_thermompnn_neg_ddg"] for v in dms.values()]
        es_a = [v["auroc_esm2_llr"] for v in dms.values()]

        x = np.arange(len(names))
        w = 0.20
        ax.bar(x - 1.5 * w, sf_a, width=w, color="#7c3aed", label="SignFold Within-Gene (unseen)")
        ax.bar(x - 0.5 * w, zs_a, width=w, color="#f59e0b", label="3D-Struct Index (0-shot)")
        ax.bar(x + 0.5 * w, dd_a, width=w, color="#0ea5e9", label="ThermoMPNN -ddG (0-shot)")
        ax.bar(x + 1.5 * w, es_a, width=w, color="#94a3b8", label="ESM-2 LLR (0-shot)")
        ax.axhline(0.5, color="#cbd5e1", linestyle="--", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=8.2)
        ax.set_ylim(0.35, 1.00)
        ax.set_ylabel("auroc (wet-lab hyperactive gof vs dead lof)")
        ax.set_title("b. zero-clinician-bias wet-lab dms validation", pad=38)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.10), ncol=2, frameon=False, fontsize=8)
        ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG / "fig3_conformal_and_wetlab_dms.png", bbox_inches="tight")
    plt.close()


def plot_fig4_generalization_and_physics(final_data: dict, oof_df: pd.DataFrame | None) -> None:
    """fig 4: paralog family-disjoint and external hgmd generalization plus 3d biophysical phase space."""
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0))

    # panel a: strict stress tests (paralog family-disjoint + external hgmd unseen-152 & within-gene-76)
    ax = axes[0]
    hl = final_data.get("headline_gene_disjoint", {})
    fam = final_data.get("family_disjoint", {})

    metrics = [
        "Family-Disjoint\nDirection\n(GLOF)",
        "Family-Disjoint\nPathogenicity\n(GLOF)",
        "External HGMD\nUnseen 152 Genes",
        "External HGMD\nWithin-Gene\n(76 bidir genes)",
    ]
    jen_vals = [
        fam.get("jennie_repro_family_dir", 0.5),
        fam.get("jennie_repro_family_path", 0.5),
        hl.get("JENNIE_repro_WT_mean", {}).get("gera_unseen152_auroc", 0.5),
        hl.get("JENNIE_repro_WT_mean", {}).get("gera_wg_mean_auroc", 0.5),
    ]
    zs_vals = [
        hl.get("ZeroShot_3DStruct_Index", {}).get("dir_auroc", 0.5),
        hl.get("ZeroShot_3DStruct_Index", {}).get("path_auroc", 0.5),
        hl.get("ZeroShot_3DStruct_Index", {}).get("gera_unseen152_auroc", 0.5),
        hl.get("ZeroShot_3DStruct_Index", {}).get("gera_wg_mean_auroc", 0.5),
    ]
    sf_vals = [
        fam.get("full_dir_auroc", 0.5),
        fam.get("path_auroc", 0.5),
        hl.get("SignFold_Hybrid_FullBayes", {}).get("gera_unseen152_auroc", 0.5),
        hl.get("SignFold_Hybrid_FullBayes", {}).get("gera_wg_mean_auroc", 0.5),
    ]

    x = np.arange(len(metrics))
    w = 0.25
    b1 = ax.bar(x - w, jen_vals, width=w, color="#ef4444", label="JENNIE repro (WT-mean)")
    b2 = ax.bar(x, zs_vals, width=w, color="#f59e0b", label="3D-Struct Index (0-shot)")
    b3 = ax.bar(x + w, sf_vals, width=w, color="#0ea5e9", label="SignFold v2.1")
    for bars in (b1, b2, b3):
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv + 0.008, f"{hv:.3f}", ha="center", va="bottom", fontsize=7.8)
    ax.axhline(0.5, color="#cbd5e1", linestyle="--", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=8.3)
    ax.set_ylim(0.45, 1.03)
    ax.set_ylabel("auroc")
    ax.set_title("a. paralog-disjoint and external clinical generalization")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # panel b: empirical biophysical separation across 81,377 glof variants
    ax = axes[1]
    if oof_df is not None:
        features = [
            ("ThermoMPNN ddG", "ddg_pred"),
            ("ProteinMPNN ctx LLR", "mpnn_ctx_llr"),
            ("AlphaFold2 pLDDT", "plddt"),
            ("Surface RSA", "rsa"),
            ("3D-Struct GOF Index", "biophys_struct_gof_index_zs"),
        ]
        d_gof_lof, d_path_neu, names_f = [], [], []
        sub_lof = oof_df[oof_df["y"] == 1]
        sub_gof = oof_df[oof_df["y"] == 2]
        sub_neu = oof_df[oof_df["y"] == 0]
        sub_pat = oof_df[oof_df["y"] != 0]
        for label, col in features:
            names_f.append(label)
            v_l = sub_lof[col].to_numpy(dtype=np.float64)
            v_g = sub_gof[col].to_numpy(dtype=np.float64)
            v_n = sub_neu[col].to_numpy(dtype=np.float64)
            v_p = sub_pat[col].to_numpy(dtype=np.float64)
            sd_gl = np.sqrt(0.5 * (np.nanvar(v_l) + np.nanvar(v_g))) + 1e-8
            sd_pn = np.sqrt(0.5 * (np.nanvar(v_n) + np.nanvar(v_p))) + 1e-8
            d_gof_lof.append(float((np.nanmean(v_g) - np.nanmean(v_l)) / sd_gl))
            d_path_neu.append(float((np.nanmean(v_p) - np.nanmean(v_n)) / sd_pn))

        yp = np.arange(len(names_f))
        h = 0.35
        ax.barh(yp - h / 2, d_gof_lof, height=h, color="#d946ef", label="GOF vs LOF effect size (Cohen's d)")
        ax.barh(yp + h / 2, d_path_neu, height=h, color="#38bdf8", label="Pathogenic vs Neutral (Cohen's d)")
        ax.axvline(0.0, color="#475569", linewidth=1)
        for i, (dg, dp) in enumerate(zip(d_gof_lof, d_path_neu)):
            ax.text(dg + (0.04 if dg >= 0 else -0.04), i - h / 2, f"{dg:+.2f}", va="center", ha="left" if dg >= 0 else "right", fontsize=8.2)
            ax.text(dp + (0.04 if dp >= 0 else -0.04), i + h / 2, f"{dp:+.2f}", va="center", ha="left" if dp >= 0 else "right", fontsize=8.2)
        ax.set_yticks(yp)
        ax.set_yticklabels(names_f, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlim(-1.45, 1.45)
        ax.set_xlabel("standardized effect size (Cohen's d across 81,377 variants)")
        ax.set_title("b. opposite biophysical signatures of fold destruction vs gof")
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG / "fig4_generalization_and_biophysics.png", bbox_inches="tight")
    plt.close()


def main() -> None:
    zs_path = RES / "05_gbdt_and_zeroshot_results.json"
    fn_path = RES / "07_signfold_v2_final_report.json"
    oof_path = RES / "signfold_v2_oof_glof.parquet"
    if not zs_path.exists() or not fn_path.exists():
        raise FileNotFoundError("expected result json files under results/ before plotting")
    zs_data = json.loads(zs_path.read_text())
    fn_data = json.loads(fn_path.read_text())
    oof_df = pd.read_parquet(oof_path) if oof_path.exists() else None

    plot_fig1_pareto_and_shortcut(zs_data, fn_data)
    plot_fig2_ablations_and_bidir(fn_data)
    plot_fig3_conformal_and_dms(fn_data)
    plot_fig4_generalization_and_physics(fn_data, oof_df)
    print(f"generated 4 figures in {FIG}")


if __name__ == "__main__":
    main()
