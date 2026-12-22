"""standalone interactive 3d biophysical html report generator for signfold predictions.

produces a single self-contained html file showing the variant's pathogenicity,
gene-invariant site mechanism score, full bayes direction score, mondrian
conformal clinical call, biophysical fold-vs-function explanation, and an
interactive 3dmol.js 3d protein structure viewer highlighting the mutation site
and its 8-angstrom structural microenvironment.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict, List


def build_biophysical_rationale(feat: Dict[str, float], ref_aa: str, alt_aa: str, pos: int) -> List[str]:
    """generate concrete, physically grounded rationale statements for a variant."""
    reasons: List[str] = []

    ddg = float(feat.get("ddg_pred", 0.0))
    esm_llr = float(feat.get("esm2_wt_llr", 0.0))
    saprot_llr = float(feat.get("saprot_llr", esm_llr))
    rsa = float(feat.get("rsa", 0.0))
    plddt = float(feat.get("plddt", 0.0))
    cn8 = float(feat.get("cn8", 0.0))
    resid = float(feat.get("contrast_ev_minus_ddg_z", feat.get("resid_evol_minus_ddg_z", 0.0)))
    hinge_pct = float(feat.get("gnm_hinge_strain_pct", 0.5))
    prs_pct = float(feat.get("gnm_prs_eff_pct", 0.5))
    pocket_pct = float(feat.get("pocket_concavity_pct", 0.5))
    distal_kl = float(feat.get("allo_kl_distal", 0.0))
    pesto_prot = float(feat.get("pesto_prot", 0.0))
    pesto_lig = float(feat.get("pesto_lig", 0.0))
    pesto_ion = float(feat.get("pesto_ion", 0.0))
    pesto_dna = float(feat.get("pesto_dna", 0.0))
    pesto_lip = float(feat.get("pesto_lip", 0.0))
    d_func = float(feat.get("up_dist3d_any_func", 40.0))
    d_bind = float(feat.get("up_dist3d_bind", 40.0))
    is_tm = float(feat.get("up_is_tm", 0.0))

    # 1. thermodynamic fold stability vs evolutionary constraint (core physics axis)
    if ddg >= 1.5:
        reasons.append(
            f"strongly destabilizes the 3d protein fold (thermompnn ddg = {ddg:+.2f} kcal/mol), "
            f"characteristic of misfolding or degradation driven loss-of-function."
        )
    elif ddg <= 0.75 and (esm_llr <= -4.0 or saprot_llr <= -4.0):
        reasons.append(
            f"preserves thermodynamic fold stability (ddg = {ddg:+.2f} kcal/mol) despite strong "
            f"evolutionary constraint (esm-2 llr = {esm_llr:.2f}, saprot llr = {saprot_llr:.2f}, fold-vs-function residual = {resid:+.2f} sd), "
            f"a hallmark functional-switch or gain-of-function signature."
        )
    else:
        reasons.append(
            f"moderate stability impact (thermompnn ddg = {ddg:+.2f} kcal/mol) and evolutionary shift "
            f"(esm-2 llr = {esm_llr:.2f}, saprot llr = {saprot_llr:.2f}, fold-vs-function residual = {resid:+.2f} sd)."
        )

    # 2. 3d quaternary interfaceome (pesto 5-channel) & uniprot wild-type 3d functional-site proximity
    ifaces = []
    if pesto_prot >= 0.45:
        ifaces.append(f"protein-protein ({pesto_prot:.2f})")
    if pesto_lig >= 0.45:
        ifaces.append(f"small-molecule ligand ({pesto_lig:.2f})")
    if pesto_ion >= 0.45:
        ifaces.append(f"ion ({pesto_ion:.2f})")
    if pesto_dna >= 0.45:
        ifaces.append(f"dna/rna ({pesto_dna:.2f})")
    if pesto_lip >= 0.45:
        ifaces.append(f"lipid membrane ({pesto_lip:.2f})")
    if ifaces:
        reasons.append(
            f"sits directly on a predicted 3d quaternary binding interface in pesto: {', '.join(ifaces)}."
        )
    if d_func <= 8.0:
        detail = f"binding site {d_bind:.1f}a" if d_bind <= 8.0 else f"annotated wild-type functional site {d_func:.1f}a"
        reasons.append(f"lies within 8a in 3d space of an annotated uniprot functional switch ({detail}).")
    if is_tm > 0.5:
        reasons.append("positioned inside a transmembrane helix, a recurrent locus for channel gating and receptor activation switches.")

    # 2. 3d structural microenvironment & burial
    if rsa < 0.12 and cn8 >= 10:
        reasons.append(
            f"deeply buried inside the packed structural core (rsa = {rsa:.2f}, {int(round(cn8))} c-beta contacts within 8a, plddt = {plddt:.1f})."
        )
    elif rsa >= 0.25:
        reasons.append(
            f"solvent-exposed site (rsa = {rsa:.2f}, {int(round(cn8))} contacts within 8a, plddt = {plddt:.1f}), "
            f"compatible with regulatory interface, ligand gating, or autoinhibitory disruption."
        )
    else:
        reasons.append(
            f"partially buried boundary position (rsa = {rsa:.2f}, {int(round(cn8))} contacts within 8a, plddt = {plddt:.1f})."
        )

    # 3. elastic-network allosteric dynamics & pocket geometry
    if hinge_pct >= 0.80 or prs_pct >= 0.80:
        reasons.append(
            f"sits on a high-leverage 3d elastic-network hinge or allosteric driver site "
            f"(gnm hinge strain top {(1.0 - hinge_pct)*100:.0f}%, prs effectiveness top {(1.0 - prs_pct)*100:.0f}%)."
        )
    if pocket_pct >= 0.80:
        reasons.append(
            f"located in a concave surface pocket or cleft (pocket concavity top {(1.0 - pocket_pct)*100:.0f}% of the protein)."
        )

    # 4. special chemistry switches
    if feat.get("inter_pro_in_helix", 0.0) > 0.5:
        reasons.append("introduces a proline inside an alpha-helix, a classic secondary-structure breaking lof event.")
    if feat.get("inter_surf_cys_change", 0.0) > 0.5:
        reasons.append(
            f"alters a surface-accessible cysteine ({ref_aa}{pos}{alt_aa}), which can create unpaired thiols "
            f"and aberrant covalent receptor dimerization (a known constitutive gof mechanism)."
        )
    if feat.get("aa_charge_reversal", 0.0) > 0.5:
        reasons.append(
            f"reverses formal side-chain charge ({ref_aa} -> {alt_aa}), strongly perturbing local electrostatic gating or salt bridges."
        )
    if distal_kl > 0.02:
        reasons.append(
            f"triggers elevated distal epistatic kl-divergence shift ({distal_kl:.4f}) across residues >=16a away in esm-2."
        )

    return reasons


def render_variant_html_report(
    result: Dict[str, Any],
    pdb_text: str,
    out_path: str | Path,
) -> Path:
    """write an interactive standalone html report with embedded 3d structure viewer."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    gene = html.escape(str(result.get("gene", "unknown")))
    uniprot = html.escape(str(result.get("uniprot_id", "")))
    variant = html.escape(str(result.get("variant", "")))
    pos = int(result.get("position", 1))
    call = str(result.get("conformal_call", "DEFER_AMBIGUOUS"))
    sel_dir_call = str(result.get("selective_direction_call", call))
    path_call = str(result.get("pathogenicity_call", "LIKELY_PATHOGENIC" if float(result.get("p_pathogenic", 0.0)) >= 0.5 else "UNCERTAIN"))
    dir_priority = str(result.get("direction_priority", "AMBIGUOUS"))
    m_set = result.get("mondrian_coverage_set", [])
    m_set_str = "{" + ", ".join(m_set) + "}" if m_set else "n/a"
    alpha = float(result.get("conformal_alpha", 0.10))

    p_path = float(result.get("p_pathogenic", 0.0))
    p_wg = float(result.get("p_gof_within_gene", result.get("p_gof_site", 0.5)))
    p_site = float(result.get("p_gof_site", 0.5))
    p_full = float(result.get("p_gof_full", 0.5))
    p_gene = float(result.get("p_gof_gene_prior", 0.5))
    p_neu = float(result.get("p_neutral", 1.0 - p_path))
    p_lof = float(result.get("p_lof", p_path * (1.0 - p_full)))
    p_gof = float(result.get("p_gof", p_path * p_full))
    lr_wg = result.get("lr_gof_within_gene")
    lr_full = result.get("lr_gof_full")
    base_rate = float(result.get("calibration_gof_base_rate", 0.1178))
    conflict_flag = bool(result.get("site_vs_prior_conflict", False))
    conflict_html = (
        '<div style="background:#451a03;border:1px solid #f59e0b;border-radius:10px;padding:12px 16px;margin-bottom:16px;font-size:13px;color:#fde68a;">'
        '<strong>site vs gene-prior conflict:</strong> pure 3d site biophysics favors gof above baseline '
        f'(lr = {lr_wg:.2f}x) while the clinical gene prior pulled p_gof_full below the confident-lof cutoff. '
        'defer this variant to functional testing instead of treating it as confident lof.'
        '</div>'
        if conflict_flag and lr_wg is not None else ""
    )
    lr_note = (
        f" &middot; bayes lr (site / full): {lr_wg:.2f}x / {lr_full:.2f}x (base rate {base_rate*100:.1f}%)"
        if lr_wg is not None and lr_full is not None else ""
    )

    call_color = {
        "CONFIDENT_GOF": "#d946ef",
        "CONFIDENT_LOF": "#2563eb",
        "NEUTRAL": "#16a34a",
        "DEFER_AMBIGUOUS": "#d97706",
    }.get(call, "#64748b")

    feat = result.get("biophysics", {})
    reasons = result.get("rationale", [])
    reasons_html = "\n".join(f"<li>{html.escape(r)}</li>" for r in reasons)

    metrics_rows = [
        ("thermompnn folding ddg", f"{feat.get('ddg_pred', 0.0):+.2f} kcal/mol", "positive = destabilizes fold (lof bias)"),
        ("proteinmpnn 3d inverse-folding llr", f"{feat.get('mpnn_ctx_llr', 0.0):+.2f}", "higher = 3d backbone tolerates mutant side chain (gof bias)"),
        ("saprot 650m structure-aware llr", f"{feat.get('saprot_llr', feat.get('esm2_wt_llr', 0.0)):.2f}", "3di+aa joint structural-evolutionary log-likelihood"),
        ("esm-2 evolutionary llr", f"{feat.get('esm2_wt_llr', 0.0):.2f}", "more negative = stronger evolutionary constraint"),
        ("pesto 3d interface max (prot/lig/ion/dna)", f"{feat.get('pesto_any_max', 0.0):.2f} ({feat.get('pesto_prot', 0.0):.2f}/{feat.get('pesto_lig', 0.0):.2f}/{feat.get('pesto_ion', 0.0):.2f}/{feat.get('pesto_dna', 0.0):.2f})", "predicted 3d quaternary binding probability"),
        ("uniprot 3d distance to functional site", f"{feat.get('up_dist3d_any_func', 40.0):.1f} a", "euclidean distance to nearest wild-type active/binding/ptm/disulfide site"),
        ("relative solvent accessibility", f"{feat.get('rsa', 0.0):.2f}", "0 = buried core, >0.25 = exposed surface"),
        ("alphafold2 plddt", f"{feat.get('plddt', 0.0):.1f}", "local structural order confidence (0-100)"),
        ("8a c-beta contact density", f"{feat.get('cn8', 0.0):.0f}", "local 3d packing coordination number"),
        ("gnm hinge strain percentile", f"{feat.get('gnm_hinge_strain_pct', 0.5)*100:.0f}%", "mechanical hinge shear across slow modes"),
        ("gnm prs allosteric effectiveness", f"{feat.get('gnm_prs_eff_pct', 0.5)*100:.0f}%", "global conformational response broadcast"),
        ("pocket concavity percentile", f"{feat.get('pocket_concavity_pct', 0.5)*100:.0f}%", "exposed concave cleft geometry"),
    ]
    rows_html = "\n".join(
        f"<tr><td>{html.escape(k)}</td><td><code>{html.escape(v)}</code></td><td class='muted'>{html.escape(d)}</td></tr>"
        for k, v, d in metrics_rows
    )

    pdb_json = json.dumps(pdb_text)

    doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>signfold report: {gene} {variant}</title>
  <script src="https://3Dmol.org/build/3Dmol-min.js"></script>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }}
    .wrap {{ max-width: 1180px; margin: 0 auto; }}
    .header {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 16px; border-bottom: 1px solid #1e293b; padding-bottom: 16px; margin-bottom: 24px; }}
    .badge {{ padding: 8px 14px; border-radius: 999px; font-weight: 700; font-size: 14px; background: {call_color}; color: #fff; letter-spacing: 0.04em; }}
    .grid {{ display: grid; grid-template-columns: 1.05fr 1fr; gap: 20px; }}
    @media (max-width: 900px) {{ .grid {{ grid-template-columns: 1fr; }} }}
    .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 18px; }}
    h1 {{ margin: 0; font-size: 24px; font-weight: 700; }}
    h2 {{ margin: 0 0 12px 0; font-size: 15px; text-transform: lowercase; color: #94a3b8; letter-spacing: 0.03em; }}
    .muted {{ color: #94a3b8; font-size: 13px; }}
    .scores {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 18px; }}
    .metric {{ background: #0f172a; border-radius: 8px; padding: 12px; border: 1px solid #334155; }}
    .metric .val {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
    .bar-bg {{ height: 8px; background: #334155; border-radius: 4px; overflow: hidden; margin-top: 6px; }}
    .bar-fill {{ height: 100%; border-radius: 4px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ text-align: left; padding: 7px 6px; border-bottom: 1px solid #334155; }}
    ul {{ margin: 0; padding-left: 18px; line-height: 1.55; font-size: 14px; }}
    li {{ margin-bottom: 8px; }}
    #viewer {{ width: 100%; height: 470px; position: relative; border-radius: 8px; overflow: hidden; background: #020617; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="header">
      <div>
        <h1>signfold: {gene} {variant} <span class="muted">({uniprot})</span></h1>
        <div class="muted">precision-controlled selective calling (target precision &ge; {(1.0 - alpha)*100:.0f}%) &middot; path: {html.escape(path_call)} &middot; direction: {html.escape(sel_dir_call)} ({html.escape(dir_priority)}) &middot; mondrian coverage set: {html.escape(m_set_str)}{lr_note}</div>
      </div>
      <div class="badge">{html.escape(call)}</div>
    </div>
    {conflict_html}

    <div class="scores">
      <div class="metric">
        <div class="muted">pathogenicity</div>
        <div class="val">{p_path:.3f}</div>
        <div class="bar-bg"><div class="bar-fill" style="width:{p_path*100:.1f}%;background:#38bdf8;"></div></div>
      </div>
      <div class="metric">
        <div class="muted">within-gene site gof</div>
        <div class="val">{p_wg:.3f}</div>
        <div class="bar-bg"><div class="bar-fill" style="width:{p_wg*100:.1f}%;background:#c084fc;"></div></div>
        <div class="muted" style="margin-top:4px;">site hybrid: {p_site:.3f}</div>
      </div>
      <div class="metric">
        <div class="muted">full bayes gof | path</div>
        <div class="val">{p_full:.3f}</div>
        <div class="bar-bg"><div class="bar-fill" style="width:{p_full*100:.1f}%;background:#e879f9;"></div></div>
      </div>
      <div class="metric">
        <div class="muted">3-class (neu / lof / gof)</div>
        <div class="val" style="font-size:16px;margin-top:8px;">{p_neu:.2f} / {p_lof:.2f} / {p_gof:.2f}</div>
        <div class="muted" style="margin-top:4px;">gene prior: {p_gene:.2f}</div>
      </div>
    </div>

    <div class="grid">
      <div class="card">
        <h2>interactive 3d alphafold2 microenvironment (site {pos} in magenta, 8a shell in amber)</h2>
        <div id="viewer"></div>
        <p class="muted" style="margin-top:10px;">drag to rotate, scroll to zoom. backbone colored by plddt spectrum.</p>
      </div>
      <div style="display:flex;flex-direction:column;gap:20px;">
        <div class="card">
          <h2>biophysical rationale</h2>
          <ul>{reasons_html}</ul>
        </div>
        <div class="card">
          <h2>3d structural, stability &amp; allosteric diagnostics</h2>
          <table>
            <thead><tr><th>feature</th><th>value</th><th>interpretation</th></tr></thead>
            <tbody>{rows_html}</tbody>
          </table>
        </div>
      </div>
    </div>
  </div>
  <script>
    (function() {{
      const pdb = {pdb_json};
      const viewer = $3Dmol.createViewer("viewer", {{ backgroundColor: "#020617" }});
      viewer.addModel(pdb, "pdb");
      viewer.setStyle({{}}, {{ cartoon: {{ colorfunc: function(atom) {{
        const b = atom.b || 0;
        if (b >= 90) return "#1d4ed8";
        if (b >= 70) return "#38bdf8";
        if (b >= 50) return "#facc15";
        return "#f97316";
      }}, opacity: 0.78 }} }});
      // highlight 8a structural neighborhood
      viewer.addStyle({{ within: {{ distance: 8.0, sel: {{ resi: {pos} }} }} }}, {{ stick: {{ radius: 0.16, color: "#f59e0b", opacity: 0.85 }} }});
      // highlight mutated residue prominently
      viewer.setStyle({{ resi: {pos} }}, {{ stick: {{ radius: 0.34, color: "#ec4899" }}, sphere: {{ radius: 0.7, color: "#ec4899" }} }});
      viewer.addLabel("{gene} {variant}", {{ position: {{ resi: {pos} }}, backgroundColor: "#ec4899", fontColor: "#ffffff", fontSize: 13 }});
      viewer.zoomTo({{ resi: {pos} }});
      viewer.zoom(0.55);
      viewer.render();
    }})();
  </script>
</body>
</html>
"""
    out_path.write_text(doc)
    return out_path
