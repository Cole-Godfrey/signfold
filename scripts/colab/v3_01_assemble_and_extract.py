"""signfold v3.0 step 1: assemble glof (all 2,809 genes) plus strictly untouched
external validation suites (gerasimavicius hgmd, premode ckb/cancer/heyne with
published logofunc scores, and 8 proteingym human dms assays), fetch uniprot
wild-type physical features (zero disease labels), gnomad v4.1 unsupervised
population constraint, and alphafold2 v6 3d structures.
"""

from __future__ import annotations

import gzip
import io
import json
import os
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

WORK = Path("/content/work_v3")
DATA = WORK / "data"
RAW = DATA / "raw"
PDB_DIR = DATA / "af2_pdb"
DMS_DIR = DATA / "dms"
for d in [WORK, DATA, RAW, PDB_DIR, DMS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

AA20 = set("ACDEFGHIKLMNPQRSTVWY")


def download_file(url: str, dest: Path, timeout: int = 240) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    for attempt in range(4):
        try:
            with requests.get(url, stream=True, timeout=timeout) as r:
                if r.status_code == 404:
                    return False
                r.raise_for_status()
                tmp = dest.with_suffix(dest.suffix + ".tmp")
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 18):
                        if chunk:
                            f.write(chunk)
                tmp.replace(dest)
                return True
        except Exception as exc:
            if attempt == 3:
                print(f"  warn download failed {url}: {exc}", flush=True)
            time.sleep(2 ** attempt)
    return False


def query_uniprot_json_batch(terms: List[str], field: str, chunk_size: int = 40) -> List[dict]:
    """fetch canonical human uniprot sequences and strictly wild-type physical annotations.

    strictly excludes variant, mutagenesis, disease, and phenotype fields (zero label leakage).
    """
    fields = (
        "accession,gene_names,gene_primary,xref_ensembl,protein_families,length,sequence,"
        "ft_act_site,ft_binding,ft_disulfid,ft_transmem,ft_intramem,ft_topo_dom,"
        "ft_mod_res,ft_domain,ft_region,ft_coiled,ft_dna_bind,ft_zn_fing,"
        "ft_signal,ft_propep,ft_lipid,ft_carbohyd,ft_motif"
    )
    records: List[dict] = []
    uniq = sorted({str(t).strip() for t in terms if t and str(t).strip().upper() != "NAN"})
    for i in tqdm(range(0, len(uniq), chunk_size), desc=f"uniprot-json {field}"):
        block = uniq[i:i + chunk_size]
        if field == "gene":
            q = "(" + " OR ".join(f"gene_exact:{s}" for s in block) + ") AND organism_id:9606 AND reviewed:true"
        elif field == "ensg":
            q = "(" + " OR ".join(f"xref:ensembl-{s}" for s in block) + ") AND organism_id:9606 AND reviewed:true"
        elif field == "accession":
            q = "(" + " OR ".join(f"accession:{s}" for s in block) + ")"
        else:
            raise ValueError(field)

        for attempt in range(5):
            try:
                r = requests.get(
                    "https://rest.uniprot.org/uniprotkb/search",
                    params={"query": q, "format": "json", "fields": fields, "size": 500},
                    timeout=120,
                )
                if r.status_code == 200:
                    for entry in r.json().get("results", []):
                        acc = entry.get("primaryAccession", "")
                        seq = entry.get("sequence", {}).get("value", "")
                        if not acc or not seq:
                            continue
                        gnames = []
                        gprim = ""
                        for gobj in entry.get("genes", []):
                            gn = gobj.get("geneName", {}).get("value", "")
                            if gn:
                                if not gprim:
                                    gprim = gn
                                gnames.append(gn)
                            for syn in gobj.get("synonyms", []):
                                sv = syn.get("value", "")
                                if sv:
                                    gnames.append(sv)
                        ensgs = []
                        for xr in entry.get("uniProtKBCrossReferences", []):
                            if xr.get("database") == "Ensembl":
                                for prop in xr.get("properties", []):
                                    if prop.get("key") == "GeneId":
                                        ensgs.append(prop.get("value", "").split(".")[0])
                        fams = []
                        for cm in entry.get("comments", []):
                            if cm.get("commentType") == "SIMILARITY":
                                for tx in cm.get("texts", []):
                                    fams.append(tx.get("value", ""))
                        # extract purely physical residue ranges per annotation type
                        phys_feats: Dict[str, List[List[int]]] = {}
                        topo_extracell: List[List[int]] = []
                        topo_cytoplasm: List[List[int]] = []
                        for ft in entry.get("features", []):
                            ftype = ft.get("type", "")
                            loc = ft.get("location", {})
                            s_val = loc.get("start", {}).get("value")
                            e_val = loc.get("end", {}).get("value")
                            if s_val is None or e_val is None:
                                continue
                            s_i, e_i = int(s_val), int(e_val)
                            if ftype == "Topological domain":
                                desc = str(ft.get("description", "")).lower()
                                if "extracellular" in desc or "lumenal" in desc:
                                    topo_extracell.append([s_i, e_i])
                                elif "cytoplasmic" in desc:
                                    topo_cytoplasm.append([s_i, e_i])
                            else:
                                phys_feats.setdefault(ftype, []).append([s_i, e_i])
                        if topo_extracell:
                            phys_feats["Topo_Extracellular"] = topo_extracell
                        if topo_cytoplasm:
                            phys_feats["Topo_Cytoplasmic"] = topo_cytoplasm
                        records.append({
                            "uniprot_id": acc,
                            "gene_primary": gprim,
                            "gene_names": " ".join(sorted(set(gnames))),
                            "xref_ensembl": " ".join(sorted(set(ensgs))),
                            "protein_families": "; ".join(fams),
                            "length": len(seq),
                            "sequence": seq,
                            "phys_features_json": json.dumps(phys_feats),
                        })
                    break
                time.sleep(min(20.0, 2 ** attempt))
            except Exception as exc:
                if attempt == 4:
                    print(f"  uniprot warn ({field}, {i}): {exc}", flush=True)
                time.sleep(min(20.0, 2 ** attempt))
    return records


def load_gnomad_v4_constraint() -> pd.DataFrame:
    """download and index gnomad v4.1 unsupervised human population constraint metrics."""
    tsv_p = RAW / "gnomad.v4.1.constraint_metrics.tsv"
    download_file(
        "https://storage.googleapis.com/gcp-public-data--gnomad/release/4.1/constraint/gnomad.v4.1.constraint_metrics.tsv",
        tsv_p,
        timeout=300,
    )
    use_cols = [
        "gene", "canonical", "mane_select",
        "lof.oe", "lof.oe_ci.upper", "lof.pLI", "lof.pNull", "lof.pRec", "lof.z_score",
        "mis.oe", "mis.oe_ci.upper", "mis.z_score", "syn.z_score",
    ]
    df = pd.read_csv(tsv_p, sep="\t", usecols=use_cols, low_memory=False)
    # prioritize MANE select, then canonical transcript per gene symbol
    df["prio"] = df["mane_select"].fillna(False).astype(int) * 2 + df["canonical"].fillna(False).astype(int)
    df = df.sort_values(["gene", "prio"], ascending=[True, False]).drop_duplicates("gene", keep="first")
    df = df.drop(columns=["canonical", "mane_select", "prio"]).reset_index(drop=True)
    # rename cleanly with gnomad_ prefix
    ren = {c: "gnomad_" + c.replace(".", "_") for c in df.columns if c != "gene"}
    df = df.rename(columns=ren)
    # key unsupervised population-genetics contrast: missense intolerance vs lof tolerance
    df["gnomad_mis_minus_lof_z"] = df["gnomad_mis_z_score"] - df["gnomad_lof_z_score"]
    df["gnomad_log_oe_lof_over_mis"] = np.log((df["gnomad_lof_oe"].clip(lower=0.0) + 0.05) / (df["gnomad_mis_oe"].clip(lower=0.0) + 0.05))
    df["gnomad_lof_tolerant_mis_constrained"] = (1.0 - df["gnomad_lof_pLI"].fillna(0.5)) * df["gnomad_mis_z_score"].fillna(0.0)
    print(f"  loaded gnomAD v4.1 constraint for {len(df):,} human genes", flush=True)
    return df


def fetch_af2_pdbs(prots: pd.DataFrame) -> pd.DataFrame:
    """fetch alphafold2 v6 (or v4 fallback) pdbs for all proteins with polite pooling and backoff."""
    import threading
    tls = threading.local()

    def get_sess():
        if not hasattr(tls, "s"):
            s = requests.Session()
            s.headers.update({"User-Agent": "SignFoldV3/0.3 (academic-research)"})
            tls.s = s
        return tls.s

    def fetch_one(uid: str) -> Tuple[str, str]:
        for ver in ("v6", "v4"):
            fn = f"AF-{uid}-F1-model_{ver}.pdb"
            p = PDB_DIR / fn
            if p.exists() and p.stat().st_size > 500:
                return uid, fn
        sess = get_sess()
        for ver in ("v6", "v4"):
            fn = f"AF-{uid}-F1-model_{ver}.pdb"
            url = f"https://alphafold.ebi.ac.uk/files/{fn}"
            for attempt in range(6):
                try:
                    r = sess.get(url, timeout=45)
                    if r.status_code == 200 and len(r.text) > 500 and "\nATOM " in r.text:
                        (PDB_DIR / fn).write_text(r.text)
                        return uid, fn
                    if r.status_code == 404:
                        break
                    if r.status_code == 429 or r.status_code >= 500:
                        time.sleep(min(25.0, 1.5 * (2 ** attempt)))
                        continue
                    break
                except Exception:
                    time.sleep(min(15.0, 1.5 * (attempt + 1)))
        return uid, ""

    uids = prots["uniprot_id"].tolist()
    print(f"[3/4] fetching AlphaFold2 v6 PDBs for {len(uids):,} unique proteins...", flush=True)
    pdb_map: Dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(fetch_one, u): u for u in uids}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="AF2 PDB"):
            u, fn = fut.result()
            pdb_map[u] = fn
    prots["pdb_file"] = prots["uniprot_id"].map(pdb_map).fillna("")
    prots["has_pdb"] = prots["pdb_file"] != ""
    print(f"  PDB coverage: {int(prots['has_pdb'].sum()):,} / {len(prots):,} ({prots['has_pdb'].mean()*100:.1f}%)", flush=True)
    return prots


def main() -> None:
    print("[1/4] downloading raw benchmarks (GLOF, HGMD, PreMode ALL, ProteinGym, gnomAD v4.1)...", flush=True)
    download_file("https://huggingface.co/datasets/victormaricato/glof/resolve/main/glof_dataset.parquet", RAW / "glof_dataset.parquet")
    jbase = "https://raw.githubusercontent.com/victormaricato/jennie-paper/main/results"
    download_file(f"{jbase}/01_alphamissense_Gerasimavicius_HGMD_variant_level.parquet", RAW / "hgmd_vl.parquet")
    download_file(f"{jbase}/01_alphamissense_Gerasimavicius_HGMD_four_class.parquet", RAW / "hgmd_fc.parquet")
    download_file(f"{jbase}/01_alphamissense_GLOF.parquet", RAW / "am_glof.parquet")
    download_file("https://huggingface.co/gzhong/PreMode/resolve/main/ALL.csv.gz", RAW / "premode_ALL.csv.gz")

    dms_specs = {
        "SCN5A_HUMAN_Glazer_2019.csv": ("SCN5A", "Q14524"),
        "CP2C9_HUMAN_Amorosi_2021_activity.csv": ("CYP2C9", "P11712"),
        "VKOR1_HUMAN_Chiasson_2020_activity.csv": ("VKORC1", "Q9BQB6"),
        "HXK4_HUMAN_Gersing_2022_activity.csv": ("GCK", "P35557"),
        "PTEN_HUMAN_Mighell_2018.csv": ("PTEN", "P60484"),
        "MK01_HUMAN_Brenan_2016.csv": ("MAPK1", "P28482"),
        "SRC_HUMAN_Ahler_2019.csv": ("SRC", "P12931"),
        "KCNE1_HUMAN_Muhammad_2023_function.csv": ("KCNE1", "P15382"),
    }
    if any(not (DMS_DIR / fn).exists() for fn in dms_specs):
        zip_p = RAW / "DMS_ProteinGym_substitutions.zip"
        download_file("https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_ProteinGym_substitutions.zip", zip_p, timeout=300)
        if zip_p.exists():
            with zipfile.ZipFile(zip_p, "r") as zf:
                for member in zf.namelist():
                    bn = os.path.basename(member)
                    if bn in dms_specs:
                        with zf.open(member) as src, open(DMS_DIR / bn, "wb") as dst:
                            dst.write(src.read())
            zip_p.unlink(missing_ok=True)

    gnomad = load_gnomad_v4_constraint()
    gnomad.to_parquet(DATA / "gnomad_v4_constraint.parquet", index=False)

    glof = pd.read_parquet(RAW / "glof_dataset.parquet")
    hgmd_vl = pd.read_parquet(RAW / "hgmd_vl.parquet")
    hgmd_fc = pd.read_parquet(RAW / "hgmd_fc.parquet")
    pm_raw = pd.read_csv(RAW / "premode_ALL.csv.gz", compression="gzip", encoding="latin1", low_memory=False)

    # parse PreMode ALL non-Itan cohorts (CKB, Cancer, Heyne, FLanagan, STAT1) cleanly
    pm_gene = pm_raw["HGNC"].fillna(pm_raw["GENE"]).fillna(pm_raw["GeneSymbol"]).fillna(pm_raw["Symbol"]).astype(str)
    pm = pd.DataFrame({
        "data_source": pm_raw["data_source"].astype(str),
        "gene": pm_gene,
        "uniprot_id": pm_raw["uniprotID"].astype(str).str.split("-").str[0],
        "ref_aa": pm_raw["ref"].astype(str),
        "pos": pd.to_numeric(pm_raw["pos"], errors="coerce").fillna(-1).astype(np.int32),
        "alt_aa": pm_raw["alt"].astype(str),
        "LABEL": pm_raw["LABEL"].astype(str),
        "logofunc_gof": pd.to_numeric(pm_raw["itan.gof"], errors="coerce"),
        "logofunc_lof": pd.to_numeric(pm_raw["itan.lof"], errors="coerce"),
        "logofunc_neu": pd.to_numeric(pm_raw["itan.beni"], errors="coerce"),
        "am_score": pd.to_numeric(pm_raw["AlphaMissense"], errors="coerce"),
        "foldx_ddg": pd.to_numeric(pm_raw["FoldXddG"], errors="coerce"),
        "esm1b_llr": pd.to_numeric(pm_raw["ESM1b.LLR"], errors="coerce"),
    })
    pm = pm[
        pm["LABEL"].isin(["GOF", "LOF"])
        & pm["ref_aa"].isin(AA20)
        & pm["alt_aa"].isin(AA20)
        & (pm["ref_aa"] != pm["alt_aa"])
        & (pm["pos"] > 0)
    ].reset_index(drop=True)
    pm["y_dir"] = (pm["LABEL"] == "GOF").astype(np.int32)
    # compute logofunc conditional gof probability p_gof / (p_gof + p_lof)
    lf_sum = pm["logofunc_gof"] + pm["logofunc_lof"]
    pm["logofunc_dir"] = np.where(lf_sum > 0, pm["logofunc_gof"] / np.maximum(lf_sum, 1e-12), np.nan)

    # collect all needed uniprot entries with physical structural annotations
    print("[2/4] fetching UniProt sequences + physical 3D site annotations (zero disease fields)...", flush=True)
    up_cache = DATA / "uniprot_phys_records.parquet"
    if up_cache.exists():
        up_df = pd.read_parquet(up_cache)
    else:
        r_gene = query_uniprot_json_batch(glof["GENE_SYMBOL"].dropna().unique().tolist(), "gene")
        r_ensg = query_uniprot_json_batch(glof["ENSG"].dropna().unique().tolist(), "ensg")
        need_acc = list(
            set(hgmd_vl["Uniprot_id"].dropna().astype(str))
            | set(hgmd_fc["Uniprot_id"].dropna().astype(str))
            | set(pm["uniprot_id"].dropna().astype(str))
            | {u for _, u in dms_specs.values()}
        )
        r_acc = query_uniprot_json_batch(need_acc, "accession")
        up_df = pd.DataFrame(r_gene + r_ensg + r_acc).drop_duplicates("uniprot_id").reset_index(drop=True)
        up_df.to_parquet(up_cache, index=False)
    print(f"  fetched {len(up_df):,} unique UniProt entries with physical annotations", flush=True)

    by_acc = {r["uniprot_id"]: r for r in up_df.to_dict("records")}
    by_gene: Dict[str, List[dict]] = {}
    by_ensg: Dict[str, List[dict]] = {}
    for rec in up_df.to_dict("records"):
        for g in rec["gene_names"].split():
            by_gene.setdefault(g, []).append(rec)
        for e in rec["xref_ensembl"].split():
            by_ensg.setdefault(e, []).append(rec)

    # resolve best uniprot per GLOF gene
    gene_map: Dict[str, dict] = {}
    for (gene, ensg), grp in glof.groupby(["GENE_SYMBOL", "ENSG"], sort=False):
        cands, seen = [], set()
        for r in by_ensg.get(str(ensg), []) + by_gene.get(str(gene), []):
            if r["uniprot_id"] not in seen:
                seen.add(r["uniprot_id"])
                cands.append(r)
        if not cands:
            continue
        pa = grp["AA_POSITION"].to_numpy(dtype=np.int32)
        ra = grp["PROTEIN_REF"].to_numpy()
        best_r, best_h = None, -1
        for r in cands:
            seq = r["sequence"]
            L = len(seq)
            h = sum(1 for p, aa in zip(pa, ra) if 1 <= p <= L and seq[p - 1] == aa)
            if h > best_h:
                best_h, best_r = h, r
        if best_r is not None:
            gene_map[str(gene)] = best_r

    # attach uniprot_id + exact seq_match to glof
    glof["uniprot_id"] = glof["GENE_SYMBOL"].map(lambda g: gene_map.get(str(g), {}).get("uniprot_id", ""))
    glof["seq_len"] = glof["GENE_SYMBOL"].map(lambda g: len(gene_map.get(str(g), {}).get("sequence", "")))
    glof["seq_match"] = [
        (g in gene_map and 1 <= int(p) <= len(gene_map[g]["sequence"]) and gene_map[g]["sequence"][int(p) - 1] == r)
        for g, p, r in zip(glof["GENE_SYMBOL"], glof["AA_POSITION"], glof["PROTEIN_REF"])
    ]
    glof["y"] = glof["LABEL"].map({"NEUTRAL": 0, "LOF": 1, "GOF": 2}).astype(np.int32)

    # fill missing gene symbol in pm using UniProt primary gene
    pm["gene"] = [
        by_acc[u]["gene_primary"] if (g in ("nan", "", "None") and u in by_acc and by_acc[u]["gene_primary"]) else g
        for g, u in zip(pm["gene"], pm["uniprot_id"])
    ]
    pm["seq_match"] = [
        (u in by_acc and 1 <= int(p) <= len(by_acc[u]["sequence"]) and by_acc[u]["sequence"][int(p) - 1] == r)
        for u, p, r in zip(pm["uniprot_id"], pm["pos"], pm["ref_aa"])
    ]

    # strict overlap flags vs FULL 2,809-gene GLOF (both by gene symbol AND by uniprot_id!)
    glof_all_genes = set(glof["GENE_SYMBOL"].dropna().astype(str).unique())
    glof_all_uids = set(glof["uniprot_id"].dropna().astype(str).unique()) - {""}
    glof_all_vars_g = set(glof["GENE_SYMBOL"].astype(str) + ":" + glof["PROTEIN_REF"].astype(str) + glof["AA_POSITION"].astype(str) + glof["PROTEIN_ALT"].astype(str))
    glof_all_vars_u = set(glof["uniprot_id"].astype(str) + ":" + glof["PROTEIN_REF"].astype(str) + glof["AA_POSITION"].astype(str) + glof["PROTEIN_ALT"].astype(str))

    pm["in_glof_gene"] = pm["gene"].isin(glof_all_genes) | pm["uniprot_id"].isin(glof_all_uids)
    pm_vk_u = pm["uniprot_id"] + ":" + pm["ref_aa"] + pm["pos"].astype(str) + pm["alt_aa"]
    pm_vk_g = pm["gene"] + ":" + pm["ref_aa"] + pm["pos"].astype(str) + pm["alt_aa"]
    pm["in_glof_var"] = pm_vk_u.isin(glof_all_vars_u) | pm_vk_g.isin(glof_all_vars_g)

    # parse HGMD direction & unseen-gene pathogenicity cleanly
    def parse_hgmd(df: pd.DataFrame) -> pd.DataFrame:
        refs, poss, alts = [], [], []
        for v in df["Uniprot_variant"].astype(str):
            m = re.match(r"^([A-Z])(\d+)([A-Z])$", v.strip())
            if m and m.group(1) in AA20 and m.group(3) in AA20 and m.group(1) != m.group(3):
                refs.append(m.group(1)); poss.append(int(m.group(2))); alts.append(m.group(3))
            else:
                refs.append(""); poss.append(-1); alts.append("")
        out = df.copy()
        out["uniprot_id"] = out["Uniprot_id"].astype(str)
        out["gene"] = out["Gene"].astype(str)
        out["ref_aa"] = refs; out["pos"] = poss; out["alt_aa"] = alts
        out = out[out["pos"] > 0].reset_index(drop=True)
        out["seq_match"] = [
            (u in by_acc and 1 <= int(p) <= len(by_acc[u]["sequence"]) and by_acc[u]["sequence"][int(p) - 1] == r)
            for u, p, r in zip(out["uniprot_id"], out["pos"], out["ref_aa"])
        ]
        out["in_glof_gene"] = out["gene"].isin(glof_all_genes) | out["uniprot_id"].isin(glof_all_uids)
        vk_u = out["uniprot_id"] + ":" + out["ref_aa"] + out["pos"].astype(str) + out["alt_aa"]
        vk_g = out["gene"] + ":" + out["ref_aa"] + out["pos"].astype(str) + out["alt_aa"]
        out["in_glof_var"] = vk_u.isin(glof_all_vars_u) | vk_g.isin(glof_all_vars_g)
        return out

    hgmd_dir = parse_hgmd(hgmd_vl)
    hgmd_dir["y_dir"] = (hgmd_dir["LABEL"] == "GOF").astype(np.int32)

    fc_uns = parse_hgmd(hgmd_fc[~hgmd_fc["Gene"].isin(glof_all_genes)].copy())
    fc_uns = fc_uns[~fc_uns["in_glof_gene"] & fc_uns["seq_match"]].reset_index(drop=True)
    fc_p = fc_uns[fc_uns["LABEL"] != "NEUTRAL"].copy()
    fc_n = fc_uns[fc_uns["LABEL"] == "NEUTRAL"].copy()
    rng = np.random.default_rng(42)
    n_parts = [grp if len(grp) <= 15 else grp.iloc[rng.choice(len(grp), 15, replace=False)] for _, grp in fc_n.groupby("gene", sort=True)]
    hgmd_path = pd.concat([fc_p] + n_parts, ignore_index=True)
    hgmd_path["y_path"] = (hgmd_path["LABEL"] != "NEUTRAL").astype(np.int32)

    # parse all 8 ProteinGym DMS assays
    dms_parts = []
    for fn, (gene, uid) in dms_specs.items():
        fp = DMS_DIR / fn
        if not fp.exists() or uid not in by_acc:
            continue
        seq = by_acc[uid]["sequence"]
        df = pd.read_csv(fp)
        rows = []
        for mut, sc, sb in zip(df["mutant"], df["DMS_score"], df["DMS_score_bin"]):
            if ":" in str(mut):
                continue
            m = re.match(r"^([A-Z])(\d+)([A-Z])$", str(mut).strip())
            if m and m.group(1) in AA20 and m.group(3) in AA20 and m.group(1) != m.group(3):
                p_i = int(m.group(2))
                if 1 <= p_i <= len(seq) and seq[p_i - 1] == m.group(1):
                    rows.append((m.group(1), p_i, m.group(3), float(sc), int(sb)))
        adf = pd.DataFrame(rows, columns=["ref_aa", "pos", "alt_aa", "dms_score", "dms_bin"])
        adf["assay"] = fp.stem
        adf["gene"] = gene
        adf["uniprot_id"] = uid
        adf["in_glof_gene"] = (gene in glof_all_genes) or (uid in glof_all_uids)
        if len(adf) > 1400:
            q_hi, q_lo = float(np.percentile(adf["dms_score"], 90)), float(np.percentile(adf["dms_score"], 15))
            hi = adf[adf["dms_score"] >= q_hi]
            lo = adf[adf["dms_score"] <= q_lo]
            mid = adf[(adf["dms_score"] < q_hi) & (adf["dms_score"] > q_lo)]
            if len(hi) > 500: hi = hi.iloc[rng.choice(len(hi), 500, replace=False)]
            if len(lo) > 500: lo = lo.iloc[rng.choice(len(lo), 500, replace=False)]
            if len(mid) > 400: mid = mid.iloc[rng.choice(len(mid), 400, replace=False)]
            adf = pd.concat([hi, lo, mid], ignore_index=True)
        dms_parts.append(adf)
    dms_df = pd.concat(dms_parts, ignore_index=True)

    # build unified protein table across ALL datasets
    all_uids = sorted(
        (set(glof["uniprot_id"]) | set(hgmd_dir["uniprot_id"]) | set(hgmd_path["uniprot_id"]) | set(pm["uniprot_id"]) | set(dms_df["uniprot_id"]))
        - {"", "nan"}
    )
    prot_rows = []
    for u in all_uids:
        if u not in by_acc:
            continue
        rec = by_acc[u]
        prot_rows.append({
            "uniprot_id": u,
            "gene_symbol": rec["gene_primary"],
            "sequence": rec["sequence"],
            "seq_len": len(rec["sequence"]),
            "protein_families": rec["protein_families"],
            "phys_features_json": rec["phys_features_json"],
        })
    prots = pd.DataFrame(prot_rows).reset_index(drop=True)
    prots = fetch_af2_pdbs(prots)

    # verify all 8 DMS UIDs got PDBs (retry individually if any missed!)
    for _, (g, u) in dms_specs.items():
        m = prots["uniprot_id"] == u
        if m.any() and not bool(prots.loc[m, "has_pdb"].iloc[0]):
            for ver in ("v6", "v4"):
                url = f"https://alphafold.ebi.ac.uk/files/AF-{u}-F1-model_{ver}.pdb"
                r = requests.get(url, timeout=60)
                if r.status_code == 200 and "\nATOM " in r.text:
                    fn = f"AF-{u}-F1-model_{ver}.pdb"
                    (PDB_DIR / fn).write_text(r.text)
                    prots.loc[m, "pdb_file"] = fn
                    prots.loc[m, "has_pdb"] = True
                    break

    # assign paralog family clusters and strict 5-fold gene-disjoint & family-disjoint CV splits on GLOF
    print("[4/4] assigning paralog clusters and strict 5-fold CV splits on GLOF...", flush=True)
    def family_key(row) -> str:
        fam = str(row["protein_families"]).strip()
        if fam and fam.lower() != "nan":
            return "FAM:" + fam.split(";")[0].split(",")[0].strip().lower()
        g = str(row["gene_symbol"])
        m = re.match(r"^([A-Z]{2,5})\d", g)
        return ("ROOT:" + m.group(1)) if m else ("GENE:" + g)

    prots["family_cluster"] = prots.apply(family_key, axis=1)
    u2c = dict(zip(prots["uniprot_id"], prots["family_cluster"]))
    u2p = dict(zip(prots["uniprot_id"], prots["has_pdb"]))

    glof["family_cluster"] = glof["uniprot_id"].map(u2c).fillna("GENE:" + glof["GENE_SYMBOL"].astype(str))
    glof["has_pdb"] = glof["uniprot_id"].map(u2p).fillna(False)
    ct = pd.crosstab(glof["GENE_SYMBOL"], glof["LABEL"])
    bi_g = set(ct[(ct.get("GOF", 0) > 0) & (ct.get("LOF", 0) > 0)].index)
    glof["is_bidir_gene"] = glof["GENE_SYMBOL"].isin(bi_g)

    sgkf_g = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    glof["fold_gene"] = -1
    for f, (_, te) in enumerate(sgkf_g.split(glof, glof["y"], groups=glof["GENE_SYMBOL"])):
        glof.iloc[te, glof.columns.get_loc("fold_gene")] = f

    sgkf_f = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    glof["fold_family"] = -1
    for f, (_, te) in enumerate(sgkf_f.split(glof, glof["y"], groups=glof["family_cluster"])):
        glof.iloc[te, glof.columns.get_loc("fold_family")] = f

    for df_ext in (hgmd_dir, hgmd_path, pm, dms_df):
        df_ext["has_pdb"] = df_ext["uniprot_id"].map(u2p).fillna(False)

    prots.to_parquet(DATA / "proteins.parquet", index=False)
    glof.to_parquet(DATA / "glof_all.parquet", index=False)
    hgmd_dir.to_parquet(DATA / "hgmd_dir.parquet", index=False)
    hgmd_path.to_parquet(DATA / "hgmd_path.parquet", index=False)
    pm.to_parquet(DATA / "premode_all.parquet", index=False)
    dms_df.to_parquet(DATA / "dms_all.parquet", index=False)

    summary = {
        "n_unique_proteins": int(len(prots)),
        "n_proteins_with_pdb": int(prots["has_pdb"].sum()),
        "glof_total": int(len(glof)),
        "glof_genes_total": int(glof["GENE_SYMBOL"].nunique()),
        "glof_struct_aligned": int((glof["seq_match"] & glof["has_pdb"]).sum()),
        "hgmd_dir_aligned": int((hgmd_dir["seq_match"] & hgmd_dir["has_pdb"]).sum()),
        "hgmd_dir_unseen_genes": int(hgmd_dir.loc[(~hgmd_dir["in_glof_gene"]) & hgmd_dir["seq_match"] & hgmd_dir["has_pdb"], "gene"].nunique()),
        "hgmd_path_unseen_aligned": int((hgmd_path["seq_match"] & hgmd_path["has_pdb"]).sum()),
        "premode_non_itan_aligned": int((~pm["data_source"].str.contains("Itan") & pm["seq_match"] & pm["has_pdb"]).sum()),
        "premode_cancer_ckb_unseen_genes": int(pm.loc[pm["data_source"].isin(["CKB", "Cancer"]) & (~pm["in_glof_gene"]) & pm["seq_match"] & pm["has_pdb"], "uniprot_id"].nunique()),
        "dms_assays_with_pdb": sorted(dms_df.loc[dms_df["has_pdb"], "assay"].unique().tolist()),
    }
    (DATA / "v3_assembly_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== V3 ASSEMBLY SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
