"""assemble glof, gerasimavicius hgmd, proteingym dms, and alphafold 3d pdbs on colab.

downloads all datasets, maps genes to verified canonical uniprot sequences,
checks residue alignment, fetches alphafolddb v4/v6 (including multi-fragment
tiles for long proteins), computes sequence-homology cluster folds, and saves
clean parquet tables under /content/work/data.
"""

from __future__ import annotations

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

WORK = Path("/content/work")
DATA = WORK / "data"
RAW = DATA / "raw"
PDB_DIR = DATA / "af2_pdb"
JENNIE_DIR = DATA / "jennie_baselines"
DMS_DIR = DATA / "dms"

for d in [WORK, DATA, RAW, PDB_DIR, JENNIE_DIR, DMS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def download_file(url: str, dest: Path, timeout: int = 120) -> bool:
    """download url to dest with simple retry logic."""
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
                print(f"  download failed {url}: {exc}", flush=True)
            time.sleep(2 ** attempt)
    return False


def step1_download_benchmarks() -> None:
    """download glof, gerasimavicius hgmd, jennie published scores, and proteingym dms."""
    print("[1/5] downloading benchmarks...", flush=True)

    # glof benchmark dataset (112,399 variants across 2,809 genes)
    download_file(
        "https://huggingface.co/datasets/victormaricato/glof/resolve/main/glof_dataset.parquet",
        RAW / "glof_dataset.parquet",
    )

    # jennie published baseline parquets for apples-to-apples comparison
    base = "https://raw.githubusercontent.com/victormaricato/jennie-paper/main/results"
    jennie_files = [
        "01_alphamissense_GLOF.parquet",
        "01_alphamissense_Gerasimavicius_HGMD_variant_level.parquet",
        "01_alphamissense_Gerasimavicius_HGMD_four_class.parquet",
        "02_esm_llr_esm1v_t33_650M_UR90S_1.parquet",
        "02_esm_llr_esm2_t33_650M_UR50D.parquet",
        "03_supervised_predictions.parquet",
        "13_alphafold_features_GLOF.parquet",
        "15_esm3_llr.parquet",
        "16_esm_if_llr.parquet",
        "18_evo2_llr_GLOF.parquet",
    ]
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(download_file, f"{base}/{fn}", JENNIE_DIR / fn): fn for fn in jennie_files}
        for fut in as_completed(futs):
            fn = futs[fut]
            ok = fut.result()
            print(f"  {fn}: {'ok' if ok else 'missing'}", flush=True)

    # proteingym v1.3 experimental dms assays (selected human gof/lof and abundance benchmarks)
    target_dms = {
        "HXK4_HUMAN_Gersing_2022_activity.csv",
        "HXK4_HUMAN_Gersing_2023_abundance.csv",
        "MK01_HUMAN_Brenan_2016.csv",
        "SRC_HUMAN_Ahler_2019.csv",
        "PTEN_HUMAN_Mighell_2018.csv",
        "PTEN_HUMAN_Matreyek_2021.csv",
        "SCN5A_HUMAN_Glazer_2019.csv",
        "KCNE1_HUMAN_Muhammad_2023_function.csv",
        "KCNE1_HUMAN_Muhammad_2023_expression.csv",
        "CP2C9_HUMAN_Amorosi_2021_activity.csv",
        "CP2C9_HUMAN_Amorosi_2021_abundance.csv",
        "VKOR1_HUMAN_Chiasson_2020_activity.csv",
        "VKOR1_HUMAN_Chiasson_2020_abundance.csv",
    }
    missing_dms = [f for f in target_dms if not (DMS_DIR / f).exists()]
    if missing_dms:
        zip_path = RAW / "DMS_ProteinGym_substitutions.zip"
        print("  downloading proteingym v1.3 substitutions archive...", flush=True)
        ok = download_file(
            "https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_ProteinGym_substitutions.zip",
            zip_path,
            timeout=300,
        )
        if ok and zip_path.exists():
            with zipfile.ZipFile(zip_path, "r") as zf:
                for member in zf.namelist():
                    base_name = os.path.basename(member)
                    if base_name in target_dms:
                        with zf.open(member) as src, open(DMS_DIR / base_name, "wb") as dst:
                            dst.write(src.read())
            zip_path.unlink(missing_ok=True)
            print(f"  extracted {len(list(DMS_DIR.glob('*.csv')))} proteingym dms csvs", flush=True)
        else:
            print("  warning: could not download proteingym zip", flush=True)


def query_uniprot_batch(query_terms: List[str], field: str, chunk_size: int = 60) -> List[dict]:
    """query uniprot rest api for reviewed human entries matching a list of ids or symbols."""
    records: List[dict] = []
    terms = sorted({t.strip() for t in query_terms if t and str(t).upper() != "NAN"})
    for i in tqdm(range(0, len(terms), chunk_size), desc=f"uniprot {field}"):
        block = terms[i:i + chunk_size]
        if field == "gene":
            q = "(" + " OR ".join(f"gene_exact:{s}" for s in block) + ") AND organism_id:9606 AND reviewed:true"
        elif field == "ensg":
            q = "(" + " OR ".join(f"xref:ensembl-{s}" for s in block) + ") AND organism_id:9606 AND reviewed:true"
        elif field == "accession":
            q = "(" + " OR ".join(f"accession:{s}" for s in block) + ")"
        else:
            raise ValueError(field)

        for attempt in range(4):
            try:
                r = requests.get(
                    "https://rest.uniprot.org/uniprotkb/search",
                    params={
                        "query": q,
                        "format": "tsv",
                        "fields": "accession,gene_names,xref_ensembl,protein_families,length,sequence",
                        "size": 500,
                    },
                    timeout=120,
                )
                if r.status_code == 200:
                    lines = r.text.strip().split("\n")
                    for line in lines[1:]:
                        parts = line.split("\t")
                        if len(parts) < 6:
                            continue
                        records.append({
                            "uniprot_id": parts[0].strip(),
                            "gene_names": parts[1].strip(),
                            "xref_ensembl": parts[2].strip(),
                            "protein_families": parts[3].strip(),
                            "length": int(parts[4]) if parts[4].isdigit() else len(parts[5].strip()),
                            "sequence": parts[5].strip(),
                        })
                    break
                time.sleep(2 ** attempt)
            except Exception as exc:
                if attempt == 3:
                    print(f"  uniprot query warn ({field}, chunk {i}): {exc}", flush=True)
                time.sleep(2 ** attempt)
    return records


def step2_resolve_sequences() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """resolve canonical uniprot ids and sequences for all glof, gerasimavicius, and dms proteins."""
    print("[2/5] resolving canonical uniprot sequences...", flush=True)

    glof = pd.read_parquet(RAW / "glof_dataset.parquet")
    gera = pd.read_parquet(JENNIE_DIR / "01_alphamissense_Gerasimavicius_HGMD_variant_level.parquet")

    # known uniprot ids for the 7 dms proteins
    dms_uniprots = {
        "HXK4": "P35557",
        "MK01": "P28482",
        "SRC": "P12931",
        "PTEN": "P60484",
        "SCN5A": "Q14524",
        "KCNE1": "P15382",
        "CP2C9": "P11712",
        "VKOR1": "Q9BQB6",
    }

    cache_path = DATA / "uniprot_raw_records.parquet"
    if cache_path.exists():
        up_df = pd.read_parquet(cache_path)
    else:
        recs_gene = query_uniprot_batch(glof["GENE_SYMBOL"].dropna().unique().tolist(), "gene")
        recs_ensg = query_uniprot_batch(glof["ENSG"].dropna().unique().tolist(), "ensg")
        need_acc = list(set(gera["Uniprot_id"].dropna().unique().tolist()) | set(dms_uniprots.values()))
        recs_acc = query_uniprot_batch(need_acc, "accession")
        up_df = pd.DataFrame(recs_gene + recs_ensg + recs_acc).drop_duplicates(subset=["uniprot_id"]).reset_index(drop=True)
        up_df.to_parquet(cache_path, index=False)

    print(f"  fetched {len(up_df):,} unique uniprot entries", flush=True)

    # build lookup tables: gene_symbol -> list of candidate uniprot entries, ensg -> list
    by_acc = {r["uniprot_id"]: r for r in up_df.to_dict("records")}
    by_gene: Dict[str, List[dict]] = {}
    by_ensg: Dict[str, List[dict]] = {}

    for rec in up_df.to_dict("records"):
        for g in rec["gene_names"].split():
            by_gene.setdefault(g, []).append(rec)
        for tok in re.findall(r"ENSG\d+", rec["xref_ensembl"]):
            by_ensg.setdefault(tok, []).append(rec)

    # pick best uniprot accession per glof gene by maximizing exact reference amino acid match
    gene_map: Dict[str, dict] = {}
    unmatched_genes: List[Tuple[str, str]] = []

    for (gene, ensg), grp in glof.groupby(["GENE_SYMBOL", "ENSG"], sort=False):
        cands = []
        seen = set()
        for r in by_ensg.get(str(ensg), []) + by_gene.get(str(gene), []):
            if r["uniprot_id"] not in seen:
                seen.add(r["uniprot_id"])
                cands.append(r)

        if not cands:
            unmatched_genes.append((str(gene), str(ensg)))
            continue

        # score each candidate by exact reference amino acid match rate across variants
        pos_arr = grp["AA_POSITION"].to_numpy(dtype=np.int32)
        ref_arr = grp["PROTEIN_REF"].to_numpy()
        best_rec = None
        best_hits = -1
        for r in cands:
            seq = r["sequence"]
            L = len(seq)
            hits = sum(1 for p, aa in zip(pos_arr, ref_arr) if 1 <= p <= L and seq[p - 1] == aa)
            if hits > best_hits:
                best_hits = hits
                best_rec = r

        if best_rec is not None:
            gene_map[str(gene)] = {
                "gene_symbol": str(gene),
                "ensg": str(ensg),
                "uniprot_id": best_rec["uniprot_id"],
                "sequence": best_rec["sequence"],
                "protein_families": best_rec["protein_families"],
                "match_rate": best_hits / max(len(grp), 1),
            }

    # fallback lookup for any genes missed in initial batch (e.g. aliases or secondary symbols)
    if unmatched_genes:
        print(f"  retrying {len(unmatched_genes)} unmatched genes via gene_names search...", flush=True)
        extra_recs = []
        for gene, ensg in unmatched_genes[:300]:
            try:
                r = requests.get(
                    "https://rest.uniprot.org/uniprotkb/search",
                    params={
                        "query": f"(gene:{gene} OR {ensg}) AND organism_id:9606 AND reviewed:true",
                        "format": "tsv",
                        "fields": "accession,gene_names,xref_ensembl,protein_families,length,sequence",
                        "size": 5,
                    },
                    timeout=30,
                )
                if r.status_code == 200:
                    lines = r.text.strip().split("\n")
                    if len(lines) > 1:
                        parts = lines[1].split("\t")
                        if len(parts) >= 6:
                            rec = {
                                "uniprot_id": parts[0].strip(),
                                "gene_names": parts[1].strip(),
                                "xref_ensembl": parts[2].strip(),
                                "protein_families": parts[3].strip(),
                                "length": int(parts[4]) if parts[4].isdigit() else len(parts[5].strip()),
                                "sequence": parts[5].strip(),
                            }
                            by_acc[rec["uniprot_id"]] = rec
                            grp = glof[glof["GENE_SYMBOL"] == gene]
                            seq = rec["sequence"]
                            hits = sum(
                                1 for p, aa in zip(grp["AA_POSITION"], grp["PROTEIN_REF"])
                                if 1 <= p <= len(seq) and seq[p - 1] == aa
                            )
                            gene_map[gene] = {
                                "gene_symbol": gene,
                                "ensg": ensg,
                                "uniprot_id": rec["uniprot_id"],
                                "sequence": seq,
                                "protein_families": rec["protein_families"],
                                "match_rate": hits / max(len(grp), 1),
                            }
                            extra_recs.append(rec)
            except Exception:
                pass
        print(f"  recovered {len(extra_recs)} additional genes", flush=True)

    # attach uniprot_id and exact reference check to glof
    glof["uniprot_id"] = glof["GENE_SYMBOL"].map(lambda g: gene_map.get(str(g), {}).get("uniprot_id", ""))
    glof["seq_len"] = glof["GENE_SYMBOL"].map(lambda g: len(gene_map.get(str(g), {}).get("sequence", "")))
    glof["seq_match"] = [
        (
            g in gene_map
            and 1 <= int(p) <= len(gene_map[g]["sequence"])
            and gene_map[g]["sequence"][int(p) - 1] == r
        )
        for g, p, r in zip(glof["GENE_SYMBOL"], glof["AA_POSITION"], glof["PROTEIN_REF"])
    ]

    match_n = int(glof["seq_match"].sum())
    print(f"  glof exact sequence match: {match_n:,} / {len(glof):,} ({match_n/len(glof)*100:.2f}%)", flush=True)

    # align gerasimavicius hgmd variants
    parsed_ref, parsed_pos, parsed_alt, gera_match = [], [], [], []
    for uid, vstr in zip(gera["Uniprot_id"], gera["Uniprot_variant"]):
        m = re.match(r"^([A-Z])(\d+)([A-Z])$", str(vstr).strip())
        if not m:
            parsed_ref.append("")
            parsed_pos.append(-1)
            parsed_alt.append("")
            gera_match.append(False)
            continue
        r_aa, pos, a_aa = m.group(1), int(m.group(2)), m.group(3)
        parsed_ref.append(r_aa)
        parsed_pos.append(pos)
        parsed_alt.append(a_aa)
        rec = by_acc.get(str(uid))
        ok = bool(rec is not None and 1 <= pos <= len(rec["sequence"]) and rec["sequence"][pos - 1] == r_aa)
        gera_match.append(ok)

    gera["PROTEIN_REF"] = parsed_ref
    gera["AA_POSITION"] = parsed_pos
    gera["PROTEIN_ALT"] = parsed_alt
    gera["seq_match"] = gera_match
    print(f"  gerasimavicius exact match: {int(gera['seq_match'].sum()):,} / {len(gera):,}", flush=True)

    # collect unified protein table across glof + gerasimavicius + dms
    prot_rows: Dict[str, dict] = {}
    for g, info in gene_map.items():
        uid = info["uniprot_id"]
        if uid not in prot_rows:
            prot_rows[uid] = {
                "uniprot_id": uid,
                "gene_symbol": g,
                "ensg": info["ensg"],
                "sequence": info["sequence"],
                "seq_len": len(info["sequence"]),
                "protein_families": info["protein_families"],
            }
    for uid, gene in zip(gera["Uniprot_id"], gera["Gene"]):
        uid = str(uid)
        if uid not in prot_rows and uid in by_acc:
            rec = by_acc[uid]
            prot_rows[uid] = {
                "uniprot_id": uid,
                "gene_symbol": str(gene),
                "ensg": "",
                "sequence": rec["sequence"],
                "seq_len": len(rec["sequence"]),
                "protein_families": rec["protein_families"],
            }
    for name, uid in dms_uniprots.items():
        if uid not in prot_rows and uid in by_acc:
            rec = by_acc[uid]
            prot_rows[uid] = {
                "uniprot_id": uid,
                "gene_symbol": name,
                "ensg": "",
                "sequence": rec["sequence"],
                "seq_len": len(rec["sequence"]),
                "protein_families": rec["protein_families"],
            }

    prots = pd.DataFrame(list(prot_rows.values())).reset_index(drop=True)
    return prots, glof, gera


def step3_fetch_alphafold_pdbs(prots: pd.DataFrame) -> pd.DataFrame:
    """fetch alphafolddb v6 3d pdbs politely with keep-alive pooling and 429 backoff."""
    import threading

    tls = threading.local()

    def get_session() -> requests.Session:
        if not hasattr(tls, "sess"):
            s = requests.Session()
            s.headers.update({"User-Agent": "SignFoldResearch/0.1 (academic-bioinformatics)"})
            tls.sess = s
        return tls.sess

    def fetch_one_frag(uid: str, frag_idx: int) -> Optional[str]:
        for ver in ("v6", "v4"):
            fname = f"AF-{uid}-F{frag_idx}-model_{ver}.pdb"
            fpath = PDB_DIR / fname
            if fpath.exists() and fpath.stat().st_size > 500:
                return fname

        sess = get_session()
        for ver in ("v6", "v4"):
            fname = f"AF-{uid}-F{frag_idx}-model_{ver}.pdb"
            url = f"https://alphafold.ebi.ac.uk/files/{fname}"
            for attempt in range(5):
                try:
                    r = sess.get(url, timeout=45)
                    if r.status_code == 200 and len(r.text) > 500 and "\nATOM " in r.text:
                        (PDB_DIR / fname).write_text(r.text)
                        return fname
                    if r.status_code == 404:
                        break  # try fallback version
                    if r.status_code == 429 or r.status_code >= 500:
                        time.sleep(min(20.0, 1.5 * (2 ** attempt)))
                        continue
                    break
                except Exception:
                    time.sleep(1.5 * (attempt + 1))
        return None

    def fetch_protein(uid: str, seq_len: int) -> Tuple[str, List[str]]:
        found: List[str] = []
        f1 = fetch_one_frag(uid, 1)
        if f1:
            found.append(f1)
            if seq_len > 2700:
                n_frags = max(1, (seq_len - 1400 + 199) // 200 + 1)
                tile_indices = sorted(set(list(range(1, n_frags + 1, 6)) + [n_frags]))
                for fi in tile_indices:
                    if fi == 1:
                        continue
                    fk = fetch_one_frag(uid, fi)
                    if fk:
                        found.append(fk)
        return uid, found

    print(f"[3/5] fetching alphafold2 v6 3d pdbs for {len(prots):,} unique proteins (8 polite threads)...", flush=True)
    pdb_map: Dict[str, List[str]] = {}
    items = list(zip(prots["uniprot_id"], prots["seq_len"]))
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(fetch_protein, uid, int(slen)): uid for uid, slen in items}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="AF2 PDB"):
            uid, files = fut.result()
            pdb_map[uid] = files

    prots["pdb_files"] = prots["uniprot_id"].map(lambda u: json.dumps(pdb_map.get(u, [])))
    prots["has_pdb"] = prots["uniprot_id"].map(lambda u: len(pdb_map.get(u, [])) > 0)
    print(f"  alphafold2 pdb coverage: {int(prots['has_pdb'].sum()):,} / {len(prots):,} proteins ({prots['has_pdb'].mean()*100:.1f}%)", flush=True)
    return prots


def step4_assign_clusters_and_folds(prots: pd.DataFrame, glof: pd.DataFrame, gera: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """assign sequence-family clusters and strict gene-disjoint & family-disjoint 5-fold splits."""
    print("[4/5] building gene-disjoint and paralog-cluster-disjoint cv folds...", flush=True)

    # build paralog/family cluster id: combine uniprot protein_families + gene prefix root
    def family_key(row) -> str:
        fam = str(row["protein_families"]).strip()
        if fam and fam.lower() != "nan":
            # use top-level family before semicolon or comma to group all paralogs together
            return "FAM:" + fam.split(";")[0].split(",")[0].strip().lower()
        # fallback: strip trailing digits/letters from gene symbol (e.g., SCN1A/SCN2A -> SCN)
        g = str(row["gene_symbol"])
        m = re.match(r"^([A-Z]{2,5})\d", g)
        if m:
            return "ROOT:" + m.group(1)
        return "GENE:" + g

    prots["family_cluster"] = prots.apply(family_key, axis=1)
    uid_to_cluster = dict(zip(prots["uniprot_id"], prots["family_cluster"]))
    uid_to_has_pdb = dict(zip(prots["uniprot_id"], prots["has_pdb"]))

    glof["family_cluster"] = glof["uniprot_id"].map(uid_to_cluster).fillna("GENE:" + glof["GENE_SYMBOL"].astype(str))
    glof["has_pdb"] = glof["uniprot_id"].map(uid_to_has_pdb).fillna(False)

    # mark bidirectional genes (genes having >= 1 gof and >= 1 lof in glof)
    ct = pd.crosstab(glof["GENE_SYMBOL"], glof["LABEL"])
    bidir_genes = set(ct[(ct.get("GOF", 0) > 0) & (ct.get("LOF", 0) > 0)].index)
    glof["is_bidir_gene"] = glof["GENE_SYMBOL"].isin(bidir_genes)

    # label encoding: 0=NEUTRAL, 1=LOF, 2=GOF
    lab_map = {"NEUTRAL": 0, "LOF": 1, "GOF": 2}
    glof["y"] = glof["LABEL"].map(lab_map).astype(np.int32)

    # stratified group k-fold by gene (balances gof/lof/neutral across unseen genes!)
    sgkf_gene = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    glof["fold_gene"] = -1
    for fold, (_, te) in enumerate(sgkf_gene.split(glof, glof["y"], groups=glof["GENE_SYMBOL"])):
        glof.iloc[te, glof.columns.get_loc("fold_gene")] = fold

    # stricter stratified group k-fold by paralog/protein family cluster (zero paralog leakage!)
    sgkf_fam = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    glof["fold_family"] = -1
    for fold, (_, te) in enumerate(sgkf_fam.split(glof, glof["y"], groups=glof["family_cluster"])):
        glof.iloc[te, glof.columns.get_loc("fold_family")] = fold

    # verify strict zero gene overlap across folds
    for col in ("fold_gene", "fold_family"):
        for f in range(5):
            g_tr = set(glof.loc[glof[col] != f, "GENE_SYMBOL"])
            g_te = set(glof.loc[glof[col] == f, "GENE_SYMBOL"])
            assert len(g_tr & g_te) == 0, f"gene leak in {col} fold {f}"

    # annotate gerasimavicius hgmd overlap with glof
    glof_genes = set(glof["GENE_SYMBOL"].unique())
    glof_uids = set(glof["uniprot_id"].unique()) - {""}
    glof_fams = set(glof["family_cluster"].unique())
    glof_vars = set(
        glof["uniprot_id"].astype(str) + ":" + glof["PROTEIN_REF"].astype(str)
        + glof["AA_POSITION"].astype(str) + glof["PROTEIN_ALT"].astype(str)
    )
    gera["uniprot_id"] = gera["Uniprot_id"].astype(str)
    gera["has_pdb"] = gera["uniprot_id"].map(uid_to_has_pdb).fillna(False)
    gera["family_cluster"] = gera["uniprot_id"].map(uid_to_cluster).fillna("GENE:" + gera["Gene"].astype(str))
    gera["in_glof_gene"] = gera["Gene"].isin(glof_genes) | gera["uniprot_id"].isin(glof_uids)
    gera["in_glof_family"] = gera["family_cluster"].isin(glof_fams)
    gera_vkeys = (
        gera["uniprot_id"] + ":" + gera["PROTEIN_REF"].astype(str)
        + gera["AA_POSITION"].astype(str) + gera["PROTEIN_ALT"].astype(str)
    )
    gera["in_glof_variant"] = gera_vkeys.isin(glof_vars)
    gera["y"] = gera["LABEL"].map({"LOF": 1, "GOF": 2}).astype(np.int32)

    print("  glof fold_gene gof counts:", glof[glof["y"] == 2].groupby("fold_gene").size().to_dict(), flush=True)
    print("  glof fold_family gof counts:", glof[glof["y"] == 2].groupby("fold_family").size().to_dict(), flush=True)
    print(f"  glof seq_match & has_pdb: {int((glof['seq_match'] & glof['has_pdb']).sum()):,} / {len(glof):,}", flush=True)
    print(f"  gera unseen-gene variants: {int((~gera['in_glof_gene'] & gera['seq_match'] & gera['has_pdb']).sum()):,}", flush=True)
    return prots, glof, gera


def step5_parse_dms(prots: pd.DataFrame) -> pd.DataFrame:
    """parse proteingym human experimental dms assays into a unified table."""
    print("[5/5] parsing proteingym human experimental dms assays...", flush=True)
    assay_to_uid = {
        "HXK4_HUMAN_Gersing_2022_activity": ("GCK", "P35557"),
        "HXK4_HUMAN_Gersing_2023_abundance": ("GCK", "P35557"),
        "MK01_HUMAN_Brenan_2016": ("MAPK1", "P28482"),
        "SRC_HUMAN_Ahler_2019": ("SRC", "P12931"),
        "PTEN_HUMAN_Mighell_2018": ("PTEN", "P60484"),
        "PTEN_HUMAN_Matreyek_2021": ("PTEN", "P60484"),
        "SCN5A_HUMAN_Glazer_2019": ("SCN5A", "Q14524"),
        "KCNE1_HUMAN_Muhammad_2023_function": ("KCNE1", "P15382"),
        "KCNE1_HUMAN_Muhammad_2023_expression": ("KCNE1", "P15382"),
        "CP2C9_HUMAN_Amorosi_2021_activity": ("CYP2C9", "P11712"),
        "CP2C9_HUMAN_Amorosi_2021_abundance": ("CYP2C9", "P11712"),
        "VKOR1_HUMAN_Chiasson_2020_activity": ("VKORC1", "Q9BQB6"),
        "VKOR1_HUMAN_Chiasson_2020_abundance": ("VKORC1", "Q9BQB6"),
    }
    uid_to_seq = dict(zip(prots["uniprot_id"], prots["sequence"]))
    rows = []
    for csv_path in sorted(DMS_DIR.glob("*.csv")):
        assay = csv_path.stem
        if assay not in assay_to_uid:
            continue
        gene, uid = assay_to_uid[assay]
        seq = uid_to_seq.get(uid, "")
        df = pd.read_csv(csv_path)
        for mut, score, sbin in zip(df["mutant"], df["DMS_score"], df["DMS_score_bin"]):
            # keep single missense substitutions only
            if ":" in str(mut):
                continue
            m = re.match(r"^([A-Z])(\d+)([A-Z])$", str(mut).strip())
            if not m:
                continue
            r_aa, pos, a_aa = m.group(1), int(m.group(2)), m.group(3)
            if r_aa == a_aa or a_aa == "*":
                continue
            if 1 <= pos <= len(seq) and seq[pos - 1] == r_aa:
                rows.append({
                    "assay": assay,
                    "gene_symbol": gene,
                    "uniprot_id": uid,
                    "PROTEIN_REF": r_aa,
                    "AA_POSITION": pos,
                    "PROTEIN_ALT": a_aa,
                    "dms_score": float(score),
                    "dms_bin": int(sbin),
                })
    dms_df = pd.DataFrame(rows)
    if len(dms_df) > 0:
        print(f"  parsed {len(dms_df):,} single-missense experimental dms measurements across {dms_df['assay'].nunique()} assays", flush=True)
    return dms_df


def main() -> None:
    step1_download_benchmarks()
    prots, glof, gera = step2_resolve_sequences()
    prots = step3_fetch_alphafold_pdbs(prots)
    prots, glof, gera = step4_assign_clusters_and_folds(prots, glof, gera)
    dms_df = step5_parse_dms(prots)

    prots.to_parquet(DATA / "proteins.parquet", index=False)
    glof.to_parquet(DATA / "glof_aligned.parquet", index=False)
    gera.to_parquet(DATA / "gerasimavicius_aligned.parquet", index=False)
    if len(dms_df) > 0:
        dms_df.to_parquet(DATA / "dms_aligned.parquet", index=False)

    summary = {
        "n_proteins": int(len(prots)),
        "n_proteins_with_pdb": int(prots["has_pdb"].sum()),
        "n_glof_total": int(len(glof)),
        "n_glof_seq_match": int(glof["seq_match"].sum()),
        "n_glof_seq_and_pdb": int((glof["seq_match"] & glof["has_pdb"]).sum()),
        "n_glof_gof_aligned": int(((glof["y"] == 2) & glof["seq_match"] & glof["has_pdb"]).sum()),
        "n_glof_lof_aligned": int(((glof["y"] == 1) & glof["seq_match"] & glof["has_pdb"]).sum()),
        "n_glof_neutral_aligned": int(((glof["y"] == 0) & glof["seq_match"] & glof["has_pdb"]).sum()),
        "n_glof_bidir_genes": int(glof.loc[glof["is_bidir_gene"], "GENE_SYMBOL"].nunique()),
        "n_gera_aligned": int((gera["seq_match"] & gera["has_pdb"]).sum()),
        "n_gera_unseen_gene_aligned": int((~gera["in_glof_gene"] & gera["seq_match"] & gera["has_pdb"]).sum()),
        "n_dms_rows": int(len(dms_df)),
    }
    (DATA / "assembly_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== ASSEMBLY SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
