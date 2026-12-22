"""fetch official published competitor predictions for strictly apples-to-apples novelty audits.

retrieves two sets of public, open-license competitor scores:
  1. frontier foundation models from jennie-paper (github: victormaricato/jennie-paper):
     esm-3 (1.4b), esm-if1, evo2, esm-1v, and alphamissense on glof and gerasimavicius hgmd.
  2. official genome-wide logofunc predictions (zenodo: 13835271, cc-by-4.0) queried
     remotely via pure-python tabix (.tbi) + bgzf http range requests for every variant in
     the fresh 3-domain benchmarks (1,193 unseen uniprot genes, civic oncology, card11 and
     14 proteingym dms assays) plus the 144 unseen gerasimavicius hgmd clinical genes.
"""

from __future__ import annotations

import gzip
import json
import struct
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "external_baselines"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LOGOFUNC_GZ_URL = "https://zenodo.org/records/13835271/files/LoGoFuncVotingEnsemble_metadata_preds_final.csv.gz?download=1"
LOGOFUNC_TBI_URL = "https://zenodo.org/records/13835271/files/LoGoFuncVotingEnsemble_metadata_preds_final.csv.gz.tbi?download=1"
JENNIE_RAW_BASE = "https://raw.githubusercontent.com/victormaricato/jennie-paper/main/results"


def download_file(url: str, dest: Path, timeout: int = 120) -> bool:
    """download a remote file with retries and atomic rename."""
    if dest.exists() and dest.stat().st_size > 0:
        return True
    for attempt in range(4):
        try:
            with requests.get(url, stream=True, timeout=timeout) as r:
                if r.status_code == 404:
                    return False
                r.raise_for_status()
                tmp = dest.with_suffix(dest.suffix + ".tmp")
                with open(tmp, "wb") as fh:
                    for chunk in r.iter_content(chunk_size=1 << 18):
                        if chunk:
                            fh.write(chunk)
                tmp.replace(dest)
                return True
        except Exception as exc:
            if attempt == 3:
                print(f"  warn download failed {url}: {exc}", flush=True)
            time.sleep(1.5 * (2 ** attempt))
    return False


# =============================================================================
# 1. PURE-PYTHON TABIX + BGZF REMOTE RANGE READER
# =============================================================================
class RemoteTabixBGZF:
    """minimal pure-python tabix (.tbi) index + remote bgzf http range reader.

    supports querying genomic intervals [beg, end] (0-based half-open) directly
    against a remote bgzipped tsv file on zenodo without downloading multi-gb archives.
    """

    def __init__(self, tbi_path: Path, data_url: str):
        self.tbi_path = tbi_path
        self.data_url = data_url
        self.contigs: Dict[str, int] = {}
        self.bins_by_ref: List[Dict[int, List[Tuple[int, int]]]] = []
        self.lin_by_ref: List[List[int]] = []
        self._tls = threading.local()
        self._load_tbi()

    def _sess(self) -> requests.Session:
        if not hasattr(self._tls, "s"):
            s = requests.Session()
            s.headers.update({"User-Agent": "SignFoldAudit/3.2 (academic-research)"})
            self._tls.s = s
        return self._tls.s

    def _load_tbi(self) -> None:
        with gzip.open(self.tbi_path, "rb") as f:
            magic = f.read(4)
            if magic != b"TBI\x01":
                raise ValueError(f"invalid tabix magic: {magic!r}")
            n_ref, fmt, col_seq, col_beg, col_end, meta, skip, l_nm = struct.unpack("<8i", f.read(32))
            names = [n.decode("utf-8") for n in f.read(l_nm).split(b"\x00")[:-1]]
            for idx, nm in enumerate(names):
                self.contigs[nm] = idx

            for _ in range(n_ref):
                (n_bin,) = struct.unpack("<i", f.read(4))
                bmap: Dict[int, List[Tuple[int, int]]] = {}
                for _ in range(n_bin):
                    bin_id, n_chunk = struct.unpack("<Ii", f.read(8))
                    chunks = [struct.unpack("<QQ", f.read(16)) for _ in range(n_chunk)]
                    bmap[bin_id] = chunks
                (n_intv,) = struct.unpack("<i", f.read(4))
                lin = list(struct.unpack(f"<{n_intv}Q", f.read(8 * n_intv))) if n_intv > 0 else []
                self.bins_by_ref.append(bmap)
                self.lin_by_ref.append(lin)

    @staticmethod
    def _reg2bins(beg: int, end: int) -> List[int]:
        """standard htslib reg2bins mapping [beg, end) to overlapping tabix bin ids."""
        end -= 1
        bins = [0]
        for k in range(1 + (beg >> 26), 2 + (end >> 26)):
            bins.append(k)
        for k in range(9 + (beg >> 23), 10 + (end >> 23)):
            bins.append(k)
        for k in range(73 + (beg >> 20), 74 + (end >> 20)):
            bins.append(k)
        for k in range(585 + (beg >> 17), 586 + (end >> 17)):
            bins.append(k)
        for k in range(4681 + (beg >> 14), 4682 + (end >> 14)):
            bins.append(k)
        return bins

    def _get_byte_ranges(self, chrom: str, beg: int, end: int) -> List[Tuple[int, int, int, int]]:
        """resolve merged (compressed_start, compressed_end, ustart, uend) byte ranges."""
        c = chrom.replace("chr", "")
        if c not in self.contigs:
            return []
        rid = self.contigs[c]
        bmap = self.bins_by_ref[rid]
        lin = self.lin_by_ref[rid]
        # linear index minimum virtual offset for region start
        lin_idx = beg >> 14
        min_voff = lin[lin_idx] if lin_idx < len(lin) else (lin[-1] if lin else 0)

        chunks: List[Tuple[int, int]] = []
        for bid in self._reg2bins(beg, end):
            for c_beg, c_end in bmap.get(bid, ()):
                if c_end > min_voff:
                    chunks.append((max(c_beg, min_voff), c_end))
        if not chunks:
            return []

        chunks.sort()
        # merge overlapping or nearby compressed ranges (< 64kb gap) to minimize http round trips
        merged: List[Tuple[int, int]] = [chunks[0]]
        for s, e in chunks[1:]:
            ps, pe = merged[-1]
            if (s >> 16) <= (pe >> 16) + 65536:
                merged[-1] = (ps, max(pe, e))
            else:
                merged.append((s, e))

        out = []
        for s, e in merged:
            # pad compressed end by 66kb so the final bgzf block is completely contained
            out.append((s >> 16, (e >> 16) + 66000, s & 0xFFFF, e & 0xFFFF))
        return out

    @staticmethod
    def _decompress_bgzf_buffer(buf: bytes) -> bytes:
        """decompress a contiguous sequence of complete bgzf blocks."""
        out_parts: List[bytes] = []
        pos = 0
        n = len(buf)
        while pos + 18 <= n:
            if buf[pos] != 31 or buf[pos + 1] != 139:
                break
            xlen = struct.unpack_from("<H", buf, pos + 10)[0]
            # find BC subfield specifying total compressed block size minus 1
            bsize = None
            epos = pos + 12
            eend = epos + xlen
            while epos + 4 <= eend and epos + 4 <= n:
                si1, si2, slen = buf[epos], buf[epos + 1], struct.unpack_from("<H", buf, epos + 2)[0]
                if si1 == 66 and si2 == 67 and slen == 2 and epos + 6 <= n:
                    bsize = struct.unpack_from("<H", buf, epos + 4)[0] + 1
                    break
                epos += 4 + slen
            if bsize is None or pos + bsize > n:
                break
            cdata_start = pos + 12 + xlen
            cdata_end = pos + bsize - 8
            if cdata_end <= cdata_start:
                pos += bsize
                continue
            try:
                out_parts.append(zlib.decompress(buf[cdata_start:cdata_end], -zlib.MAX_WBITS))
            except zlib.error:
                break
            pos += bsize
        return b"".join(out_parts)

    def fetch_region_lines(self, chrom: str, beg: int, end: int) -> List[str]:
        """fetch and decode all tsv lines overlapping [beg, end) on chrom."""
        ranges = self._get_byte_ranges(chrom, beg, end)
        if not ranges:
            return []
        sess = self._sess()
        lines: List[str] = []
        for c_start, c_end, u_start, _ in ranges:
            raw = b""
            for attempt in range(5):
                try:
                    r = sess.get(
                        self.data_url,
                        headers={"Range": f"bytes={c_start}-{c_end}"},
                        timeout=45,
                    )
                    if r.status_code in (200, 206):
                        raw = r.content
                        break
                    if r.status_code in (429, 500, 502, 503, 504):
                        time.sleep(1.0 * (2 ** attempt))
                        continue
                    break
                except Exception:
                    time.sleep(1.0 * (2 ** attempt))
            if not raw:
                continue
            dec = self._decompress_bgzf_buffer(raw)
            if not dec:
                continue
            # start at uncompressed offset inside first block (or next newline if partial)
            txt = dec[u_start:].decode("utf-8", errors="ignore")
            for ln in txt.splitlines():
                if not ln or ln.startswith("#"):
                    continue
                parts = ln.split("\t")
                if len(parts) < 17:
                    continue
                try:
                    p = int(parts[1])
                except ValueError:
                    continue
                if p < beg:
                    continue
                if p > end:
                    break
                lines.append(ln)
        return lines


# =============================================================================
# 2. RESOLVE GRCh38 GENOMIC INTERVALS FOR TARGET GENES VIA MYGENE.INFO
# =============================================================================
def resolve_gene_intervals_grch38(genes: List[str], cache_file: Path) -> Dict[str, Tuple[str, int, int]]:
    """batch-resolve hgnc gene symbols to grch38 (chrom, start, end) intervals."""
    cached: Dict[str, Tuple[str, int, int]] = {}
    if cache_file.exists():
        raw = json.loads(cache_file.read_text())
        cached = {k: (v[0], int(v[1]), int(v[2])) for k, v in raw.items()}

    missing = sorted({g for g in genes if g and g not in cached})
    if missing:
        print(f"  resolving grch38 genomic intervals for {len(missing)} genes via mygene.info...", flush=True)
        valid_chrs = {str(i) for i in range(1, 23)} | {"X", "Y"}
        for i in range(0, len(missing), 250):
            batch = missing[i:i + 250]
            for attempt in range(4):
                try:
                    r = requests.post(
                        "https://mygene.info/v3/query",
                        json={
                            "q": batch,
                            "scopes": "symbol,alias",
                            "species": "human",
                            "fields": "symbol,genomic_pos",
                        },
                        timeout=60,
                    )
                    if r.status_code == 200:
                        for hit in r.json():
                            q = str(hit.get("query", ""))
                            if not q or q in cached:
                                continue
                            gp = hit.get("genomic_pos")
                            if isinstance(gp, list):
                                gp = next((x for x in gp if str(x.get("chr", "")) in valid_chrs), gp[0] if gp else None)
                            if isinstance(gp, dict) and str(gp.get("chr", "")) in valid_chrs:
                                cached[q] = (str(gp["chr"]), int(gp["start"]), int(gp["end"]))
                        break
                except Exception:
                    time.sleep(1.5 * (2 ** attempt))
        cache_file.write_text(json.dumps({k: list(v) for k, v in cached.items()}))
    return cached


def fetch_logofunc_for_targets(
    target_variants: Dict[str, Set[Tuple[str, int, str]]],
    gene_intervals: Dict[str, Tuple[str, int, int]],
    reader: RemoteTabixBGZF,
    out_parquet: Path,
) -> pd.DataFrame:
    """query official logofunc predictions for target (gene -> {(ref, pos, alt)}) sets."""
    existing_df = pd.read_parquet(out_parquet) if out_parquet.exists() else pd.DataFrame()
    done_genes: Set[str] = set(existing_df["gene"].unique()) if len(existing_df) else set()
    # also track genes already queried with 0 hits so reruns are idempotent
    done_marker = out_parquet.with_suffix(".done_genes.json")
    if done_marker.exists():
        done_genes |= set(json.loads(done_marker.read_text()))

    todo = [g for g in sorted(target_variants.keys()) if g not in done_genes and g in gene_intervals]
    print(f"  querying official logofunc via remote tabix for {len(todo)}/{len(target_variants)} genes...", flush=True)

    new_rows: List[dict] = []
    queried_now: List[str] = []

    def query_one_gene(gene: str) -> Tuple[str, List[dict]]:
        chrom, start, end = gene_intervals[gene]
        want = target_variants[gene]
        # cap ultra-huge genes (>2.5mb) by splitting into 500kb chunks if needed, usually <200kb
        lines = reader.fetch_region_lines(chrom, max(0, start - 500), end + 500)
        # aggregate by (ref_aa, pos, alt_aa) — average if multiple synonymous nucleotide changes hit same aa sub
        acc: Dict[Tuple[str, int, str], List[Tuple[float, float, float]]] = {}
        for ln in lines:
            parts = ln.split("\t")
            sym = parts[6]
            if sym != gene:
                continue
            try:
                pos = int(float(parts[10]))
                ref_aa = parts[11].strip()
                alt_aa = parts[12].strip()
            except ValueError:
                continue
            key = (ref_aa, pos, alt_aa)
            if key not in want:
                continue
            try:
                p_neu = float(parts[14])
                p_gof = float(parts[15])
                p_lof = float(parts[16])
                acc.setdefault(key, []).append((p_neu, p_gof, p_lof))
            except ValueError:
                continue

        rows = []
        for (ref_aa, pos, alt_aa), vals in acc.items():
            p_neu = float(np.mean([v[0] for v in vals]))
            p_gof = float(np.mean([v[1] for v in vals]))
            p_lof = float(np.mean([v[2] for v in vals]))
            denom = p_gof + p_lof
            lf_dir = float(p_gof / denom) if denom > 1e-12 else float("nan")
            rows.append({
                "gene": gene,
                "ref_aa": ref_aa,
                "pos": int(pos),
                "alt_aa": alt_aa,
                "logofunc_neu": p_neu,
                "logofunc_gof": p_gof,
                "logofunc_lof": p_lof,
                "logofunc_dir": lf_dir,
            })
        return gene, rows

    if todo:
        with ThreadPoolExecutor(max_workers=10) as ex:
            futs = {ex.submit(query_one_gene, g): g for g in todo}
            for fut in tqdm(as_completed(futs), total=len(futs), desc="Official LoGoFunc Tabix"):
                g, rows = fut.result()
                queried_now.append(g)
                new_rows.extend(rows)

    all_done = sorted(done_genes | set(queried_now))
    done_marker.write_text(json.dumps(all_done))

    if new_rows:
        df_new = pd.DataFrame(new_rows)
        out_df = pd.concat([existing_df, df_new], ignore_index=True) if len(existing_df) else df_new
        out_df = out_df.drop_duplicates(subset=["gene", "ref_aa", "pos", "alt_aa"]).reset_index(drop=True)
        out_df.to_parquet(out_parquet, index=False)
    else:
        out_df = existing_df
        if not out_parquet.exists():
            pd.DataFrame(columns=["gene", "ref_aa", "pos", "alt_aa", "logofunc_neu", "logofunc_gof", "logofunc_lof", "logofunc_dir"]).to_parquet(out_parquet, index=False)
    return out_df


def main() -> None:
    print("[1/3] downloading official frontier foundation model scores from jennie-paper...", flush=True)
    jfiles = [
        "01_alphamissense_GLOF.parquet",
        "02_esm_llr_esm1v_t33_650M_UR90S_1.parquet",
        "02_esm_llr_esm1v_t33_650M_UR90S_1_four.parquet",
        "15_esm3_llr.parquet",
        "15_esm3_llr_four.parquet",
        "16_esm_if_llr.parquet",
        "16_esm_if_llr_four.parquet",
        "18_evo2_llr_GLOF.parquet",
    ]
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(download_file, f"{JENNIE_RAW_BASE}/{fn}", OUT_DIR / fn): fn for fn in jfiles}
        for fut in as_completed(futs):
            fn = futs[fut]
            print(f"  {fn}: {'ok' if fut.result() else 'FAILED'}", flush=True)

    print("[2/3] preparing official logofunc remote tabix query across all unseen & fresh cohorts...", flush=True)
    tbi_path = OUT_DIR / "logofunc.tbi"
    download_file(LOGOFUNC_TBI_URL, tbi_path)
    reader = RemoteTabixBGZF(tbi_path, LOGOFUNC_GZ_URL)

    # collect target (gene -> {(ref_aa, pos, alt_aa)}) across all cohorts lacking official logofunc
    cohorts = [
        ("fresh_uniprot", ROOT / "results" / "v4_audit" / "v4_fresh_preds_uniprot_mutagen.parquet"),
        ("fresh_civic", ROOT / "results" / "v4_audit" / "v4_fresh_preds_civic.parquet"),
        ("fresh_dms", ROOT / "results" / "v4_audit" / "v4_fresh_preds_dms.parquet"),
        ("hgmd_unseen", ROOT / "results" / "v4_audit" / "v4_shipped_preds_hgmd_dir.parquet"),
    ]
    target_vars: Dict[str, Set[Tuple[str, int, str]]] = {}
    for cname, path in cohorts:
        df = pd.read_parquet(path)
        if cname == "hgmd_unseen":
            df = df[~df["in_glof_gene"]].copy()
        for g, r, p, a in zip(df["gene"], df["ref_aa"], df["pos"], df["alt_aa"]):
            target_vars.setdefault(str(g), set()).add((str(r), int(p), str(a)))
        print(f"  cohort {cname:15s}: {len(df):6d} variants across {df['gene'].nunique():4d} genes", flush=True)

    intervals = resolve_gene_intervals_grch38(list(target_vars.keys()), OUT_DIR / "gene_intervals_grch38.json")
    print(f"  resolved grch38 coordinates for {len(intervals)}/{len(target_vars)} unique genes", flush=True)

    print("[3/3] querying official genome-wide logofunc predictions from zenodo...", flush=True)
    lf_df = fetch_logofunc_for_targets(target_vars, intervals, reader, OUT_DIR / "official_logofunc_fetched.parquet")
    print(f"  fetched {len(lf_df):,} matched official logofunc variant predictions across {lf_df['gene'].nunique():,} genes!", flush=True)

    # report exact coverage per cohort
    key_set = set(zip(lf_df["gene"], lf_df["ref_aa"], lf_df["pos"], lf_df["alt_aa"]))
    for cname, path in cohorts:
        df = pd.read_parquet(path)
        if cname == "hgmd_unseen":
            df = df[~df["in_glof_gene"]].copy()
        hits = sum(1 for k in zip(df["gene"].astype(str), df["ref_aa"].astype(str), df["pos"].astype(int), df["alt_aa"].astype(str)) if k in key_set)
        print(f"  coverage {cname:15s}: {hits:6d} / {len(df):6d} ({100.0 * hits / max(len(df), 1):.1f}%)", flush=True)


if __name__ == "__main__":
    main()
