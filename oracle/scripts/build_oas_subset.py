"""Build the OAS paired-human subset for SSH2.0 weak-supervision pseudo-labeling.

Produces:
  data/oas/oas_paired_human_100k.parquet
    columns = [id, heavy, light, study, v_gene_h, j_gene_h, v_gene_l, j_gene_l]
  data/oas/oas_paired_human_100k.manifest.json   (seed, git SHA, inputs, stage counts)

Pipeline (fully reproducible; fixed seed):
  1. Download every paired CSV listed in oracle/data/oas_bulk_download.sh into a
     non-Drive cache (resumable: skips files already present and non-empty).
  2. Stream each file. Keep runs whose metadata Species == "human". Per row require:
     IGH heavy + IGK/IGL light, productive, in-frame (vj_in_frame), no stop codon, and a
     valid 20-AA variable domain of plausible length on both chains.
  3. Redundancy reduction: collapse to one representative per clonotype
     (v_gene_h, j_gene_h, cdr3_aa_h, cdr3_aa_l) -- OAS is dominated by clonal expansions.
  4. Held-out protection: drop any sequence whose heavy or light EXACTLY matches, or whose
     heavy is >=95% identical to, any VH/VL in GDPa1 u Jain137 u GDPa3 u GDPa1+Jain2024-calibrated.
  5. Random-sample exactly N=100,000 (seed=42).
  6. Write parquet + manifest.

Run (CPU, local):
  export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/abdev"
  uv run --extra oas python scripts/build_oas_subset.py

The generation half consumes this exact parquet at data/oas/oas_paired_human_100k.parquet.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from abdev.config import DATA_DIR, REPO_ROOT  # noqa: E402

# --- locked parameters (record any change in the manifest) ---
SEED = 42
TARGET_N = 100_000
IDENTITY_DROP = 95.0  # drop OAS heavy >= this % identity to any held-out VH
MIN_LEN, MAX_LEN = 90, 200  # plausible variable-domain length on each chain
AA = set("ACDEFGHIKLMNPQRSTVWY")
READ_CHUNK = 200_000  # rows per pandas chunk (memory bound for large runs e.g. Jaffe_2022)

BULK_SH = REPO_ROOT / "oracle" / "data" / "oas_bulk_download.sh"
OUT_PARQUET = DATA_DIR / "oas" / "oas_paired_human_100k.parquet"
OUT_MANIFEST = DATA_DIR / "oas" / "oas_paired_human_100k.manifest.json"

# AIRR columns we need (per chain). Files missing any of these are skipped.
COLS_H = [
    "locus_heavy", "productive_heavy", "vj_in_frame_heavy", "stop_codon_heavy",
    "v_call_heavy", "j_call_heavy", "sequence_alignment_aa_heavy", "cdr3_aa_heavy",
]
COLS_L = [
    "locus_light", "productive_light", "vj_in_frame_light", "stop_codon_light",
    "v_call_light", "j_call_light", "sequence_alignment_aa_light", "cdr3_aa_light",
]
USECOLS = COLS_H + COLS_L

# Held-out sources: (path, vh_col, vl_col). Union protects the GDPa3 test + keeps SSH2.0 general.
HELDOUT_SOURCES = [
    (DATA_DIR / "GDPa1_v1.2_20250814.csv", "vh_protein_sequence", "vl_protein_sequence"),
    (DATA_DIR / "SSH2.0" / "jain_et_al_ssh2_training.csv", "VH", "VL"),
    (DATA_DIR / "GDPa3_20260106.csv", "vh_protein_sequence", "vl_protein_sequence"),
    (DATA_DIR / "GDPa1_plus_Jain2024_calibrated.csv", "vh_protein_sequence", "vl_protein_sequence"),
]


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


# --- 1. download ------------------------------------------------------------
def parse_urls(sh: Path) -> list[str]:
    urls = []
    for line in sh.read_text().splitlines():
        line = line.strip()
        if line.startswith("wget ") and "http" in line:
            urls.append(line.split()[-1])
    return sorted(set(urls))  # deterministic order


def study_and_name(url: str) -> tuple[str, str]:
    # .../paired/<Study>/csv/<file>.csv.gz
    parts = url.rstrip("/").split("/")
    return parts[-3], parts[-1]


def download_all(urls: list[str], cache: Path, skip_download: bool) -> list[Path]:
    paths = []
    n_fetched = 0
    for i, url in enumerate(urls, 1):
        study, name = study_and_name(url)
        dest = cache / study / name
        paths.append(dest)
        if dest.exists() and dest.stat().st_size > 0:
            continue
        if skip_download:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        for attempt in range(3):
            try:
                urllib.request.urlretrieve(url, tmp)  # noqa: S310 (trusted OPIG host)
                tmp.replace(dest)
                n_fetched += 1
                break
            except Exception as e:  # transient network errors -> retry
                if tmp.exists():
                    tmp.unlink()
                if attempt == 2:
                    print(f"  [warn] failed after 3 tries: {url} ({e})", flush=True)
                else:
                    time.sleep(2 * (attempt + 1))
        if i % 25 == 0 or i == len(urls):
            print(f"  download {i}/{len(urls)} (fetched this run: {n_fetched})", flush=True)
    return paths


# --- 2. parse + filter ------------------------------------------------------
def file_species(path: Path) -> str | None:
    """Read the OAS run-level metadata (JSON on line 1) and return its Species, or None."""
    try:
        with __import__("gzip").open(path, "rt") as fh:
            meta = json.loads(next(fh).strip().strip('"').replace('""', '"'))
        return str(meta.get("Species", "")).strip()
    except Exception:
        return None


def gene_of(call: str) -> str:
    """v_call/j_call -> gene without allele: 'IGHV3-23*01,IGHV3-23*04' -> 'IGHV3-23'."""
    if not isinstance(call, str) or not call:
        return ""
    first = call.replace(",", " ").split()[0]
    return first.split("*")[0]


def is_true(x: str) -> bool:
    return isinstance(x, str) and x.strip().upper().startswith("T")


def valid_aa(seq: str) -> bool:
    return (
        isinstance(seq, str)
        and MIN_LEN <= len(seq) <= MAX_LEN
        and not (set(seq) - AA)
    )


def process_file(path: Path, seen_clonotypes: set, rows: list) -> tuple[int, int]:
    """Stream one human paired CSV; append unique-clonotype kept rows to `rows`.

    Returns (raw_rows, kept_rows) for this file.
    """
    study = path.parent.name
    raw = kept = 0
    try:
        reader = pd.read_csv(
            path, compression="gzip", skiprows=1, usecols=USECOLS,
            dtype=str, chunksize=READ_CHUNK, na_filter=False,
        )
    except (ValueError, OSError) as e:
        print(f"  [skip] {study}/{path.name}: {e}", flush=True)
        return 0, 0

    for chunk in reader:
        raw += len(chunk)
        # cheap vectorized filters first
        m = (
            chunk.locus_heavy.eq("H")  # OPIG paired CSVs use single-letter loci (H/K/L)
            & chunk.locus_light.isin(("K", "L"))
            & chunk.productive_heavy.str.upper().str.startswith("T")
            & chunk.productive_light.str.upper().str.startswith("T")
            & chunk.vj_in_frame_heavy.str.upper().str.startswith("T")
            & chunk.vj_in_frame_light.str.upper().str.startswith("T")
            & ~chunk.stop_codon_heavy.str.upper().str.startswith("T")
            & ~chunk.stop_codon_light.str.upper().str.startswith("T")
        )
        sub = chunk[m]
        for r in sub.itertuples(index=False):
            h = r.sequence_alignment_aa_heavy.strip().upper()
            light_s = r.sequence_alignment_aa_light.strip().upper()
            if not valid_aa(h) or not valid_aa(light_s):
                continue
            c3h, c3l = r.cdr3_aa_heavy.strip().upper(), r.cdr3_aa_light.strip().upper()
            if not c3h or not c3l:
                continue
            vgh, jgh = gene_of(r.v_call_heavy), gene_of(r.j_call_heavy)
            vgl, jgl = gene_of(r.v_call_light), gene_of(r.j_call_light)
            clono = (vgh, jgh, c3h, c3l)
            if clono in seen_clonotypes:
                continue
            seen_clonotypes.add(clono)
            rows.append((h, light_s, study, vgh, jgh, vgl, jgl))
            kept += 1
    return raw, kept


# --- 4. held-out protection -------------------------------------------------
def load_heldout() -> tuple[set, set, list]:
    """Return (heavy_exact_set, light_exact_set, heavy_list) over the union of held-out sources."""
    heavy, light = set(), set()
    for path, vh_col, vl_col in HELDOUT_SOURCES:
        if not path.exists():
            print(f"  [warn] held-out source missing: {path}", flush=True)
            continue
        df = pd.read_csv(path)
        for col, dst in ((vh_col, heavy), (vl_col, light)):
            if col not in df.columns:
                print(f"  [warn] {path.name} lacks column {col}", flush=True)
                continue
            for s in df[col].dropna().astype(str).str.strip().str.upper():
                if s and not (set(s) - AA):
                    dst.add(s)
    return heavy, light, sorted(heavy)


def drop_heldout(df: pd.DataFrame, heavy_set, light_set, heavy_list) -> tuple[pd.DataFrame, dict]:
    from rapidfuzz import fuzz, process

    n0 = len(df)
    exact = df.heavy.isin(heavy_set) | df.light.isin(light_set)
    df = df[~exact].reset_index(drop=True)
    n_exact = n0 - len(df)

    # >=95% heavy identity to any held-out VH (rapidfuzz cdist, C++/multithreaded, cutoff-pruned).
    near_mask = np.zeros(len(df), dtype=bool)
    if heavy_list:
        q = df.heavy.tolist()
        block = 5000
        for s in range(0, len(q), block):
            sub = q[s:s + block]
            scores = process.cdist(
                sub, heavy_list, scorer=fuzz.ratio, score_cutoff=IDENTITY_DROP, workers=-1
            )
            near_mask[s:s + len(sub)] = (scores >= IDENTITY_DROP).any(axis=1)
    df = df[~near_mask].reset_index(drop=True)
    n_near = int(near_mask.sum())
    return df, {"exact_drop": int(n_exact), "near_identity_drop": n_near}


# --- main -------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    default_cache = Path(__import__("os").environ.get("ABDEV_OAS_RAW", Path.home() / "oas_raw"))
    ap.add_argument("--cache", type=Path, default=default_cache,
                    help="raw .csv.gz download cache (keep OUT of Drive)")
    ap.add_argument("--skip-download", action="store_true",
                    help="use only files already in the cache")
    ap.add_argument("--limit-files", type=int, default=0,
                    help="process only the first N files (debug)")
    args = ap.parse_args()

    cache = args.cache
    cache.mkdir(parents=True, exist_ok=True)
    print(f"cache: {cache}", flush=True)

    urls = parse_urls(BULK_SH)
    print(f"[1/6] {len(urls)} paired files listed; downloading missing -> cache", flush=True)
    paths = download_all(urls, cache, args.skip_download)
    present = [p for p in paths if p.exists() and p.stat().st_size > 0]
    if args.limit_files:
        present = present[: args.limit_files]
    print(f"      {len(present)}/{len(paths)} files present on disk", flush=True)

    print("[2/6] filtering to human + productive/complete; [3/6] clonotype dedup (streaming)", flush=True)
    seen: set = set()
    rows: list = []
    raw_total = 0
    n_human_files = 0
    study_counts: dict[str, int] = {}
    for i, p in enumerate(present, 1):
        sp = file_species(p)
        if sp is None or sp.lower() != "human":
            continue
        n_human_files += 1
        raw, kept = process_file(p, seen, rows)
        raw_total += raw
        study_counts[p.parent.name] = study_counts.get(p.parent.name, 0) + kept
        if i % 25 == 0 or i == len(present):
            print(f"      file {i}/{len(present)} | human files {n_human_files} | "
                  f"unique clonotypes kept {len(rows):,}", flush=True)

    df = pd.DataFrame(rows, columns=["heavy", "light", "study", "v_gene_h", "j_gene_h",
                                     "v_gene_l", "j_gene_l"])
    n_after_clono = len(df)
    print(f"      raw human paired rows scanned: {raw_total:,}", flush=True)
    print(f"      unique clonotypes: {n_after_clono:,}", flush=True)

    print("[4/6] held-out protection (exact + >=95% heavy identity)", flush=True)
    heavy_set, light_set, heavy_list = load_heldout()
    print(f"      held-out VH={len(heavy_set):,} VL={len(light_set):,}", flush=True)
    df, drop_stats = drop_heldout(df, heavy_set, light_set, heavy_list)
    n_after_heldout = len(df)
    print(f"      dropped exact={drop_stats['exact_drop']:,} "
          f"near={drop_stats['near_identity_drop']:,} | remaining {n_after_heldout:,}", flush=True)

    if n_after_heldout < TARGET_N:
        raise SystemExit(
            f"ERROR: only {n_after_heldout:,} sequences survive filters (< {TARGET_N:,}). "
            "Confirm all files downloaded, or revisit the redundancy/identity thresholds."
        )

    print(f"[5/6] random sample exactly {TARGET_N:,} (seed={SEED})", flush=True)
    rng = np.random.default_rng(SEED)
    idx = np.sort(rng.choice(n_after_heldout, size=TARGET_N, replace=False))
    sample = df.iloc[idx].reset_index(drop=True)
    sample.insert(0, "id", [f"oas_{i:06d}" for i in range(TARGET_N)])
    sample = sample[["id", "heavy", "light", "study", "v_gene_h", "j_gene_h", "v_gene_l", "j_gene_l"]]

    print(f"[6/6] write {OUT_PARQUET}", flush=True)
    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(OUT_PARQUET, index=False)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha(),
        "script": "scripts/build_oas_subset.py",
        "seed": SEED,
        "target_n": TARGET_N,
        "params": {
            "identity_drop_pct": IDENTITY_DROP,
            "min_len": MIN_LEN, "max_len": MAX_LEN,
            "clonotype_key": ["v_gene_h", "j_gene_h", "cdr3_aa_h", "cdr3_aa_l"],
            "species": "human",
        },
        "counts": {
            "files_listed": len(urls),
            "files_present": len(present),
            "files_human": n_human_files,
            "raw_human_rows_scanned": raw_total,
            "after_clonotype_dedup": n_after_clono,
            "heldout_exact_drop": drop_stats["exact_drop"],
            "heldout_near_drop": drop_stats["near_identity_drop"],
            "after_heldout": n_after_heldout,
            "final": int(len(sample)),
        },
        "heldout_sources": [str(p.relative_to(REPO_ROOT)) for p, _, _ in HELDOUT_SOURCES],
        "study_kept_counts": dict(sorted(study_counts.items())),
        "output": str(OUT_PARQUET.relative_to(REPO_ROOT)),
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2))
    print(f"done. {len(sample):,} sequences -> {OUT_PARQUET}", flush=True)
    print(f"manifest -> {OUT_MANIFEST}", flush=True)


if __name__ == "__main__":
    main()
