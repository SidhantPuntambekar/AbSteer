"""Embed antibody VH/VL with ESM-2 / AbLang2 into checkpointed shards.

Output (gitignored, shared via Drive):
  data/embeddings/{backbone}/{dataset}/shard_{i:04d}.parquet
  columns = [id, chain, pool, emb]      emb = list[float16]   (one row per id x chain x pool)

Backbones (each an independent, resumable pass):
  esm2-8m    facebook/esm2_t6_8M_UR50D     320-d   benchmark anchor (do first; trivial)
  esm2-650m  facebook/esm2_t33_650M_UR50D  1280-d  primary
  ablang2    ablang2-paired                        antibody ablation (native paired API)

Datasets:  gdpa1, gdpa3 (small; all backbones first), then oas (the long run).

Scheme:
  ESM-2 : embed VH and VL SEPARATELY. From the last hidden state, per chain store
          - mean : mask-aware mean (excludes <cls>/<eos>/padding)   chain in {H,L}, pool='mean'
          - cls  : the position-0 <cls> vector                       chain in {H,L}, pool='cls'
          (same dim; concat [vh,vl] and pool choice happen at use-time, not here).
  AbLang2: native paired seqcoding ('H|L')  -> chain='P', pool='mean'
           per-chain seqcoding               -> chain in {H,L}, pool='mean'
           (paired 'P' is AbLang2's intended antibody-level representation; per-chain given for
            ESM-parity ablation.)

Checkpointing: one parquet per shard of SHARD_SIZE ids; existing shards are skipped on restart;
progress logged as shard i/N. Safe to run concurrently / resume after a Colab disconnect.

Run (Colab GPU, Drive mounted at the repo path):
  pip install torch transformers ablang2 pyarrow pandas
  python scripts/embed_sequences.py --dataset gdpa1 gdpa3 --backbone esm2-8m esm2-650m ablang2
  python scripts/embed_sequences.py --dataset oas --backbone esm2-8m ablang2 esm2-650m
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from abdev.config import (  # noqa: E402
    DATA_DIR, ESM2_8M, ESM2_650M, GDPA1_CSV, GDPA3_CSV,
)

SHARD_SIZE = 1000
ESM_BATCH = 32  # sequences per forward pass within a shard
EMB_DIR = DATA_DIR / "embeddings"
OAS_PARQUET = DATA_DIR / "oas" / "oas_paired_human_100k.parquet"

ESM_IDS = {"esm2-8m": ESM2_8M, "esm2-650m": ESM2_650M}
BACKBONES = ["esm2-8m", "esm2-650m", "ablang2"]
DATASETS = ["gdpa1", "gdpa3", "oas"]


def device_str() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# --- data: normalized [id, vh, vl], no target filtering (embed every sequence) ---------------
def load_dataset(name: str) -> pd.DataFrame:
    if name == "gdpa1":
        df = pd.read_csv(GDPA1_CSV)
        out = pd.DataFrame({"id": df["antibody_id"].astype(str),
                            "vh": df["vh_protein_sequence"], "vl": df["vl_protein_sequence"]})
    elif name == "gdpa3":
        df = pd.read_csv(GDPA3_CSV)
        out = pd.DataFrame({"id": df["antibody_id"].astype(str),
                            "vh": df["vh_protein_sequence"], "vl": df["vl_protein_sequence"]})
    elif name == "oas":
        df = pd.read_parquet(OAS_PARQUET)
        out = pd.DataFrame({"id": df["id"].astype(str), "vh": df["heavy"], "vl": df["light"]})
    else:
        raise ValueError(name)
    out["vh"] = out["vh"].astype(str).str.strip().str.upper()
    out["vl"] = out["vl"].astype(str).str.strip().str.upper()
    return out[(out.vh.str.len() > 0) & (out.vl.str.len() > 0)].reset_index(drop=True)


# --- ESM-2 ----------------------------------------------------------------------------------
class ESMEmbedder:
    def __init__(self, model_id: str, device: str):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(device).eval()

    def embed(self, seqs: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Return (mean, cls), each (N, D) float16, over the LAST hidden state."""
        torch = self.torch
        means, clss = [], []
        for s in range(0, len(seqs), ESM_BATCH):
            batch = seqs[s:s + ESM_BATCH]
            enc = self.tok(batch, padding=True, return_tensors="pt",
                           return_special_tokens_mask=True)
            special = enc.pop("special_tokens_mask")
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.no_grad():
                h = self.model(**enc).last_hidden_state  # (B,L,D)
            valid = (enc["attention_mask"].cpu() * (1 - special)).unsqueeze(-1).float()  # (B,L,1)
            hc = h.float().cpu()
            mean = (hc * valid).sum(1) / valid.sum(1).clamp(min=1.0)
            cls = hc[:, 0]
            means.append(mean.numpy().astype(np.float16))
            clss.append(cls.numpy().astype(np.float16))
        return np.concatenate(means), np.concatenate(clss)


def esm_shard_rows(emb: ESMEmbedder, sub: pd.DataFrame) -> list[dict]:
    rows: list[dict] = []
    for chain, col in (("H", "vh"), ("L", "vl")):
        mean, cls = emb.embed(sub[col].tolist())
        for i, rid in enumerate(sub["id"].tolist()):
            rows.append({"id": rid, "chain": chain, "pool": "mean", "emb": mean[i]})
            rows.append({"id": rid, "chain": chain, "pool": "cls", "emb": cls[i]})
    return rows


# --- AbLang2 --------------------------------------------------------------------------------
class AbLangEmbedder:
    def __init__(self, device: str):
        import ablang2
        self.model = ablang2.pretrained(model_to_use="ablang2-paired", random_init=False,
                                        device=device)

    def _seqcoding(self, pairs: list[list[str]]) -> np.ndarray:
        chunks = []
        for s in range(0, len(pairs), ESM_BATCH):
            out = self.model(pairs[s:s + ESM_BATCH], mode="seqcoding")
            chunks.append(np.asarray(out, dtype=np.float16))
        return np.concatenate(chunks)

    def shard_rows(self, sub: pd.DataFrame) -> list[dict]:
        ids = sub["id"].tolist()
        vh, vl = sub["vh"].tolist(), sub["vl"].tolist()
        paired = self._seqcoding([[h, l] for h, l in zip(vh, vl)])   # native paired
        heavy = self._seqcoding([[h, ""] for h in vh])               # heavy-only
        light = self._seqcoding([["", l] for l in vl])               # light-only
        rows: list[dict] = []
        for i, rid in enumerate(ids):
            rows.append({"id": rid, "chain": "P", "pool": "mean", "emb": paired[i]})
            rows.append({"id": rid, "chain": "H", "pool": "mean", "emb": heavy[i]})
            rows.append({"id": rid, "chain": "L", "pool": "mean", "emb": light[i]})
        return rows


# --- driver ---------------------------------------------------------------------------------
def run(backbone: str, dataset: str, device: str) -> None:
    df = load_dataset(dataset)
    n = len(df)
    n_shards = math.ceil(n / SHARD_SIZE)
    out_dir = EMB_DIR / backbone / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{backbone} / {dataset}] {n} seqs -> {n_shards} shards in {out_dir}", flush=True)

    embedder = None  # lazy: only load the model if a shard actually needs computing
    for i in range(n_shards):
        out_path = out_dir / f"shard_{i:04d}.parquet"
        if out_path.exists():
            print(f"  shard {i+1}/{n_shards} exists, skip", flush=True)
            continue
        if embedder is None:
            embedder = (AbLangEmbedder(device) if backbone == "ablang2"
                        else ESMEmbedder(ESM_IDS[backbone], device))
        sub = df.iloc[i * SHARD_SIZE:(i + 1) * SHARD_SIZE].reset_index(drop=True)
        rows = (embedder.shard_rows(sub) if backbone == "ablang2"
                else esm_shard_rows(embedder, sub))
        out = pd.DataFrame(rows)
        out["emb"] = out["emb"].map(lambda a: np.asarray(a, dtype=np.float16))
        tmp = out_path.with_suffix(".parquet.part")
        out.to_parquet(tmp, index=False)
        tmp.replace(out_path)
        print(f"  shard {i+1}/{n_shards} written ({len(out)} rows)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", nargs="+", default=DATASETS, choices=DATASETS)
    ap.add_argument("--backbone", nargs="+", default=BACKBONES, choices=BACKBONES)
    ap.add_argument("--device", default=None, help="cuda|mps|cpu (default: auto)")
    args = ap.parse_args()
    device = args.device or device_str()
    print(f"device: {device}", flush=True)
    for backbone in args.backbone:
        for dataset in args.dataset:
            run(backbone, dataset, device)


if __name__ == "__main__":
    main()
