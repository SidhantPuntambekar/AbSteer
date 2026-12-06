"""L0 HIC developability scorer: frozen ESM-2 embeddings + Ridge fit on GDPa1.

THE SIGN CONVENTION (read this before touching anything):
  * HIC retention time (`hic_rt`): HIGHER = more hydrophobic = WORSE developability.
  * The oracle predicts RAW hic_rt, so its raw output is on a "higher = worse" scale.
  * `abdev.scorers.base.Scorer` promises "higher score = MORE developable".
  * Therefore `score()` returns NEGATIVE predicted HIC, while `predict_hic()` returns the raw
    value for evaluation (so Spearman rho stays positive and comparable to results/hic_results.csv).

  Evidence this is the right direction (results/hic_results.csv): SSH2-direct, a documented
  hydrophobic-interaction RISK score, correlates POSITIVELY (rho=+0.17) with hic_rt. Under Eq. 8's
  exp(lambda*s), an un-negated score would optimize TOWARD aggregation. The regression test in
  tests/test_scorer_sign.py guards against a silent flip.

  If your teammate confirms hic_results.csv rho was computed on some already-negated scale, flip
  LOWER_IS_BETTER_RAW to False and the test will tell you immediately.

EMBEDDING CONTRACT: must match oracle/scripts/embed_sequences.py EXACTLY, or the
fitted Ridge is invalid.
  * ESM-2, per chain separately, LAST hidden state.
  * pool='cls' -> position-0 vector ; pool='mean' -> mask-aware mean excluding <cls>/<eos>/pad.
  * per-antibody feature = concat(H_emb, L_emb).
  * embeddings are stored/fit as float16 then upcast to float32 -> we replicate that round-trip.
"""
from __future__ import annotations

import numpy as np

from abdev.scorers.base import AntibodySeq, Scorer

LOWER_IS_BETTER_RAW = True   # hic_rt: higher = worse. See module docstring.
ESM2_650M = "facebook/esm2_t33_650M_UR50D"


class _ESM2Embedder:
    """Live ESM-2 embedder, byte-for-byte matching oracle/scripts/embed_sequences.py."""

    def __init__(self, model_id=ESM2_650M, device=None, batch=16):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(self.device).eval()
        self.batch = batch

    def embed_chain(self, seqs, pool):
        torch = self.torch
        outs = []
        for s in range(0, len(seqs), self.batch):
            batch = seqs[s:s + self.batch]
            enc = self.tok(batch, padding=True, return_tensors="pt",
                           return_special_tokens_mask=True)
            special = enc.pop("special_tokens_mask")
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.no_grad():
                h = self.model(**enc).last_hidden_state
            hc = h.float().cpu()
            if pool == "cls":
                vec = hc[:, 0]
            else:  # mask-aware mean, excluding special tokens
                valid = (enc["attention_mask"].cpu() * (1 - special)).unsqueeze(-1).float()
                vec = (hc * valid).sum(1) / valid.sum(1).clamp(min=1.0)
            # replicate the fp16 storage round-trip that the Ridge was fit under
            outs.append(vec.numpy().astype(np.float16).astype(np.float32))
        return np.concatenate(outs)

    def features(self, heavy, light, pool):
        h = self.embed_chain(list(heavy), pool)
        l = self.embed_chain(list(light), pool)
        return np.hstack([h, l])


class HICOracleScorer(Scorer):
    """Fit once on GDPa1, then score any (heavy, light) pair. Higher score = more developable."""

    name = "L0:hic-goldridge-esm2650m-cls"
    inline = True
    lower_is_better_raw = LOWER_IS_BETTER_RAW

    def __init__(self, ridge, embedder, pool="cls", standardize_note=""):
        self._ridge = ridge          # a fitted sklearn estimator (Pipeline or Ridge)
        self._emb = embedder
        self.pool = pool
        self.standardize_note = standardize_note

    # ---- construction -----------------------------------------------------------------------
    @classmethod
    def fit_from_cached(cls, X_tr, y_tr, embedder, pool="cls", alpha=1.0, standardize=True):
        """Fit on precomputed GDPa1 features X_tr (matching pool) and raw hic labels y_tr."""
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        ridge = (make_pipeline(StandardScaler(), Ridge(alpha=alpha))
                 if standardize else Ridge(alpha=alpha))
        ridge.fit(X_tr, y_tr)
        return cls(ridge, embedder, pool=pool,
                   standardize_note=f"alpha={alpha} standardize={standardize}")

    @classmethod
    def load(cls, path, embedder):
        """Load a pickled dict written by `save`."""
        import pickle
        with open(path, "rb") as fh:
            d = pickle.load(fh)
        assert d.get("lower_is_better_raw", True) == LOWER_IS_BETTER_RAW, \
            "saved oracle sign convention disagrees with this module -- investigate before use"
        return cls(d["ridge"], embedder, pool=d.get("pool", "cls"))

    def save(self, path):
        import pickle
        with open(path, "wb") as fh:
            pickle.dump(dict(ridge=self._ridge, pool=self.pool, target="hic_rt",
                             lower_is_better_raw=LOWER_IS_BETTER_RAW, backbone=ESM2_650M), fh)

    # ---- prediction -------------------------------------------------------------------------
    def predict_hic(self, seqs: list[AntibodySeq]) -> np.ndarray:
        """RAW predicted hic_rt (higher = worse). Use this for evaluation / Spearman."""
        X = self._emb.features([s.heavy for s in seqs], [s.light for s in seqs], self.pool)
        return np.asarray(self._ridge.predict(X), dtype=float)

    def score(self, seqs: list[AntibodySeq]) -> np.ndarray:
        """Developability score (higher = better), for Eq. 8 guidance. Negated raw HIC."""
        raw = self.predict_hic(seqs)
        return -raw if LOWER_IS_BETTER_RAW else raw
