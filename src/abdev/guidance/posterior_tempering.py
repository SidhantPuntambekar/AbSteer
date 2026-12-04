"""Posterior tempering -- the core guidance mechanism (GOALS.md sec.5, working-doc Eq. 8).

    p_tilde(x_1 | x_t, t)  ~  f_theta(x_1 | x_t, t) * exp(lambda * s(x_1))          (Eq. 8)

Properties vs SVDD (working-doc sec.4.2):
  * no differentiability needed -- s is any black-box Scorer;
  * no look-ahead sampling -- a small constant number of scorer calls per step, not M full rollouts;
  * lambda tunes guidance strength.

TRACTABILITY. s(x_1) scores a WHOLE antibody, so scoring every (position, residue) substitution
with ESM-2 650M every step (~positions*20 forwards/step) is infeasible. We use the predicted-x1
approach instead:

  mode='xhat1_batch' (DEFAULT): each step, form the model's predicted clean completion x_hat1 per
    row (argmax of the current posterior), score those n completions (ONE scorer batch of size n),
    center the scores within the batch, and sharpen each redesignable position's marginal by a
    per-row power exp(lambda * centered_score). Cost = n scorer calls/step, INDEPENDENT of length.
    x_hat1 is a valid antibody (germline/reference source), so an off-the-shelf scorer reads it
    in-distribution -- the property the hybrid source buys us. This is the headline mechanism.

  mode='per_position_topk' (ABLATION): re-score only the top-k highest-entropy positions with
    their top-m candidate residues. Cost = n*k*m scorer calls/step; more targeted, more expensive.

Both are black-box and keep the scorer OUTSIDE the model, so any abdev Scorer is swappable.
"""
from __future__ import annotations

import numpy as np
import torch

from abdev.scorers.base import AntibodySeq, Scorer


def make_guidance(dfm, scorer: Scorer, lam: float, mode="xhat1_batch",
                  topk_positions=8, topm_residues=4):
    """Return `guidance_fn(probs, ids, t)` for HybridDFM.generate_lead_designs.

    dfm    : HybridDFM instance (AA_IDS, SEP_ID, decode).
    scorer : any abdev Scorer (higher = more developable).
    lam    : guidance strength. lam == 0 returns a no-op (unguided baselines share this path).
    mode   : 'xhat1_batch' (default, constant cost/step) | 'per_position_topk' (ablation).
    """
    if lam == 0:
        return lambda probs, ids, t: probs

    SEP_ID = dfm.SEP_ID

    def _argmax_completion(probs_row, ids_row):
        pred = probs_row.argmax(-1)
        merged = torch.where(ids_row != SEP_ID, pred, ids_row)
        return dfm.decode(merged.tolist())

    def guidance_fn(probs, ids, t):
        n, L, V = probs.shape

        if mode == "xhat1_batch":
            comps = [_argmax_completion(probs[r], ids[r]) for r in range(n)]
            s = np.asarray(scorer.score([AntibodySeq(h, l) for h, l in comps]), dtype=float)  # n calls
            s = s - s.mean()                              # center within batch
            bias = np.exp(np.clip(lam * s, -20, 20))      # per-row power (sharpen good completions)
            new_probs = probs.clone()
            for r in range(n):
                pos = torch.nonzero(ids[r] != SEP_ID).flatten()
                if pos.numel() == 0:
                    continue
                #p = new_probs[r, pos].clamp_min(1e-12).pow(float(bias[r]))
                #new_probs[r, pos] = p / p.sum(-1, keepdim=True)
                safe_bias = float(np.clip(bias[r], 1e-3, 1e3))   # bound the sharpening exponent itself
                p = new_probs[r, pos].clamp_min(1e-8).pow(safe_bias).clamp_min(1e-30)
                denom = p.sum(-1, keepdim=True).clamp_min(1e-30)
                new_probs[r, pos] = p / denom
            return new_probs

        elif mode == "per_position_topk":
            new_probs = probs.clone()
            for r in range(n):
                elig = torch.nonzero(ids[r] != SEP_ID).flatten()
                if elig.numel() == 0:
                    continue
                ent = -(probs[r] * probs[r].clamp_min(1e-12).log()).sum(-1)
                pos = elig[torch.argsort(ent[elig], descending=True)[:topk_positions]]
                base_h, base_l = dfm.decode(ids[r].tolist())
                base = float(scorer.score([AntibodySeq(base_h, base_l)])[0])
                cand, idx = [], []
                for p in pos.tolist():
                    for aid in probs[r, p].topk(topm_residues).indices.tolist():
                        trial = ids[r].clone(); trial[p] = aid
                        h, l = dfm.decode(trial.tolist())
                        cand.append(AntibodySeq(h, l)); idx.append((p, aid))
                if not cand:
                    continue
                deltas = scorer.score(cand) - base
                for (p, aid), d in zip(idx, deltas):
                    new_probs[r, p, aid] = probs[r, p, aid] * float(np.exp(np.clip(lam * d, -20, 20)))
                for p in pos.tolist():
                    new_probs[r, p] = new_probs[r, p] / new_probs[r, p].sum().clamp_min(1e-12)
            return new_probs

        else:
            raise ValueError(f"unknown guidance mode {mode!r}")

    return guidance_fn
