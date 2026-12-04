"""Oracle-guided sampling for the hybrid DFM backbone.

Extracted verbatim from notebook 70, Cell 9, which writes this file to Drive at run
time. Attach it with:  HybridDFM.generate_guided = exp_samplers.generate_guided

Blue (soft reweighting) and purple (deterministic selection) differ in exactly one
branch of this function, so the guidance-strength axis cannot drift between modes.
"""
import numpy as np
import torch
from abdev.scorers.base import AntibodySeq


def generate_guided(self, lead, n=16, scorer=None, mode=None, lam=30.0, topm=4,
                    guide_budget=None, min_guide_t=0.0, guide_every=1,
                    redesign=("H1","H2","H3","L1","L2","L3"), ref_policy="lead",
                    n_steps=200, temperature=1.0, seed=None, score_chunk=200):
    # Oracle-guided lead optimisation.
    #   mode=None     -> unguided (scorer never called during generation)
    #   mode='temper' -> reweight the position's distribution by exp(lam*(s-s_bar)), then SAMPLE
    #   mode='argmax' -> collapse the distribution onto the top-scoring candidate (lam = inf)
    # Both guided modes enumerate the SAME candidate set: the top-`topm` residues at ONE
    # position, so any difference between them is attributable to the decision rule alone.
    # Cost: n * (guided events) * topm scorer calls. Only sequences actually handed to
    # scorer.score() are counted.
    dev, V, MASK_ID, SEP_ID = self.device, self.V, self.MASK_ID, self.SEP_ID
    AA_IDS = self.AA_IDS
    code_of = {"1": 1, "2": 2, "3": 3}
    if seed is not None:
        torch.manual_seed(seed); np.random.seed(seed)
    self.model.eval()

    hcodes = {code_of[c[1]] for c in redesign if c[0] == "H"}
    lcodes = {code_of[c[1]] for c in redesign if c[0] == "L"}
    h_ids,h_ref,h_regs,h_red,h_algn = self._chain_state(
        lead["h"], lead["h_reg"], lead.get("h_germ"), hcodes, ref_policy, 0)
    l_ids,l_ref,l_regs,l_red,l_algn = self._chain_state(
        lead["l"], lead["l_reg"], lead.get("l_germ"), lcodes, ref_policy, 0)
    row_ids = h_ids + [SEP_ID] + l_ids
    row_ref = h_ref + [SEP_ID] + l_ref
    row_red = h_red + [False]  + l_red
    L_len = len(row_ids)
    n_redesign = int(sum(row_red))
    assert n_redesign > 0, "no redesignable positions"

    ids   = torch.tensor(row_ids, device=dev).unsqueeze(0).repeat(n, 1).clone()
    refv  = torch.tensor(row_ref, device=dev).unsqueeze(0).repeat(n, 1)
    redes = torch.tensor(row_red, device=dev).unsqueeze(0).repeat(n, 1)
    attn  = torch.ones(n, L_len, dtype=torch.long, device=dev)
    ids = torch.where(redes, refv, ids)      # undecided positions show the absorbing state
    pending = redes.clone()

    disallowed = torch.ones(V, dtype=torch.bool, device=dev)
    disallowed[AA_IDS.to(dev)] = False
    ts = torch.linspace(0, 1, n_steps + 1, device=dev)

    cap = guide_budget if guide_budget is not None else 10**9
    budget_used = np.zeros(n, dtype=int)
    n_scorer_calls = 0
    guided_rounds = 0
    commit_sizes = []

    def score_rows(rows):
        seqs = []
        for row in rows:
            hs, ls = self.decode(row.tolist())
            seqs.append(AntibodySeq(hs, ls))
        out = []
        for i in range(0, len(seqs), score_chunk):
            out += list(np.asarray(scorer.score(seqs[i:i + score_chunk]), dtype=float))
        return np.asarray(out, dtype=float)

    with torch.no_grad():
        for k in range(n_steps):
            if not pending.any():
                break
            t, t_next = float(ts[k]), float(ts[k + 1])
            logits = self.model(input_ids=ids, attention_mask=attn,
                                noise=pending.long()).logits.float()
            logits = logits / max(temperature, 1e-6)
            logits[:, :, disallowed] = float("-inf")
            probs = torch.softmax(logits, -1)

            p_unmask = min((t_next - t) / max(1.0 - t, 1e-9), 1.0)   # Eq. 5, dt/(1-t)
            do = pending & (torch.rand(n, L_len, device=dev) < p_unmask)
            if not do.any():
                continue

            guide_now = (scorer is not None and mode is not None
                         and t >= min_guide_t and k % guide_every == 0)
            if guide_now:
                cand_rows, cand_meta = [], []
                rem = pending & ~do                      # still undecided AFTER this commit
                argmax_fill = probs.argmax(-1)
                for r in range(n):
                    if budget_used[r] >= cap:
                        continue
                    dpos = torch.nonzero(do[r]).flatten()
                    if dpos.numel() == 0:
                        continue
                    commit_sizes.append(int(dpos.numel()))
                    # guidance target: the least-certain committing position (max entropy).
                    # NOTE this selects WHICH position to steer; it is not a decoding order.
                    # (Zhao et al. use MIN entropy to choose the decoding order -- different job.)
                    if dpos.numel() > 1:
                        ent_r = -(probs[r] * probs[r].clamp_min(1e-12).log()).sum(-1)
                        p = int(dpos[torch.argmax(ent_r[dpos])])
                    else:
                        p = int(dpos[0])
                    # x_hat_1: fill every still-undecided position with the model's best guess,
                    # so the sequence-level scorer reads a COMPLETE antibody. Scaffolding only --
                    # discarded right after scoring; those positions stay undecided.
                    xhat = torch.where(rem[r], argmax_fill[r], ids[r])
                    for aid in probs[r, p].topk(topm).indices.tolist():
                        trial = xhat.clone(); trial[p] = aid
                        cand_rows.append(trial); cand_meta.append((r, p, aid))

                if cand_rows:
                    sv = score_rows(cand_rows)
                    n_scorer_calls += len(cand_rows)
                    guided_rounds += 1
                    by_rp = {}
                    for (r, p, aid), s in zip(cand_meta, sv):
                        by_rp.setdefault((r, p), []).append((aid, float(s)))
                    for (r, p), lst in by_rp.items():
                        s_arr = np.array([x[1] for x in lst], dtype=float)
                        # ---- THE ONLY LINE THAT DIFFERS BETWEEN BLUE AND PURPLE ----
                        if mode == "temper":
                            w = np.exp(np.clip(lam * (s_arr - s_arr.mean()), -20, 20))
                            for (aid, _), wi in zip(lst, w):
                                probs[r, p, aid] = probs[r, p, aid] * float(wi)
                            probs[r, p] = probs[r, p] / probs[r, p].sum().clamp_min(1e-30)
                        elif mode == "argmax":
                            best_aid = lst[int(np.argmax(s_arr))][0]
                            probs[r, p] = 0.0
                            probs[r, p, best_aid] = 1.0
                        else:
                            raise ValueError(f"unknown mode {mode!r}")
                        # ------------------------------------------------------------
                        budget_used[r] += 1

            draws = torch.distributions.Categorical(probs=probs).sample()
            ids = torch.where(do, draws, ids)
            pending = pending & ~do

        if pending.any():        # stragglers at t=1 commit UNGUIDED
            logits = self.model(input_ids=ids, attention_mask=attn,
                                noise=pending.long()).logits.float()
            logits[:, :, disallowed] = float("-inf")
            draws = torch.distributions.Categorical(probs=torch.softmax(logits, -1)).sample()
            ids = torch.where(pending, draws, ids)

    out = []
    lh, ll = lead["h"], lead["l"]
    for r in range(n):
        hs, ls = self.decode(ids[r].tolist())
        out.append(dict(heavy=hs, light=ls,
                        edits_total=sum(a != b for a, b in zip(hs, lh)) + abs(len(hs) - len(lh))
                                  + sum(a != b for a, b in zip(ls, ll)) + abs(len(ls) - len(ll))))
    cov = float(np.mean(budget_used)) / max(n_redesign, 1)
    return out, dict(scorer_calls=n_scorer_calls, guided_rounds=guided_rounds,
                     n_redesignable=n_redesign, budget_used=budget_used.tolist(),
                     coverage=cov,
                     frac_single_position=(float(np.mean([c == 1 for c in commit_sizes]))
                                           if commit_sizes else None))
