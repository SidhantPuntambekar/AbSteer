"""Hybrid reference-conditioned Discrete Flow Matching backbone for antibody lead optimization.

This module is the importable, side-effect-free home for the generative model that was developed
in `dfm_hybrid_antibody_lead_optimization.ipynb` (v2). It is referenced by GOALS.md sec.10 as
`src/abdev/backbone/` ("EvoDiff adapter, germline-absorbing source, CTMC sampler").

WHY A CLASS. The notebook used module-level globals (V, SEP_ID, MASK_ID, AA_IDS, AA2ID, ID2CH,
NEVER_MASK, cfg, DEVICE) that the sampler and the guidance hook both read. Importing that as a
module would run EvoDiff loads and Drive mounts on import. Here every one of those globals is an
attribute on `HybridDFM`, so the module imports cleanly and the guidance code can read `dfm.V`,
`dfm.AA_IDS`, etc. from a single object.

WHAT IT IMPLEMENTS (working-doc equations; see EQUATIONS_TO_CODE section of the README):
  * Eq. 4  hybrid, maturation-conditioned corruption   -> HybridDFMCollator
  * Eq. 5  conditional rate / unmask probability         -> HybridDFM.generate_lead_designs (dt/(1-t))
  * Eq. 6  denoiser posterior                            -> softmax over AA-restricted logits
  * Eq. 7  weighted cross-entropy                        -> dfm_loss
  * Eq. 8  posterior tempering hook                      -> generate_lead_designs(guidance_fn=...)
  * sec.3.4 germline-absorbing source (hybrid)           -> HybridDFMCollator.build_reference

DEPENDS ON (import-time): torch, numpy, evodiff. Nothing else.
DOES NOT: mount Drive, read config files, or touch the filesystem on import.
"""
from __future__ import annotations

import inspect
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CANONICAL_AA = "ACDEFGHIKLMNPQRSTVWY"


# ---------------------------------------------------------------------------------------------
# noise-indicator embedding + adapter (verbatim behaviour from the notebook, as classes)
# ---------------------------------------------------------------------------------------------
class NoiseAwareEmbedding(nn.Module):
    """Wraps EvoDiff's token embedding and adds a per-position 'undecided' embedding.

    `_noise` is set by the adapter immediately before the forward pass and cleared after, so the
    signal reaches the embedding without altering any ByteNet forward signature. Zero-initialised
    so a warm-started model is an exact functional copy of the mask-absorbing baseline at step 0.
    """

    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base
        self.noise_emb = nn.Embedding(2, base.embedding_dim)
        nn.init.zeros_(self.noise_emb.weight)
        self._noise = None

    def forward(self, x):
        h = self.base(x)
        if self._noise is not None:
            h = h + self.noise_emb(self._noise)
        return h


class HybridAdapter(nn.Module):
    """Wraps EvoDiff's ByteNet forward to return an object with `.logits` and to carry the noise
    indicator. Auto-detects whether the underlying forward expects a timestep and/or input_mask.

    OA_DM is order-agnostic: EvoDiff's own sampler passes a placeholder timestep the checkpoint
    ignores, so we pass zeros. (RADD: an absorbing denoiser needs only analytical time-dependence,
    so no real timestep is required as long as pending positions are identifiable -- which the
    noise indicator guarantees.)
    """

    def __init__(self, evo: nn.Module, emb_mod: nn.Module | None, vocab_size: int):
        super().__init__()
        self.evo = evo
        self.emb_mod = emb_mod
        self.config = SimpleNamespace(vocab_size=vocab_size)
        p = inspect.signature(evo.forward).parameters
        pos = [n for n, q in p.items()
               if q.kind in (q.POSITIONAL_ONLY, q.POSITIONAL_OR_KEYWORD) and n != "self"]
        self._accepts_mask = "input_mask" in p
        self._has_timestep = len([n for n in pos[1:] if n != "input_mask"]) >= 1

    def forward(self, input_ids, attention_mask=None, noise=None):
        if self.emb_mod is not None:
            self.emb_mod._noise = noise
        try:
            B = input_ids.shape[0]
            ts = torch.zeros(B, dtype=torch.long, device=input_ids.device)
            args = [input_ids] + ([ts] if self._has_timestep else [])
            kw = {}
            if self._accepts_mask and attention_mask is not None:
                kw["input_mask"] = attention_mask.unsqueeze(-1).to(input_ids.device).float()
            try:
                out = self.evo(*args, **kw)
            except TypeError:
                out = self.evo(input_ids)
        finally:
            if self.emb_mod is not None:
                self.emb_mod._noise = None
        if isinstance(out, (tuple, list)):
            out = out[0]
        return SimpleNamespace(logits=(out.logits if hasattr(out, "logits") else out))


# ---------------------------------------------------------------------------------------------
# vocab surgery helpers (grow embedding + decoder head to add the "|" separator token)
# ---------------------------------------------------------------------------------------------
def _grow_embedding(mod, new_n):
    old = mod.weight.data; n, d = old.shape
    w = torch.empty(new_n, d, dtype=old.dtype, device=old.device)
    nn.init.normal_(w, 0.0, 0.02); w[:n] = old
    mod.weight = nn.Parameter(w); mod.num_embeddings = new_n


def _grow_linear(mod, new_n):
    old = mod.weight.data; n, d = old.shape
    w = torch.zeros(new_n, d, dtype=old.dtype, device=old.device); w[:n] = old
    mod.weight = nn.Parameter(w); mod.out_features = new_n
    if mod.bias is not None:
        b = torch.zeros(new_n, dtype=mod.bias.dtype, device=mod.bias.device)
        b[:n] = mod.bias.data; mod.bias = nn.Parameter(b)


def _grow_conv1d(mod, new_n):
    old = mod.weight.data; n = old.shape[0]
    w = torch.zeros((new_n,) + tuple(old.shape[1:]), dtype=old.dtype, device=old.device)
    w[:n] = old; mod.weight = nn.Parameter(w); mod.out_channels = new_n
    if mod.bias is not None:
        b = torch.zeros(new_n, dtype=mod.bias.dtype, device=mod.bias.device)
        b[:n] = mod.bias.data; mod.bias = nn.Parameter(b)


def _grow_vocab_head(model, old_V, new_V):
    grown = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Embedding) and mod.num_embeddings == old_V:
            _grow_embedding(mod, new_V); grown.append((name, "Embedding"))
        elif isinstance(mod, nn.Linear) and mod.out_features == old_V:
            _grow_linear(mod, new_V); grown.append((name, "Linear"))
        elif isinstance(mod, nn.Conv1d) and mod.out_channels == old_V:
            _grow_conv1d(mod, new_V); grown.append((name, "Conv1d"))
    return grown


# ---------------------------------------------------------------------------------------------
# main class
# ---------------------------------------------------------------------------------------------
class HybridDFM:
    """Owns the EvoDiff model, its resolved vocabulary, and the generation logic.

    Construct with `HybridDFM.from_pretrained(evo_model=..., device=...)` to build a fresh
    surgered adapter, then either train it (notebook drives that) or load weights via
    `load_state_dict`. `from_final_checkpoint(path)` does the full reload in the correct order.

    Key attributes after construction:
        model     : HybridAdapter (nn.Module) -- call model(input_ids=, attention_mask=, noise=)
        V         : vocab size after surgery (32 for OA_DM_38M + '|')
        MASK_ID, PAD_ID, SEP_ID : special token ids (introspected, not hard-coded)
        AA_IDS    : LongTensor[20], token id of each canonical AA in CANONICAL_AA order
        AA2ID     : dict char -> token id
        ID2CH     : dict token id -> char
        NEVER_MASK: {PAD_ID, SEP_ID}
    """

    def __init__(self, evo_model, evo_tok, device, sep_token="|", use_noise_indicator=True):
        self.device = device
        self.sep_token = sep_token
        self.use_noise_indicator = use_noise_indicator
        self.AA = list(CANONICAL_AA)
        self._resolve_vocab(evo_tok)
        self._surgery(evo_model, evo_tok)

    # ---- construction paths -----------------------------------------------------------------
    @classmethod
    def from_pretrained(cls, evo_model_name="OA_DM_38M", device=None, **kw):
        """Load an EvoDiff OA_DM model and build a surgered adapter around it."""
        from evodiff.pretrained import OA_DM_38M, OA_DM_640M
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        loader = {"OA_DM_38M": OA_DM_38M, "OA_DM_640M": OA_DM_640M}[evo_model_name]
        evo_model, _collater, evo_tok, _scheme = loader()
        evo_model = evo_model.to(device)
        return cls(evo_model, evo_tok, device, **kw)

    @classmethod
    def from_final_checkpoint(cls, path, evo_model_name="OA_DM_38M", device=None, **kw):
        """Reload a trained model saved by the notebook's save cell.

        RELOAD ORDER MATTERS: fresh EvoDiff -> vocab resolve -> surgery -> load_state_dict.
        Loading before surgery would shape-mismatch the grown embedding/decoder head.
        The saved state_dict is keyed under the adapter (keys start with 'evo.'), so it loads
        into `self.model`, not into the bare EvoDiff module.
        """
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(path, map_location="cpu")
        self = cls.from_pretrained(evo_model_name=evo_model_name, device=device, **kw)
        assert ck["vocab_size"] == self.V, f"checkpoint V={ck['vocab_size']} != built V={self.V}"
        assert ck["sep_id"] == self.SEP_ID and ck["mask_id"] == self.MASK_ID, \
            "token id mismatch -- EvoDiff alphabet may have changed between versions"
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        return self

    # ---- setup internals --------------------------------------------------------------------
    def _resolve_vocab(self, tok):
        """Introspect the EvoDiff tokenizer instead of hard-coding ids (they can shift across
        EvoDiff versions). Prints nothing; raises loudly if an assumption breaks."""
        def tok_id(ch):
            if hasattr(tok, "a_to_i") and ch in getattr(tok, "a_to_i"):
                return int(tok.a_to_i[ch])
            for call in (lambda: tok.tokenize([ch]), lambda: tok.tokenize(ch)):
                try:
                    arr = np.asarray(call()).reshape(-1)
                    if arr.size >= 1:
                        return int(arr[0])
                except Exception:
                    pass
            raise KeyError(f"cannot resolve token id for {ch!r}")

        def get_alphabet():
            for attr in ("alphabet", "all_aas"):
                a = getattr(tok, attr, None)
                if a is not None:
                    return list(a)
            if hasattr(tok, "a_to_i"):
                return [k for k, _ in sorted(tok.a_to_i.items(), key=lambda kv: kv[1])]
            raise RuntimeError("cannot read EvoDiff alphabet")

        self.MASK_ID = int(getattr(tok, "mask_id"))
        self.PAD_ID = int(getattr(tok, "pad_id"))
        self.AA_IDS = torch.tensor([tok_id(a) for a in self.AA], dtype=torch.long)
        self._alphabet = get_alphabet()
        self._V_tok = len(self._alphabet)
        assert self.MASK_ID != self.PAD_ID, "mask/pad collision"
        assert len(set(self.AA_IDS.tolist())) == 20, "canonical AA ids not unique"

    def _surgery(self, evo_model, evo_tok):
        alphabet = list(self._alphabet)
        if self.sep_token not in alphabet:
            self.SEP_ID = self._V_tok
            self.grown = _grow_vocab_head(evo_model, self._V_tok, self._V_tok + 1)
            alphabet = alphabet + [self.sep_token]
            self.V = self._V_tok + 1
            if hasattr(evo_tok, "a_to_i") and self.sep_token not in evo_tok.a_to_i:
                evo_tok.a_to_i[self.sep_token] = self.SEP_ID
        else:
            self.SEP_ID = alphabet.index(self.sep_token); self.grown = []; self.V = self._V_tok

        self.ALPHABET = alphabet
        self.ID2CH = {i: str(c) for i, c in enumerate(alphabet)}
        self.AA2ID = {a: int(self.AA_IDS[i]) for i, a in enumerate(self.AA)}
        self.NEVER_MASK = {self.PAD_ID, self.SEP_ID}

        # locate + wrap the token embedding
        tok_emb_name, tok_emb = None, None
        for name, mod in evo_model.named_modules():
            if isinstance(mod, nn.Embedding) and mod.num_embeddings == self.V:
                tok_emb_name, tok_emb = name, mod
                break
        assert tok_emb is not None, "could not locate EvoDiff's token embedding"
        self.token_embedding_module = tok_emb_name

        noise_mod = None
        if self.use_noise_indicator:
            parent = evo_model
            *path, leaf = tok_emb_name.split(".")
            for p in path:
                parent = getattr(parent, p)
            noise_mod = NoiseAwareEmbedding(tok_emb).to(self.device)
            setattr(parent, leaf, noise_mod)
        self.noise_emb_mod = noise_mod
        self.model = HybridAdapter(evo_model, noise_mod, self.V).to(self.device)

    # ---- reports (call from a notebook to eyeball the introspection) ------------------------
    def vocab_report(self):
        print("===== VOCAB REPORT =====")
        print("alphabet (%d): %s" % (self.V, "".join(str(c) for c in self.ALPHABET)))
        print("MASK_ID:", self.MASK_ID, "| PAD_ID:", self.PAD_ID, "| SEP_ID:", self.SEP_ID)
        print("AA_IDS :", self.AA_IDS.tolist(),
              "| canonical-at-0..19:", self.AA_IDS.tolist() == list(range(20)))
        print("grown modules:", self.grown, "| V:", self.V)

    def self_test(self):
        with torch.no_grad():
            x = torch.tensor([[0, 1, self.MASK_ID, self.SEP_ID, 2, 3]], device=self.device)
            n = torch.tensor([[1, 0, 1, 0, 1, 0]], device=self.device)
            o = self.model(input_ids=x, attention_mask=torch.ones_like(x), noise=n).logits
        assert o.shape[-1] == self.V, "decoder head width != vocab size"
        print("adapter OK | logits", tuple(o.shape))

    def warm_start(self, base_weights_path):
        """Init from the mask-absorbing baseline; remap <emb>.weight -> <emb>.base.weight."""
        import os
        if not os.path.exists(base_weights_path):
            print("cold start (no baseline at %s)" % base_weights_path); return
        ck = torch.load(base_weights_path, map_location="cpu")
        sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
        if self.use_noise_indicator:
            old = "evo." + self.token_embedding_module + ".weight"
            new = "evo." + self.token_embedding_module + ".base.weight"
            if old in sd:
                sd = dict(sd); sd[new] = sd.pop(old)
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        missing = [k for k in missing if "noise_emb" not in k]
        print("warm-started; unmatched (expect noise_emb only):",
              (missing + list(unexpected))[:8] or "none")

    # ---- save -------------------------------------------------------------------------------
    def save_final(self, path, extra=None):
        sd = {k: v.to(torch.float32).cpu() for k, v in self.model.state_dict().items()}
        payload = dict(state_dict=sd, vocab_size=self.V, sep_id=self.SEP_ID,
                       mask_id=self.MASK_ID, pad_id=self.PAD_ID,
                       alphabet=[str(c) for c in self.ALPHABET], aa_ids=self.AA_IDS.tolist(),
                       token_embedding_module=self.token_embedding_module)
        if extra:
            payload.update(extra)
        torch.save(payload, path + ".tmp")
        import os
        os.replace(path + ".tmp", path)

    # ---- token <-> string helpers -----------------------------------------------------------
    def decode(self, id_list):
        keep = set(int(x) for x in self.AA_IDS.tolist()) | {self.SEP_ID}
        s = "".join(self.ID2CH.get(int(i), "") for i in id_list if int(i) in keep)
        if self.sep_token in s:
            h, l = (s.split(self.sep_token, 1) + [""])[:2]
        else:
            h, l = s, ""
        return h, l

    # ---- the generator ----------------------------------------------------------------------
    def generate_lead_designs(self, lead, n=16, redesign=("H1", "H2", "H3", "L1", "L2", "L3"),
                              ref_policy="lead", h3_delta=0, l3_delta=0, n_steps=200,
                              temperature=1.0, eta=0.0, remask="entropy", guidance_fn=None,
                              max_edits=None, seed=None):
        """Lead optimization by CTMC generation. Framework frozen; selected CDRs redesigned.

        lead        : dict with keys h, l, h_reg, l_reg, h_germ, l_germ (see abdev.data leads).
        redesign    : subset of ('H1','H2','H3','L1','L2','L3').
        ref_policy  : 'lead' (revert to lead residue) | 'germline' (de-mature) | 'mutation_sites'.
        h3_delta    : resize CDR-H3 by this many residues (variable-length CDR search).
        eta         : corrector strength (Campbell et al. R_t^DB term). 0 = one-way flow (headline).
        guidance_fn : (probs[n,L,V], ids[n,L], t:float) -> reweighted probs. Eq. 8 posterior
                      tempering. None = unguided.
        max_edits   : post-hoc revert lowest-margin edits to the lead (edit budget).

        Returns list[dict] with heavy, light, edits_total and per-region edit counts.
        """
        dev, V, MASK_ID, SEP_ID = self.device, self.V, self.MASK_ID, self.SEP_ID
        AA_IDS = self.AA_IDS
        code_of = {"1": 1, "2": 2, "3": 3}
        if seed is not None:
            torch.manual_seed(seed); np.random.seed(seed)
        self.model.eval()

        hcodes = {code_of[c[1]] for c in redesign if c[0] == "H"}
        lcodes = {code_of[c[1]] for c in redesign if c[0] == "L"}
        h_ids, h_ref, h_regs, h_red, h_algn = self._chain_state(
            lead["h"], lead["h_reg"], lead.get("h_germ"), hcodes, ref_policy, h3_delta)
        l_ids, l_ref, l_regs, l_red, l_algn = self._chain_state(
            lead["l"], lead["l_reg"], lead.get("l_germ"), lcodes, ref_policy, l3_delta)

        row_ids = h_ids + [SEP_ID] + l_ids
        row_ref = h_ref + [SEP_ID] + l_ref
        row_red = h_red + [False] + l_red
        row_algn = h_algn + [False] + l_algn
        L = len(row_ids)
        n_open = sum(row_red)
        assert n_open > 0, (
            f"no redesignable positions for redesign={redesign}, policy={ref_policy}. "
            "A lightly-mutated lead under 'mutation_sites' can open very few positions.")

        ids = torch.tensor(row_ids, device=dev).unsqueeze(0).repeat(n, 1).clone()
        refv = torch.tensor(row_ref, device=dev).unsqueeze(0).repeat(n, 1)
        redes = torch.tensor(row_red, device=dev).unsqueeze(0).repeat(n, 1)
        attn = torch.ones(n, L, dtype=torch.long, device=dev)
        leadv = torch.tensor(row_ids, device=dev).unsqueeze(0).repeat(n, 1)
        algn = torch.tensor(row_algn, device=dev).unsqueeze(0).repeat(n, 1)

        ids = torch.where(redes, refv, ids)   # undecided positions start at the reference
        pending = redes.clone()
        ent = torch.zeros(n, L, device=dev)
        margin = torch.full((n, L), float("inf"), device=dev)

        disallowed = torch.ones(V, dtype=torch.bool, device=dev)
        disallowed[AA_IDS.to(dev)] = False
        ts = torch.linspace(0, 1, n_steps + 1, device=dev)

        for k in range(n_steps):
            if not pending.any():
                break
            t, t_next = float(ts[k]), float(ts[k + 1])
            logits = self.model(input_ids=ids, attention_mask=attn, noise=pending.long()).logits.float()
            logits = logits / max(temperature, 1e-6)
            logits[:, :, disallowed] = float("-inf")
            probs = torch.softmax(logits, dim=-1)
            if guidance_fn is not None:
                probs = guidance_fn(probs, ids, t)              # Eq. 8
            p_unmask = min((t_next - t) / max(1.0 - t, 1e-9), 1.0)   # dt/(1-t)  Eq. 5
            do = pending & (torch.rand(n, L, device=dev) < p_unmask)
            if do.any():
                draws = torch.distributions.Categorical(probs=probs).sample()
                lp = torch.log(probs.clamp_min(1e-12))
                e = -(probs * lp).sum(-1)
                chosen_lp = lp.gather(-1, draws.unsqueeze(-1)).squeeze(-1)
                lead_lp = lp.gather(-1, leadv.clamp(max=V - 1).unsqueeze(-1)).squeeze(-1)
                ids = torch.where(do, draws, ids)
                ent = torch.where(do, e, ent)
                margin = torch.where(do & algn, chosen_lp - lead_lp, margin)
                pending = pending & ~do
            if eta > 0:
                committed = redes & ~pending
                base = min(eta * (t_next - t) * t, 1.0)
                if remask == "entropy":
                    pr = (base * ent / ent.max().clamp_min(1e-6)).clamp(0, 1)
                else:
                    pr = torch.full_like(ent, base)
                reopen = committed & (torch.rand(n, L, device=dev) < pr)
                if reopen.any():
                    ids = torch.where(reopen, refv, ids)
                    pending = pending | reopen

        if pending.any():                                    # finish stragglers at t=1
            logits = self.model(input_ids=ids, attention_mask=attn, noise=pending.long()).logits.float()
            logits[:, :, disallowed] = float("-inf")
            draws = torch.distributions.Categorical(probs=torch.softmax(logits, -1)).sample()
            ids = torch.where(pending, draws, ids)

        if max_edits is not None:                            # revert lowest-margin edits
            changed = (ids != leadv) & redes & algn
            for r in range(n):
                idx = torch.nonzero(changed[r]).flatten()
                if idx.numel() > max_edits:
                    order = torch.argsort(margin[r, idx])
                    drop = idx[order[: idx.numel() - max_edits]]
                    ids[r, drop] = leadv[r, drop]

        out = []
        lh, ll = lead["h"], lead["l"]
        for r in range(n):
            h, l = self.decode(ids[r].tolist())
            n_edit_h = sum(a != b for a, b in zip(h, lh)) + abs(len(h) - len(lh))
            n_edit_l = sum(a != b for a, b in zip(l, ll)) + abs(len(l) - len(ll))
            by_region = {}
            for tag, seq, ref_seq, reg in (("H", h, lh, h_regs), ("L", l, ll, l_regs)):
                for cval, nm in ((1, "1"), (2, "2"), (3, "3")):
                    span = [i for i, rr in enumerate(reg) if rr == cval]
                    if not span:
                        continue
                    a, b = span[0], span[-1] + 1
                    by_region[f"edits_{tag}{nm}"] = sum(
                        1 for i in range(a, min(b, len(seq), len(ref_seq))) if seq[i] != ref_seq[i]
                    ) + (abs(len(seq) - len(ref_seq)) if cval == 3 else 0)
            out.append(dict(heavy=h, light=l, edits_H=n_edit_h, edits_L=n_edit_l,
                            edits_total=n_edit_h + n_edit_l, **by_region))
        return out

    def _chain_state(self, seq, reg, germ, codes, ref_policy, cdr3_delta):
        """-> (tokens, ref, reg, redesignable, lead_aligned) for one chain.
        'X' in a germline (unresolved junction) maps to MASK_ID, matching training encoding."""
        AA2ID, MASK_ID = self.AA2ID, self.MASK_ID
        ids = [AA2ID[c] for c in seq]
        gids = [AA2ID.get(c, MASK_ID) for c in germ] if isinstance(germ, str) and germ else None
        reg = list(reg)
        if cdr3_delta:
            s3 = [i for i, r in enumerate(reg) if r == 3]
            assert s3, "no CDR3 span"
            a, b = s3[0], s3[-1] + 1
            newlen = max(1, (b - a) + cdr3_delta)
            ids = ids[:a] + [MASK_ID] * newlen + ids[b:]
            gids = (gids[:a] + [MASK_ID] * newlen + gids[b:]) if gids else None
            reg = reg[:a] + [3] * newlen + reg[b:]
            lead_aligned = [True] * a + [False] * newlen + [True] * (len(seq) - b)
        else:
            lead_aligned = [True] * len(ids)
        L = len(ids)
        redes = [False] * L
        ref = list(ids)
        for i in range(L):
            r = reg[i]
            if r == 0 or r not in codes:
                continue
            if r == 3:
                redes[i] = True; ref[i] = MASK_ID
            elif ref_policy == "germline":
                assert gids is not None, "germline policy needs a germline sequence"
                redes[i] = True; ref[i] = gids[i]
            elif ref_policy == "mutation_sites":
                assert gids is not None, "mutation_sites policy needs a germline sequence"
                if ids[i] != gids[i]:
                    redes[i] = True; ref[i] = ids[i]
            else:  # 'lead'
                redes[i] = True; ref[i] = ids[i]
        return ids, ref, reg, redes, lead_aligned
    # === Paste into abdev/backbone/hybrid_dfm.py, inside the HybridDFM class ====================
    def generate_leads_batched(self, leads_list, n=8, redesign=("H1","H2","H3","L1","L2","L3"),
                            ref_policy="lead", n_steps=200, temperature=1.0, guidance_fn=None,
                            seed=None):
        """Generate for MULTIPLE leads in ONE batched sampling pass instead of looping. Pads all
        canvases to the max length across leads; padded/non-redesignable positions are marked
        never-pending so they're never touched, same mechanism as the frozen framework.

        NOT YET BATTLE-TESTED against a live checkpoint -- smoke-test on 2 leads, n=2, n_steps=20
        before trusting it for a real experiment. Returns dict: lead_name -> list[design dicts].
        """
        dev, V, MASK_ID, SEP_ID, PAD_ID = self.device, self.V, self.MASK_ID, self.SEP_ID, self.PAD_ID
        AA_IDS = self.AA_IDS
        code_of = {"1": 1, "2": 2, "3": 3}
        if seed is not None:
            torch.manual_seed(seed); np.random.seed(seed)
        self.model.eval()

        hcodes = {code_of[c[1]] for c in redesign if c[0] == "H"}
        lcodes = {code_of[c[1]] for c in redesign if c[0] == "L"}

        per_lead_rows = []   # (row_ids, row_ref, row_red, row_algn, leadv, name)
        for L in leads_list:
            h_ids,h_ref,h_regs,h_red,h_algn = self._chain_state(L["h"],L["h_reg"],L.get("h_germ"),hcodes,ref_policy,0)
            l_ids,l_ref,l_regs,l_red,l_algn = self._chain_state(L["l"],L["l_reg"],L.get("l_germ"),lcodes,ref_policy,0)
            row_ids = h_ids+[SEP_ID]+l_ids; row_ref = h_ref+[SEP_ID]+l_ref
            row_red = h_red+[False]+l_red;  row_algn = h_algn+[False]+l_algn
            per_lead_rows.append((row_ids,row_ref,row_red,row_algn,L["name"]))

        max_L = max(len(r[0]) for r in per_lead_rows)
        total_rows = len(leads_list) * n
        ids   = torch.full((total_rows, max_L), PAD_ID, dtype=torch.long, device=dev)
        refv  = torch.full((total_rows, max_L), PAD_ID, dtype=torch.long, device=dev)
        redes = torch.zeros((total_rows, max_L), dtype=torch.bool, device=dev)
        attn  = torch.zeros((total_rows, max_L), dtype=torch.long, device=dev)
        lead_idx = torch.zeros(total_rows, dtype=torch.long, device=dev)   # which lead each row belongs to

        for li,(row_ids,row_ref,row_red,row_algn,name) in enumerate(per_lead_rows):
            L_len = len(row_ids)
            for rep in range(n):
                r = li*n + rep
                ids[r,:L_len]  = torch.tensor(row_ids, device=dev)
                refv[r,:L_len] = torch.tensor(row_ref, device=dev)
                redes[r,:L_len]= torch.tensor(row_red, device=dev)
                attn[r,:L_len] = 1
                lead_idx[r] = li
        leadv = ids.clone()
        ids = torch.where(redes, refv, ids)
        pending = redes.clone()

        disallowed = torch.ones(V, dtype=torch.bool, device=dev); disallowed[AA_IDS.to(dev)] = False
        ts = torch.linspace(0, 1, n_steps+1, device=dev)
        for k in range(n_steps):
            if not pending.any(): break
            t, t_next = float(ts[k]), float(ts[k+1])
            logits = self.model(input_ids=ids, attention_mask=attn, noise=pending.long()).logits.float()
            logits = logits / max(temperature, 1e-6); logits[:,:,disallowed] = float("-inf")
            probs = torch.softmax(logits, -1)
            if guidance_fn is not None:
                probs = guidance_fn(probs, ids, t)      # ONE call covers ALL leads now
            p_unmask = min((t_next-t)/max(1.0-t,1e-9), 1.0)
            do = pending & (torch.rand(total_rows, max_L, device=dev) < p_unmask)
            if do.any():
                draws = torch.distributions.Categorical(probs=probs).sample()
                ids = torch.where(do, draws, ids); pending = pending & ~do
        if pending.any():
            logits = self.model(input_ids=ids, attention_mask=attn, noise=pending.long()).logits.float()
            logits[:,:,disallowed] = float("-inf")
            draws = torch.distributions.Categorical(probs=torch.softmax(logits,-1)).sample()
            ids = torch.where(pending, draws, ids)

        out = {L["name"]: [] for L in leads_list}
        for r in range(total_rows):
            li = int(lead_idx[r]); L = leads_list[li]
            h, l = self.decode(ids[r].tolist())
            n_edit_h = sum(a!=b for a,b in zip(h,L["h"])) + abs(len(h)-len(L["h"]))
            n_edit_l = sum(a!=b for a,b in zip(l,L["l"])) + abs(len(l)-len(L["l"]))
            out[L["name"]].append(dict(heavy=h, light=l, edits_H=n_edit_h, edits_L=n_edit_l,
                                    edits_total=n_edit_h+n_edit_l))
        return out


# ---------------------------------------------------------------------------------------------
# corruption + loss (training-side; kept here so training and inference share one definition)
# ---------------------------------------------------------------------------------------------
class HybridDFMCollator:
    """Hybrid reference-conditioned absorbing corruption over EvoDiff token ids (Eq. 4).

    Reads three parallel memmaps supplied at construction:
        ids_mat  [N, MAXLEN] uint8 : mature token ids
        ids_germ [N, MAXLEN] uint8 : germline token ids (MASK_ID where unresolved)
        regs     [N, MAXLEN] uint8 : 0=FR 1=CDR1 2=CDR2 3=CDR3 4=SEP 5=PAD
        lens     [N]         int16 : sequence length
    """

    def __init__(self, ids_mat, ids_germ, regs, lens, mask_id, pad_id, sep_id,
                 mode="sampled", cdr3_source="mask", w_ref_equal=0.2, eps=1e-3, seed=0,
                 region_mask_prob=0.0):
        self.IDS_MAT, self.IDS_GERM, self.REGS, self.LENS = ids_mat, ids_germ, regs, lens
        self.mask_id, self.pad_id, self.sep_id = mask_id, pad_id, sep_id
        self.mode, self.cdr3_source = mode, cdr3_source
        self.w_ref_equal, self.eps = w_ref_equal, eps
        self.region_mask_prob = region_mask_prob
        self.base_seed = seed
        self._rng = None
        self._rng_pid = None

    @property
    def rng(self):
        # DataLoader workers are forked; a shared RNG would emit IDENTICAL streams per worker.
        import os
        pid = os.getpid()
        if self._rng is None or self._rng_pid != pid:
            self._rng = np.random.default_rng((self.base_seed, pid))
            self._rng_pid = pid
        return self._rng

    def build_reference(self, mat, germ, reg, s):
        """reference = germline + an s-fraction of this antibody's own mutations; <mask> in CDR3."""
        ref = germ.copy()
        if s > 0:
            mut = (mat != germ) & (germ != self.mask_id) & (reg != 3) & (reg != 4)
            take = mut & (self.rng.random(mat.shape[0]) < s)
            ref[take] = mat[take]
        if self.cdr3_source == "mask":
            ref[reg == 3] = self.mask_id
        ref[reg == 4] = self.sep_id
        return ref

    def one(self, idx):
        L = int(self.LENS[idx])
        mat = np.asarray(self.IDS_MAT[idx, :L], dtype=np.int64)
        germ = np.asarray(self.IDS_GERM[idx, :L], dtype=np.int64)
        reg = np.asarray(self.REGS[idx, :L], dtype=np.int64)

        s = float(self.rng.random()) if self.mode == "sampled" else 0.0
        ref = self.build_reference(mat, germ, reg, s)

        t = float(self.rng.uniform(self.eps, 1.0 - self.eps))
        if self.region_mask_prob > 0.0 and self.rng.random() < self.region_mask_prob:
            maskable = (reg == 1) | (reg == 2) | (reg == 3)   # curriculum: CDR-only mask
        else:
            maskable = (reg != 4)
        undecided = maskable & (self.rng.random(L) < (1.0 - t))
        if not undecided.any():
            undecided[self.rng.choice(np.flatnonzero(maskable))] = True

        inp = mat.copy()
        inp[undecided] = ref[undecided]
        labels = np.full(L, -100, dtype=np.int64)
        labels[undecided] = mat[undecided]
        w = np.where(mat != ref, 1.0, self.w_ref_equal).astype(np.float32)
        w[~undecided] = 0.0
        return dict(input_ids=inp, labels=labels, noise=undecided.astype(np.int64),
                    weights=w, L=L)

    def __call__(self, idxs):
        items = [self.one(int(i)) for i in idxs]
        B, M = len(items), max(it["L"] for it in items)
        input_ids = np.full((B, M), self.pad_id, dtype=np.int64)
        labels = np.full((B, M), -100, dtype=np.int64)
        noise = np.zeros((B, M), dtype=np.int64)
        weights = np.zeros((B, M), dtype=np.float32)
        attn = np.zeros((B, M), dtype=np.int64)
        refeq = np.zeros((B, M), dtype=bool)
        for i, it in enumerate(items):
            L = it["L"]
            input_ids[i, :L] = it["input_ids"]; labels[i, :L] = it["labels"]
            noise[i, :L] = it["noise"]; weights[i, :L] = it["weights"]
            attn[i, :L] = 1
            refeq[i, :L] = (it["weights"] == self.w_ref_equal) & (it["noise"] == 1)
        return {k: torch.as_tensor(v) for k, v in dict(
            input_ids=input_ids, labels=labels, noise=noise, weights=weights,
            attention_mask=attn, ref_equal=refeq).items()}


def dfm_loss(logits, labels, weights, reduce=True):
    """Weighted cross-entropy over undecided positions only (Eq. 7)."""
    N, L, Vv = logits.shape
    ce = F.cross_entropy(logits.reshape(-1, Vv), labels.reshape(-1),
                         reduction="none", ignore_index=-100).reshape(N, L)
    if not reduce:
        return ce
    return (ce * weights).sum() / weights.sum().clamp(min=1e-6)


def split_loss(logits, labels, weights, ref_equal):
    """Un-weighted CE split by reference-EQUAL vs reference-DIFFERING (never report pooled only)."""
    ce = dfm_loss(logits, labels, weights, reduce=False)
    tgt = (labels != -100)
    eq, df = tgt & ref_equal, tgt & (~ref_equal)
    f = lambda m: float((ce * m).sum() / m.sum().clamp(min=1)) if m.any() else float("nan")
    return f(eq), f(df), int(eq.sum()), int(df.sum())


def region_string(full, cdr1, cdr2, cdr3):
    """Locate the three CDRs inside a chain by ordered substring search; else FR. Returns a
    per-position code string ('0'=FR '1'=CDR1 '2'=CDR2 '3'=CDR3) or None if a CDR is not found."""
    reg = ["0"] * len(full)
    cur = 0
    for code, s in (("1", cdr1), ("2", cdr2), ("3", cdr3)):
        if not s:
            return None
        i = full.find(s, cur)
        if i < 0:
            return None
        for p in range(i, i + len(s)):
            reg[p] = code
        cur = i + len(s)
    return "".join(reg)
