"""Turn a GDPa3 (or any paired) antibody into a `lead` dict for HybridDFM.generate_lead_designs.

A lead needs region boundaries. Two routes:
  * make_lead_from_regions(...) : you already have the CDR substrings (e.g. from OAS annotation).
  * make_lead_anarci(vh, vl)    : run ANARCI to get IMGT CDR boundaries for a NON-OAS antibody
                                  (GDPa3 molecules). Requires `pip install anarci`.

Germline (`h_germ`/`l_germ`) is optional -- only the 'germline'/'mutation_sites' reference policies
need it; the default 'lead' policy runs without it.
"""
from __future__ import annotations

CANONICAL_AA = set("ACDEFGHIKLMNPQRSTVWY")


def _regs_from_cdrs(seq, cdr1, cdr2, cdr3):
    reg, cur = [0] * len(seq), 0
    for code, s in ((1, cdr1), (2, cdr2), (3, cdr3)):
        if not s:
            raise ValueError(f"empty CDR{code}")
        i = seq.find(s, cur)
        if i < 0:
            raise ValueError(f"CDR{code} {s!r} not found in sequence")
        for p in range(i, i + len(s)):
            reg[p] = code
        cur = i + len(s)
    return reg


def make_lead_from_regions(vh, vl, h_cdrs, l_cdrs, h_germ=None, l_germ=None, name="lead"):
    """h_cdrs / l_cdrs = (cdr1, cdr2, cdr3) substrings present verbatim in vh / vl."""
    vh, vl = vh.strip().upper(), vl.strip().upper()
    assert set(vh) <= CANONICAL_AA and set(vl) <= CANONICAL_AA, "non-canonical residue in lead"
    return dict(name=name, h=vh, l=vl,
                h_reg=_regs_from_cdrs(vh, *h_cdrs), l_reg=_regs_from_cdrs(vl, *l_cdrs),
                h_germ=h_germ, l_germ=l_germ)


def make_lead_anarci(vh, vl, name="anarci_lead"):
    """IMGT region boundaries via ANARCI. Requires `pip install anarci`. Germline not returned
    (the default 'lead' policy does not need it)."""
    from anarci import run_anarci
    IMGT = {1: (27, 38), 2: (56, 65), 3: (105, 117)}

    def regions(seq, chain):
        _, numbered, _details, _ = run_anarci([(chain, seq)], scheme="imgt")
        assert numbered and numbered[0], f"ANARCI failed to number the {chain} chain"
        num = numbered[0][0][0]
        reg = []
        for (pos, _ins), aa in num:
            if aa == "-":
                continue
            code = 0
            for c, (a, b) in IMGT.items():
                if a <= pos <= b:
                    code = c
            reg.append(code)
        clean = "".join(aa for _, aa in num if aa != "-")
        assert clean == seq.strip().upper(), "ANARCI-reconstructed sequence != input"
        return reg

    vh, vl = vh.strip().upper(), vl.strip().upper()
    return dict(name=name, h=vh, l=vl,
                h_reg=regions(vh, "H"), l_reg=regions(vl, "L"), h_germ=None, l_germ=None)


def gdpa3_leads(gdpa3_df, anarci=True, limit=None):
    """Yield lead dicts for GDPa3 rows. `gdpa3_df` has columns id, vh, vl (+ hic).
    With anarci=True (default) region boundaries come from ANARCI."""
    rows = gdpa3_df.itertuples(index=False)
    out = []
    for i, r in enumerate(rows):
        if limit is not None and i >= limit:
            break
        if anarci:
            lead = make_lead_anarci(r.vh, r.vl, name=str(r.id))
        else:
            raise ValueError("region CDRs required when anarci=False; use make_lead_from_regions")
        if hasattr(r, "hic"):
            lead["measured_hic"] = float(r.hic)
        out.append(lead)
    return out
