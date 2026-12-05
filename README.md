# AbSteer

Guidance strength in developability-guided antibody design.
Companion code for *How Hard Should You Steer?*, NeurIPS GEM Workshop 2026.


We fine-tune a discrete flow matching (DFM) model over paired antibody VH/VL sequences, steer it
during decoding with a frozen hydrophobic-interaction-chromatography (HIC) oracle, and sweep the
guidance strength λ from soft reweighting to deterministic selection. Every design is then
re-scored with **SSH2.0**, an independent developability predictor that never guided generation.

**Result.** Guidance improves the oracle's own score monotonically and on 20/20 leads at every
setting (paired Wilcoxon, Holm-corrected *p* = 5.7×10⁻⁶). None of it transfers: no setting differs
significantly from unguided generation under SSH2.0, and the share of leads improved *falls* as
steering strengthens (13/20 → 9/20 → 8/20). Harder steering does not produce better antibodies —
guided lead optimization is limited by oracle accuracy, not guidance strength.

---

## Pipeline

Four stages produce the results in the paper.

| stage | notebook | what it does |
|---|---|---|
| 1. Data build | `generation/notebooks/00_data_build_and_training.ipynb` (stages A0–A2) | downloads paired OAS repertoires, aligns and numbers them, writes `oas_paired_hybrid.parquet`, a germline-gene-stratified split, and uint8 memmaps of mature/germline/region codes |
| 2. Backbone training | the same notebook, and `generation/notebooks/10_train_backbone.ipynb` | fine-tunes EvoDiff `OA_DM_38M` with the hybrid germline-conditioned corruption → `evodiff_hybrid_v2_final.pt` |
| 3. Guidance experiments | `generation/notebooks/70_exp1_generation.ipynb`, `71_exp2_validation.ipynb` | sweeps λ, generates and scores designs, validates against SSH2.0, produces the results table and figures |
| 4. Oracle selection | `oracle/notebooks/` | compares protein-language-model backbones, pooled representations and regression heads, plus weak supervision and LoRA, and fixes the guidance oracle used in stage 3 |

Stage 3 runs from the stage-2 checkpoint alone, so the guidance results reproduce without
re-training. Stage 4 fixes which oracle stage 3 uses but is otherwise independent of it.

**Provenance of the weights.** Every result in the paper uses a checkpoint produced on
31 July 2026 by `00_data_build_and_training.ipynb` — parquet at 16:28, split at 18:39, training
18:36–21:41, `evodiff_hybrid_v2_final.pt` written at 23:10 (151,636,571 bytes).
`10_train_backbone.ipynb` was written afterwards as a clean driver that moves all model logic into
the `abdev` package; its header says it *reproduces* the v2 run. Both are included: the first is
what ran, the second is what you would run again.

---

## Repository layout

```
.
├── generation/                 stages 1-3: the backbone and the guidance experiments
│   ├── README.md
│   └── notebooks/
├── oracle/                     stage 4: oracle selection and ablation
│   ├── README.md
│   └── notebooks/
├── src/
│   ├── abdev/                  shared library, used by both halves
│   └── exp_samplers.py         the guided sampler
├── metadata/                   training split and loss curve
├── results/                    experiment artifacts (not committed)
├── tools/finalize_repo.py      maintenance: normalise notebooks, audit the repo
└── requirements.txt
```

The two halves meet at one point: `oracle/` decides which developability predictor is used, and
`generation/` steers with it. They share `src/abdev/`, which is why they live in one repository
rather than two — `oracle.py`, `weaksup.py` and `scorers/esm2.py` belong to the oracle work while
`backbone/hybrid_dfm.py` and `data/leads.py` belong to generation, and splitting the package
across repositories would fragment one library.

Start with **[`generation/README.md`](generation/README.md)** or
**[`oracle/README.md`](oracle/README.md)** for the detail of either half.

---

## Prerequisites

The code is all here. What is not, because it is too large for git or belongs to another project,
is listed below; place it alongside the repository and point the path cells at it.

The `abdev` package in `src/` is the project library — `backbone/hybrid_dfm.py` holds `HybridDFM`,
`HybridDFMCollator`, `dfm_loss` and `split_loss`; `scorers/` holds the HIC oracle and the SSH2.0
wrapper; `data/leads.py` builds the lead objects. The notebooks set `ABDEV_SRC` to a Drive path by
default — point it at this repository's `src/` to run against the vendored copy.

**Data and weights.**

| path | what |
|---|---|
| `models/evodiff_hybrid_v2_final.pt` | the fine-tuned DFM checkpoint (151,636,571 bytes) |
| `abdev_data/GDPa1_*.csv` | 246 clinical-stage antibodies, 242 with measured HIC — oracle training set |
| `abdev_data/GDPa3_*.csv` | 80 antibodies, 79 with measured HIC — oracle validation set and lead pool |
| `abdev_data/embeddings/esm2-650m/gdpa1/shard_*.parquet` | cached ESM-2 650M embeddings for GDPa1 |
| `oas_paired_hybrid.parquet`, split JSON, memmaps | stage 1 outputs, needed only to re-train |

GDPa1 and GDPa3 share **no antibody**, by identifier or by exact paired VH/VL sequence, so the
leads are held out from oracle training. Both come from the GDPa developability benchmark
(Arsiwala et al., 2025).

Each half has further prerequisites of its own; see its README.

---

## Citation

TODO: add the paper's bibliography entry once it has one.

## License

TODO: add a LICENSE file before making this repository public.
