# How Hard Should You Steer?

Guidance strength in developability-guided antibody design.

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
| 1. Data build | `00_data_build_and_training.ipynb` (stages A0–A2) | downloads paired OAS repertoires, aligns and numbers them, writes `oas_paired_hybrid.parquet`, a germline-gene-stratified split, and uint8 memmaps of mature/germline/region codes |
| 2. Backbone training | `00_data_build_and_training.ipynb`, and `10_train_backbone.ipynb` | fine-tunes EvoDiff `OA_DM_38M` with the hybrid germline-conditioned corruption → `evodiff_hybrid_v2_final.pt` |
| 3. Guidance experiments | `70_exp1_generation.ipynb`, `71_exp2_validation.ipynb` | sweeps λ, generates and scores designs, validates against SSH2.0, produces the results table and figures |
| 4. Oracle selection | oracle benchmark notebooks | compares protein-language-model backbones, pooled representations and regression heads, plus weak supervision and LoRA, and fixes the guidance oracle used in stage 3 |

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
├── notebooks/
│   ├── 00_data_build_and_training.ipynb   stages 1-2: OAS build + the training run  [GPU]
│   ├── 10_train_backbone.ipynb            stage 2, clean driver                     [GPU]
│   ├── 70_exp1_generation.ipynb           stage 3: sweep lambda, generate + score   [GPU: L4]
│   └── 71_exp2_validation.ipynb           stage 3: SSH2.0 validation, table, figures[CPU]
├── src/
│   ├── exp_samplers.py                    the guided sampler
│   └── abdev/                             the project library: backbone, scorers, data loaders
├── tools/
│   └── finalize_repo.py                   maintenance: normalise notebooks, audit the repo
├── metadata/                              training split and loss curve (small, committed)
├── results/                               experiment artifacts (not committed)
├── requirements.txt
└── README.md
```

`src/exp_samplers.py` is the guided sampler, extracted from notebook 70 Cell 9, which writes it to
Drive at run time and attaches it to the model. It is checked in so the method can be read without
executing anything — but Cell 9 is the source of truth, so edit there.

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

**`ssh2cli`.** The SSH2.0 scorer, expected at `ABDEV_SRC/ssh2cli` with `ssh2_core.py` and a
`data/` directory.

### Paths and environment

Both stage-3 notebooks were run in Google Colab with Drive mounted. Paths are set in **nb70 Cell 5**
and **nb71 Cell 1** — change `GDRIVE` and the rest follows.

```python
GDRIVE     = '/content/drive/MyDrive/.../post_class_project'
ABDEV_SRC  = f'{GDRIVE}/abdev_src'
WEIGHTS_PT = f'{GDRIVE}/models/evodiff_hybrid_v2_final.pt'
EXP_DIR    = f'{GDRIVE}/experiments_v2'
```

Two environment notes, both already handled in the notebooks:

- **Stage 3 must not pin numpy.** Colab is on Python 3.13 and has no `cp313` wheel for
  `numpy<2.0`. Forcing one leaves two numpy copies in one process, which surfaces later as
  `TypeError: Cannot convert numpy.ndarray to numpy.ndarray` from pandas or
  `no implementation found for 'numpy.dot'`. It cannot be repaired in a live kernel — restart.
  nb70 Cell 5 runs an ABI self-test exercising `np.dot`, `pd.DataFrame` and a matplotlib plot so a
  broken environment fails immediately rather than three hours in.
  **Stages 1–2 pin the opposite way** (`numpy<2.0, scipy<1.14`), because `evodiff` requires
  numpy 1.x and they ran on Python 3.12. The two are genuinely incompatible; do not copy advice
  between them.
- **ANARCI** needs an older setuptools to build (nb70 Cell 3) and then **one** kernel restart
  (Cell 4). Resume at Cell 5 afterwards; never re-run Cells 1–4.

---

## Running the experiments

### Stage 2 — backbone training (GPU)

`10_train_backbone.ipynb` wires data and training only; `HybridDFM`, `HybridDFMCollator`,
`dfm_loss` and `split_loss` all come from `abdev.backbone.hybrid_dfm`. It **does not re-download
OAS** — it expects the stage-1 parquet, split JSON and memmaps already present, and asserts if the
split is missing.

The run it reproduces (`RUN_TAG = 'evodiff_hybrid_v2'`):

| | |
|---|---|
| Backbone | EvoDiff `OA_DM_38M`, warm-started from the mask-absorbing baseline `evodiff_dfm_final.pt` |
| Vocabulary | grown by one token for the `\|` chain separator; noise indicator enabled |
| Corruption | `reference_mode='sampled'` (s ~ U(0,1)), `cdr3_source='mask'`, `region_mask_prob=0.3` |
| Loss weight | `w_ref_equal=0.05` where the reference already equals the mature residue |
| Optimisation | AdamW, lr 5e-5, wd 0.01, OneCycle, 200 warmup, grad clip 1.0, batch 32, `MAXLEN=280` |
| Length | 55,000 steps (~1 epoch), seed 0 |
| Validation | split by germline gene; loss reported separately for reference-equal and reference-differing positions |
| Output | `evodiff_hybrid_v2_final.pt` plus a SHA-256 checksum |

Checkpoints are written every 500 steps and mirrored to Drive. `try_resume` restarts from them
only when the config fingerprint matches, so changing a hyperparameter correctly invalidates the
checkpoint instead of silently resuming into it.

The **reference-equal / reference-differing split** is the metric to watch. A model can score well
on pooled validation loss by copying the reference at undecided positions; only the
reference-differing number shows it has learned somatic variation.

### Stage 3a — generation (GPU, L4)

Run Cells 1 → 4, restart once, then 5 → end.

| cell | does |
|---|---|
| 5 | ABI self-test, mount Drive, set paths |
| 6 | configuration: `N_POP=16`, `SEEDS=[1,2,3]`, `TOPM=4`, `N_STEPS=200`, and the `EXP1` sweep |
| 7 | load the DFM, **fit the oracle**, build the lead list |
| 8 | germline availability check (informational) |
| 9 | write `exp_samplers.py` and attach `generate_guided` to the model |
| 10 | smoke test on one lead — run this before committing to the full sweep |
| 11 | checkpointed runner (`run_ckpt` / `finalize`) |
| 12 | tag-aware config parsing helper — required by every analysis cell |
| 13 | run the sweep |
| 14 | score every design → `per_design_hic.csv` |
| 15 | oracle RMSE on the held-out panel |
| 16 | Figure: full distribution of predicted HIC |
| 17 | lead-pool provenance and selection check |

> **The most consequential line in the repository is in Cell 7:**
> ```python
> oracle = HICOracleScorer.fit_from_cached(X_tr, y_tr, embedder, pool='cls',
>                                          alpha=1.0, standardize=False)
> ```
> `standardize=False` is not cosmetic. Standardizing z-scores all 1280 CLS dimensions before the
> ridge fit, flattening the embedding's variance spectrum so near-constant (mostly noise)
> directions compete with informative ones. At N = 79 that is actively harmful: held-out Spearman
> ρ drops from **0.508 to 0.30**. Cell 7 asserts ρ > 0.2 and prints the value — **confirm it reads
> ≈ 0.508 before starting a multi-hour sweep.**

Runtime on an L4: about **39 min per guided (setting, seed)** over 20 leads, unguided far cheaper,
roughly **6 hours** for the full sweep. `run_ckpt` rewrites `partial_<key>.json` after every lead,
so a dropped session costs at most one lead — re-run Cell 13 and it resumes.

### Stage 3b — validation (CPU only)

| cell | does |
|---|---|
| 1–2 | paths, load SSH2.0 |
| 3 | tag-aware config parsing helper |
| 4 | sanity check on `SSH2Direct.score()`'s sign convention |
| 5 | score every design with SSH2.0 → `per_design_ssh2.csv`, `ssh2_summary.csv` |
| 6 | the results table: HIC and SSH2.0 side by side, with effect sizes |
| 7 | Figure: both scorers across the guidance axis, plus the paper's table numbers |
| 8 | Figure: paired per-lead differences vs unguided |

`SSH2Direct.score()` returns a *negated* risk so higher = better, matching the convention the
guidance code expects. Cell 5 negates it **back**, storing `ssh2_risk` where **lower = better** —
the same direction as predicted HIC, so every figure reads the same way on both axes. Cell 4
exists to confirm this before anything depends on it.

---

## Method

**Guidance.** At each committing position we form x̂₁ — the model's full argmax completion, a
*complete* antibody — substitute each of the position's top-*m* candidate residues, score each
resulting complete sequence, and reweight that position's distribution by exp(λ(s − s̄)) before
drawing. The scorer never sees a partial sequence, and no gradients are required.

**One axis, not two mechanisms.** Soft reweighting and deterministic selection differ in exactly
one branch of `generate_guided`:

```python
if mode == "temper":        # finite lambda: tilt the odds, every residue stays reachable
    w = np.exp(np.clip(lam * (s_arr - s_arr.mean()), -20, 20))
    ...
elif mode == "argmax":      # lambda -> infinity: collapse onto the top-scoring residue
    probs[r, p] = 0.0
    probs[r, p, best_aid] = 1.0
```

The odds ratio between two candidates scales as exp(λΔs), so the distribution concentrates on the
top-scoring residue as λ grows: `argmax` *is* the λ→∞ limit. Keeping both in one function means
the modes cannot drift apart.

**Which position gets steered.** One per design per round: the **maximum-entropy** committing
position, the one the model is least certain about. This chooses *which* position to steer and is
not a decoding order. (Zhao et al. use *minimum* entropy to pick a decoding order — a different
job.)

**Cost.** Scoring one position costs *m* complete-sequence evaluations, so the total is
`n × (guided rounds) × m` oracle calls per lead. Measured: **≈ 2,500 calls per lead** at n = 16,
m = 4 and ~39 guided rounds, reaching about **90%** of redesignable CDR positions — those still
undecided when *t* reaches 1 commit unguided. Cost is the same at every λ (2,494 at λ = 300 against
2,502 under deterministic selection, 0.3% apart), so the guidance-strength axis carries no
confounding compute axis.

**Inference-time conditioning.** The germline-conditioned corruption is a property of *training*
(`HybridDFMCollator.build_reference`). At inference, germline assignments are unavailable for the
GDPa3 panel, so `ref_policy='lead'`: undecided CDR1/CDR2 positions display the lead's own residue,
while CDR3 positions, which have no aligned reference, display a mask. All six CDRs are
redesignable; the framework is frozen.

**Checkpoint keys.** Run artifacts are named `exp1_<config>_s<seed>_<tag>`, where `config` is one
of `red` (unguided), `blue_l30`, `blue_l300`, `purple` (argmax), and `tag` records which oracle
variant produced them. `TAG` in the helper cell selects which generation the analysis reads; the
paper uses `TAG = 'nostd'`.

---

## Experimental design

| | |
|---|---|
| Leads | 20, the first 20 of the 79 GDPa3 antibodies with a measured HIC value |
| Designs | 16 per lead per seed |
| Seeds | 3 → **960 designs per setting** |
| Settings | λ = 0 (unguided), 30, 300, ∞ (deterministic) |
| Guidance oracle | ESM-2 650M **CLS** + ridge (α = 1.0, no standardization), fit on GDPa1 |
| Oracle quality | Spearman ρ = **0.508**, RMSE = **0.464** on GDPa3 (N = 79, HIC sd = 0.475) |
| Validation | SSH2.0, never used for guidance |
| Statistics | paired per-lead Wilcoxon signed-rank, Holm-corrected within each scorer |

GDPa3-012 is excluded for having no HIC measurement. All 79 remaining antibodies number
successfully under ANARCI. The 20 leads do not differ in measured HIC from the 59 unused
(Mann–Whitney *p* = 0.73).

Comparisons are **paired per lead** because leads differ far more from one another than guidance
settings differ from each other, and pairing removes that variance. The 960 designs are not
independent — 48 share each lead — so every *p*-value is computed on the 20 lead means, never on
design-level rows.

---

## Limitations

- All developability here is **in silico**. SSH2.0 is itself a sequence-based predictor, not an
  assay, so it bounds oracle exploitation without establishing experimental developability.
- The oracle is modest (ρ = 0.508, against ≈ 0.71 for the best benchmark entry) and its RMSE
  (0.464) is close to the full spread of measured HIC (sd 0.475). Treat absolute predicted-HIC
  values as relative comparisons under a fixed imperfect scorer.
- A null result is harder to establish than a positive one at n = 20. The λ = 30 comparison
  (13/20 leads, *p* = 0.16) is equally consistent with no effect and with a small effect this
  sample size cannot resolve.
- One backbone, one oracle, one lead panel.

---

## Citation

> **How Hard Should You Steer? Guidance Strength and Oracle Reliability in
> Developability-Guided Antibody Design**
> Hyeon-Tae Jack Hwang\*, Sidhant Puntambekar\*, Shyam Chandra, Valentin Badea
> (\* equal contribution)

```bibtex
@misc{hwang2026steer,
  title  = {How Hard Should You Steer? Guidance Strength and Oracle Reliability
            in Developability-Guided Antibody Design},
  author = {Hwang, Hyeon-Tae Jack and Puntambekar, Sidhant and
            Chandra, Shyam and Badea, Valentin},
  year   = {2026}
}
```

---

## License

Released under the MIT License — see [LICENSE](LICENSE).

The license covers the code in this repository. It does not extend to the third-party models and
datasets the pipeline depends on (EvoDiff, ESM-2, SSH2.0, OAS, and the GDPa developability
benchmark), each of which carries its own terms.
