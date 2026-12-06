# AbSteer

Guidance strength in developability-guided antibody design.
Companion code for *How Hard Should You Steer?*, NeurIPS 2026 GEM Workshop.

We fine-tune a discrete flow matching (DFM) model on paired antibody VH/VL sequences, steer it at
decoding time with a frozen hydrophobic-interaction-chromatography (HIC) oracle, and sweep the
guidance strength λ from soft reweighting through to deterministic selection. Every design is then
re-scored with **SSH2.0**, an independent developability predictor that never guided generation.

**Result.** Steering reliably improves the quantity it optimises: predicted HIC improves
monotonically in λ, on 20/20 leads at every setting (paired Wilcoxon, Holm-corrected
*p* = 5.7×10⁻⁶). None of that improvement survives independent evaluation. No setting separates
from unguided generation under SSH2.0, and the share of leads that improve *falls* as steering
hardens (13/20 → 9/20 → 8/20). Harder steering buys better oracle scores rather than better
antibodies, which places the limit on guided lead optimisation at oracle accuracy, not at guidance
strength.

---

## Pipeline

Four stages produce the results in the paper.

| stage | notebook | what it does |
|---|---|---|
| 1. Data build | `generation/notebooks/00_data_build_and_training.ipynb` (stages A0–A2) | downloads paired OAS repertoires, aligns and numbers them, writes `oas_paired_hybrid.parquet`, a germline-gene-stratified split, and uint8 memmaps of mature/germline/region codes |
| 2. Backbone training | the same notebook, and `generation/notebooks/10_train_backbone.ipynb` | fine-tunes EvoDiff `OA_DM_38M` under the hybrid germline-conditioned corruption → `evodiff_hybrid_v2_final.pt` |
| 3. Guidance experiments | `generation/notebooks/70_exp1_generation.ipynb`, `71_exp2_validation.ipynb` | sweeps λ, generates and scores designs, validates against SSH2.0, emits the results table and figures |
| 4. Oracle selection | `oracle/scripts/`, `oracle/notebooks/` | audits the SSH2.0–GDPa1 leakage that rules out internal CV, compares protein-language-model backbones, pooled representations and regression heads on the external GDPa3 set, adds OAS weak supervision and LoRA, and fixes the guidance oracle used in stage 3 |

Stage 3 runs from the stage-2 checkpoint alone, so the guidance results reproduce without
re-training. Stage 4 determines which oracle stage 3 uses but is otherwise independent of it.

---

## Repository layout

```
.
├── generation/                 stages 1-3: the backbone and the guidance experiments
│   ├── README.md
│   └── notebooks/
├── oracle/                     stage 4: oracle selection and ablation
│   ├── README.md
│   ├── notebooks/
│   ├── scripts/                data build, embeddings, pseudo-labels, the sweep
│   ├── tests/
│   └── data/                   the OAS download manifest (610 runs)
├── src/
│   ├── abdev/                  shared library, used by both halves
│   └── exp_samplers.py         the guided sampler
├── metadata/                   training split and loss curve
├── results/                    experiment artifacts (not committed)
├── tools/finalize_repo.py      maintenance: normalise notebooks, audit the repo
└── requirements.txt
```

Read **[`generation/README.md`](generation/README.md)** or **[`oracle/README.md`](oracle/README.md)**
for the detail of either half.

---

## Getting started

```bash
git clone https://github.com/SidhantPuntambekar/AbSteer.git
cd AbSteer
pip install -r requirements.txt
```

The notebooks were developed in Google Colab and default `ABDEV_SRC` to a Drive path; point it at
this repository's `src/` to run against the vendored copy. To reproduce the headline result,
obtain the checkpoint and data below, then run `70_exp1_generation.ipynb` followed by
`71_exp2_validation.ipynb`. The full λ sweep takes roughly six hours on an L4 and is checkpointed
per lead. `generation/README.md` gives the cell-by-cell walkthrough.

---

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

Each half carries further prerequisites of its own. See the respective README.

---

## Citation

```bibtex
@inproceedings{hwang2026absteer,
  title     = {How Hard Should You Steer? Guidance Strength and Oracle Reliability in Developability-Guided Antibody Design},
  author    = {Hwang, Hyeon-Tae Jack and Puntambekar, Sidhant and
               Chandra, Shyam and Badea, Valentin},
  booktitle = {NeurIPS 2026 Workshop on Generative and Experimental
               Perspectives for Biomolecular Design (GEM)},
  year      = {2026}
}
```

## License

Released under the MIT License. See [`LICENSE`](LICENSE).
