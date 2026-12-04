Experiment artifacts land here (or in your Drive `EXP_DIR`). Nothing in this folder is
committed - see `.gitignore`. Running the two notebooks end to end regenerates all of it.

Files the pipeline writes, per run key `exp1_<config>_s<seed>_<tag>`:

| file | written by | contents |
|---|---|---|
| `partial_<key>.json` | nb70 Cell 11 | resume checkpoint, rewritten after every lead |
| `designs_<key>.json` | nb70 Cell 11 | final designs for that run |
| `row_<key>.json` | nb70 Cell 11 | summary: calls/lead, coverage, wall time, best HIC |
| `per_design_hic.csv` | nb70 Cell 13 | one row per design, scored by the guidance oracle |
| `lead_hic.csv` | nb70 | the 20 starting leads scored by the same oracle |
| `per_design_ssh2.csv` | nb71 Cell 3 | one row per design, scored by SSH2.0 |
| `ssh2_summary.csv` | nb71 Cell 3 | per-run SSH2 aggregates |
| `exp1_exp2_combined_<tag>.csv` | nb71 Cell 4 | the paper's Table 1 |
