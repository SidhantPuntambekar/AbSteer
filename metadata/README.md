Small provenance files from the training run. Committed because they are tiny and because
without them the training partition cannot be reproduced exactly.

| file | what |
|---|---|
| `evodiff_hybrid_v2_split.json` | the germline-gene-stratified train/val/test split used for the v2 run (277 bytes) |
| `metrics.csv` | training and validation loss curve, logged every 25 / 500 steps (optional) |
| `evodiff_hybrid_v2_checksum.json` | SHA-256 of the released checkpoint (optional, see README) |

These are records, not dependencies: no notebook reads them except
`10_train_backbone.ipynb`, which asserts the split JSON exists before training.
