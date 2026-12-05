# Data

The notebooks read these files from this folder:

| File | Used by |
|---|---|
| `freMTPL2freq.csv` | notebooks 03, 04, archive |
| `freMTPL2sev.csv` | notebook 03, archive |
| `fremtpl2_policy_level.csv` | notebooks 01, 02 |

If you already have them, copy them here. Otherwise:

1. Download into this folder from OpenML:
   - `freMTPL2freq.arff` — OpenML dataset ID 41214 (678,013 policies)
   - `freMTPL2sev.arff` — OpenML dataset ID 41215 (26,639 claim amounts, already included)
2. From the repository root run:
   `python src/merge_dataset.py data/freMTPL2freq.arff data/freMTPL2sev.arff data`

This creates the three files above, plus `fremtpl2_claim_level.csv`.
CSV files are git-ignored (too large for the repository).
