# Testing on unseen data

**Unseen** here means rows that no model ever saw: not in training, not in the five test splits, not in the
tuning data. They are not "new traffic from another network" (see the limits below).

## How the unseen rows were found

The public CICIoT2023 mirror holds 7,845,673 flow records. Only 150,000 of them went into the development
sample (the shipped models were trained on 120,000 of those rows). The other ~7.7 million rows were never used.
`scripts/unseen_check.py` streams the mirror and

1. removes every row whose 46 feature values also occur in the development sample,
2. removes exact duplicates,
3. keeps a random sample (seed 7) of at most 5,000 rows per class,
4. scores all six shipped models and writes the results.

```bash
python scripts/unseen_check.py PATH_TO_MIRROR_ZIP     # the zip is downloaded by scripts/prepare_data.py
```

Check on the written file: 900 flows, 0 rows in the development sample, 0 in `holdout_traffic.csv`, 0 duplicates.

## Result: 30,000 unseen flows (5,000 each of Benign, DDoS, DoS, Recon, Spoofing, Mirai)

| Model | Accuracy % | Macro-F1 % (6 classes) | Attacks flagged % | Benign flagged % |
|---|---|---|---|---|
| **RandomForest-small (default)** | **94.04** | **94.15** | **97.26** | **8.46** |
| DecisionTree-pruned | 93.90 | 94.05 | 97.28 | 9.06 |
| MLP | 93.96 | 94.16 | 97.51 | 9.38 |
| DecisionTree | 92.63 | 93.18 | 97.58 | 13.50 |
| GaussianNB | 56.91 | 58.24 | 88.67 | 36.28 |
| RandomForest-small (no IAT) | 82.60 | 82.63 | 94.39 | 16.34 |

Default model, per-class recall: Benign 91.5, DDoS 99.9, DoS 99.9, Recon 88.0, Spoofing 85.1, Mirai 99.9.
Files: `results/unseen_check.csv`, `results/unseen_per_class.csv`, `results/unseen_confusion.csv`.

This agrees with the five-split benchmark (per-class recall within about one point, false-alarm rate 8.5 % against
8.7 %). The macro-F1 is higher than the 87.8 % benchmark only because it is averaged over six classes: **Web and
BruteForce are missing** (the development sample already holds every such row of the mirror), and those are the
two weakest classes (about 58 % recall).

## Test it yourself in the app

`data/demo/unseen_flows.csv` has 900 labelled unseen flows (150 per class). Open **Bulk CSV**, switch off the demo
file, upload it, and read **Accuracy vs labels** (about 93 % for the default model on this small subset; the false-alarm
share is noisy with only 150 benign flows). You can then pick any row and press **Explain row N**.

## Blind test: upload a file, then check against the answer key

For a test where you do not see the labels first, use the pair in `data/demo/`:

| File | What it holds |
|---|---|
| `unseen_blind.csv` | 1,200 unseen flows (200 each of Benign, DDoS, DoS, Recon, Spoofing, Mirai), 46 feature columns only, shuffled |
| `unseen_blind_key.csv` | The answers: row number, true label, class, is_malicious. Open it only after you have the app's result |

1. Open **Bulk CSV**, switch off the demo file and upload `unseen_blind.csv`.
2. Note the verdict and attack class of each row.
3. Compare with `unseen_blind_key.csv` (row 1 of the key is row 1 of the upload).

For the default model on this file: accuracy 92.9 % over the six classes, 96.6 % of malicious flows flagged, 11.5 %
of benign flows flagged. None of these rows are in the 150k development sample, the demo hold-out or
`unseen_flows.csv`, and there are no duplicates. They can be rebuilt with `python scripts/make_blind_unseen.py MIRROR_ZIP`.

## A second labelled file to try

`data/demo/unseen_set2.csv` has 1,500 more unseen flows (250 each of Benign, DDoS, DoS, Recon, Spoofing, Mirai) with the true labels in the last three columns, so the Bulk CSV page shows the accuracy by itself. No row is in the 150k sample, the demo hold-out, `unseen_flows.csv` or `unseen_blind.csv`, and there are no duplicates. Rebuild it with `python scripts/make_blind_unseen.py MIRROR_ZIP --name unseen_set2 --labelled --per-class 250 --seed 29`.

## What this does not show

* The rows come from the **same recording campaign** as the training data. Near-identical flows from the same
  capture can remain, so this is not validation on an independent dataset (level D in `WRITEUP.md`, still not done).
* The IAT warning in `AUDIT.md` still applies: the 82.6 % of the IAT-free model shows how much the result leans on it.
* Web and BruteForce could not be tested.

To test on genuinely different data, a dataset with the same 46 CICIoT2023 features from another network or recording
session is needed. Other IoT datasets (IoT-23, TON_IoT, Edge-IIoTset) use different features and cannot be scored by
these models without re-extracting the 46 features from their packet captures.
