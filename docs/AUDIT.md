# IoTShield: technical audit

This audit asks one question: **can the reported numbers be trusted, and what do they
actually measure?** Everything below is computed by `scripts/audit.py` from the shipped
data, splits and models. Nothing was retrained and no result was changed. The raw output is
in `results/audit.json` and `results/audit_*.csv`. A page that shows it is kept for the report in
`app/research/data_audit.py`; it is not in the operational app.

Re-run it with:

```bash
python scripts/audit.py            # about 5 minutes
python scripts/audit.py --fast     # skips the slowest checks
python scripts/audit.py --only 1 5 # only sections 1 and 5
```

## 1. Verdict in one paragraph

The experiments are **clean in the narrow sense**: no row is in both training and test,
feature selection and preprocessing are fitted on training rows only, every reported metric
can be regenerated exactly, and the shipped models are freshly trained scikit-learn
estimators. The weakness is the **evaluation design**. With random row splits, the
inter-arrival-time feature (IAT) behaves almost like a *capture identifier*, so the headline
87.8 % macro-F1 very probably overstates how well the model would do on a network it has
never seen. This audit cannot say by how much: stress tests that hold out whole IAT buckets give
43 % to 62 %, but those tests are themselves harsh and confounded, so the honest statement is
"somewhere between roughly 43 % and 88 %". No methodological *error* (a bug that changes the
numbers) was found, so **no model was retrained**; the claims were corrected instead.

## 2. Checks that passed

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | Train and test rows are disjoint | Pass | 0 shared row indices in all 5 splits; train + test = 150,000 rows |
| 2 | Class shares are the same in train and test | Pass | largest gap in any label share 2.5e-5 (stratified on the 34 labels) |
| 3 | No exact duplicates in the sample | Pass | 0 duplicated feature vectors among the 150,000 rows (2,137 were removed before sampling) |
| 4 | No test row is identical to a training row | Pass | 0 in every split. (Rounded to 3 decimals, 11 to 15 test rows per split match a training row; ignoring IAT, 340 to 372 do. See section 3.) |
| 5 | Demo hold-out was never trained on | Pass | 3,001 demo rows: 0 in split-0 training rows, all 3,001 in split-0 test rows |
| 6 | Mutual information uses training rows only | Pass | recomputed on training rows it matches the stored scores (max difference 2e-16); computing it on all rows would differ by up to 0.017 and change the ranking slightly |
| 7 | Preprocessing is fitted on training rows only | Pass | stored medians equal the training medians, not all-rows medians; refitting after multiplying the test rows by 1000 and adding 7 changes no prediction; `run_experiments.py` fits on `X[tr]` and scores `X[te]` |
| 8 | Metrics reproduce | Pass | 30 configurations retrained from scratch on split 0 match `results/runs.csv` (largest difference 1.1e-16); `summary.csv` recomputes from `runs.csv` (2e-13); 96 confusion matrices agree with the reported accuracy (2e-16); pooled-confusion macro-F1 0.877684 equals the reported 0.877684 |
| 9 | Tuning did not use the test rows it is judged on | Pass, with a caveat | hyper-parameters were tuned on an inner 80/20 split of split-0 *training* rows. Split-0 macro-F1 minus the mean of splits 1 to 4 is -0.0008 for the pruned tree and the small forest (no optimism), -0.0034 for the forest, +0.0023 for the MLP |
| 10 | Shipped models are real and fresh | Pass | 6 bundles, created 2026-12-19 12:56:37, "trained on CICIoT2023 150k sample, split 0 training rows (120,000)", plain scikit-learn estimators |

"Trained from scratch on the 150k sample" means **120,000 training rows per split** (80 % of
150,000). The other 30,000 rows are the test set of that split.

## 3. Concerns (genuine, and not hidden)

### 3.1 IAT behaves like a capture identifier

IAT (inter-arrival time) takes 145,348 distinct values, but they sit on three levels:
about 0, about 0.83e8 and about 1.67e8.

* The 0.83e8 level holds 99.9 % of DDoS, DoS and Mirai rows and about 11.6 % of Recon, and
  never occurs for Benign, Web, BruteForce or Spoofing.
* Non-flood classes split roughly 50/50 between about 0 and about 1.67e8.
* The level is predictable from Weight, Number and Rate with 99.97 % accuracy (a depth-3
  tree), so it is a property of the *capture/extraction process*, not a mystery.
* A decision tree of depth 4 using **IAT only** reaches 80.1 % accuracy and 61.1 % macro-F1
  on the 8 classes (binary accuracy 92.1 %). The majority-class baseline is 16 %.

### 3.2 The gain comes from fine IAT values, not from its three levels

Split-0 macro-F1, 8 classes (pruned tree / small forest / full forest):

| IAT treatment | DT-pruned | RF-small | RF |
|---|---|---|---|
| raw IAT (as shipped) | 0.875 | 0.877 | 0.868 |
| IAT removed | 0.676 | 0.659 | 0.711 |
| IAT coarsened to its 3 levels | 0.676 | 0.659 | 0.709 |
| IAT, Number and Weight removed | 0.675 | 0.657 | 0.710 |

Coarsening IAT to its three levels gives the **same** score as dropping it. So the roughly
20-point gain is carried by IAT's *fine-grained* values. Those fine values identify which
part of the recording a flow came from:

| IAT bucket width | Buckets | Label purity inside a bucket |
|---|---|---|
| 1e6 | 42 | 0.307 |
| 1e5 | 130 | 0.600 |
| 1e4 | 252 | 0.775 |

(Chance, from shuffled labels: about 0.16.) Knowing a flow's IAT bucket tells you its
34-way label with 77.5 % purity at 1e4 resolution. The **cause is not verified**. The
original release has 169 capture files and 252 buckets, which is only a suggestive
coincidence, so it is stated as a hypothesis, not a finding.

### 3.3 Counterfactual on the shipped model

Changing only IAT on held-out flows of the shipped small forest (out of distribution, because
IAT and Weight then disagree, so read it as a sensitivity probe, not an accuracy estimate):

| Change | Result | Baseline |
|---|---|---|
| Flood flows, IAT set to 0 | 99.7 % still flagged, but only 64.7 % get the right class | 99.8 % right class |
| Benign flows, IAT set to 0.83e8 | 99.9 % flagged malicious | 8.8 % false-alarm rate |
| Non-flood attacks, IAT set to 0.83e8 | 12.3 % right class | 84.0 % |

### 3.4 Blocked cross-validation (a harsh lower bound)

Folds were built so that all rows of one IAT bucket (252 groups) stay together
(`StratifiedGroupKFold`, 5 folds). Macro-F1, 8 classes:

| Model | IAT, blocked | no IAT, blocked | IAT, random | no IAT, random |
|---|---|---|---|---|
| DT-pruned | 0.618 | 0.434 | 0.877 | 0.679 |
| RF-small | 0.614 | 0.456 | 0.879 | 0.671 |

Groups per class: Benign 3, BruteForce 3, Spoofing 5, Web 5, Recon 18, DoS 40, DDoS 69,
Mirai 122. Classes with only a few buckets lose most of their training data when a bucket is
held out, so this is **a lower bound that is confounded with data starvation**, not an
estimate of real-world performance. It is reported because it points in the same direction as
every other test: random row splits are too kind.

### 3.5 Other findings

* **Near-duplicates.** Only 282 rows (0.19 %) are label-ambiguous on the other 45 features,
  so IAT is not needed to resolve identical rows. But 28.9 % of test rows have a training
  neighbour within 0.05 standard deviations on those 45 features (median test-to-train
  distance 0.262, train-to-train 0.305), which is what random row splits of bursty traffic
  produce.
* **Default model was picked on the same splits that are reported.** 16 candidates met the
  edge budget; the winner (RF-small, all features, 0.8777 ± 0.0012) beat the pruned tree
  (0.8760 ± 0.0022) by less than the noise. The optimism from selecting the best of 16 is
  probably small but was not measured.
* **Random row splits.** The data has no capture or session identifier, so a
  session-grouped split was impossible. The blocked CV above is the nearest substitute.
* **Subset.** The mirror holds 7,845,673 rows, about 16.8 % of the full release.
* **No hardware test.** Latency and RAM come from Python/scikit-learn on a cloud CPU; RAM is
  the Python heap only.
* **Shipped metrics label.** The metrics stored inside a model bundle are 5-split means,
  while the shipped pipeline is the split-0 model.

## 4. Decision: why nothing was retrained

The brief was: if a genuine methodological *error* is found, explain it before retraining.
No such error exists: nothing leaks between train and test, and every number regenerates.
The problem is the **validity of the evaluation design plus one feature**, and retraining the
same models on the same splits cannot fix that. Replacing the splits would change every
reported number and would still lack capture identifiers. So the existing models and results
were **kept exactly as they are**, and what changed is the *claims*:

* the dashboard carries a notice about IAT and the sidebar **About this detector** note states it;
* the **Explain prediction** window warns when IAT is one of the top reasons for a decision;
* the evidence above is in `results/audit*.{json,csv}` and in the report-only page
  `app/research/data_audit.py`;
* `randomforest_small__all__no_iat` stays in the app so the effect is visible (macro-F1
  66.9 %, false-alarm rate 18.5 %). It is called the *IAT-free variant*, **not** a
  "leakage-robust" model: it removes one shortcut, it does not prove generalisation;
* the README, write-up, demo guide and viva guide state the stress-test range (43 % to 62 %)
  next to the 88 % headline.

## 5. What would settle it

1. Obtain the per-file capture identifier (the 169 original CSVs) and re-split by capture.
2. Test on a different dataset or a different recording session of the same testbed.
3. Check whether IAT is an artefact of the feature-extraction script (inspect the PCAP-level
   timing of one class).

None of these could be done here: the sample kept no row order or capture identifier.

---

## 6. Independent re-test (Colab notebook): perturbation sensitivity

`notebooks/IoTShield_Colab_Test.ipynb` (script: `scripts/colab_evaluate.py`) reloads the shipped models and
scores the 3,001 held-out flows from scratch. Accuracy matches the app (92.20 % on 8 classes for the default
model) and is identical with pandas 2.2 / numpy 2.2 and with pandas 3.0 / numpy 2.5. Its **noise test** adds
random noise to the held-out flows (seed 0, default model, 8-class accuracy; clean = 92.2 %):

| Noise added | 1 % | 5 % | 10 % | 25 % |
|---|---|---|---|---|
| IAT only (share of its standard deviation) | 55.0 | 51.9 | 51.0 | 50.9 |
| All features except IAT (same) | 87.6 | 84.1 | 80.9 | 74.3 |
| All features (same) | 53.1 | 47.1 | 44.1 | 38.9 |
| All features, relative jitter (x · (1 + level · N)) | 58.1 | 53.3 | 51.6 | 45.5 |

**Reading.** Moving *only the IAT value* by 1 % of its spread cuts accuracy from 92 % to 55 %, and most
of the lost flows are benign flows called attacks (false-alarm rate 9 % to 77 %). The other 45 features
tolerate the same noise much better (87.6 %). The model therefore relies on the exact IAT value, which fits
the concern in section 3 that IAT acts like a capture identifier. It does **not** prove that, and
the test is harsh: IAT has a very large spread, noise can create values that never occur in real traffic,
and a model may be fragile for other reasons. It is one more reason to treat 87.8 % macro-F1 as an
upper bound for a new network, not as expected field performance.
