# IoTShield: a lightweight intrusion detector for IoT networks

Technical write-up. All numbers are from `results/` and are reproduced in
[results_tables.md](results_tables.md); the code that produced them is in `scripts/`.

## 1. Problem and goal

IoT devices (cameras, sensors, smart plugs) are easy targets for DDoS, Mirai-style
botnets and spoofing, and have little memory or CPU. A detector for an edge gateway
therefore has to be small and fast as well as accurate. The goal was a detector whose
compressed model is under **100 KB**, answers in under **1 ms per flow**, and detects
attacks at around 99 %. The first two were met; the third was met only for the
high-volume attack classes (section 5).

## 2. Data

**Dataset.** CICIoT2023 (Neto et al., 2023): 105 IoT devices, 33 attacks in 7 groups
plus benign traffic, 46 numeric features per flow record, 46.7 M records in the full
release. The 33 attacks plus benign are grouped into the 8 classes of the task:
Benign, DDoS, DoS, Recon, Web, BruteForce, Spoofing, Mirai (mapping in
`iotshield/config.py`).

**What was actually used.** The full release is hundreds of gigabytes of PCAP and CSV.
The experiments use a public mirror of the original 46-feature release that holds
**7,845,673 records, about 16.8 % of the full release**, with all 34 labels present
(smallest: Uploading_Attack, 208 rows). Its mix: DDoS 72.8 %, DoS 17.3 %, Mirai 5.6 %,
Benign 2.4 %, Spoofing 1.0 %, Recon 0.8 %, Web 0.05 %, BruteForce 0.03 %.

**Cleaning.** The loader drops rows with infinite or missing values and exact
duplicates, and drops rows whose features match a row with a different label. On this
mirror: 0 infinite, 0 missing, 2,137 exact duplicates removed from the 235,970
candidate rows, 0 label conflicts.

**Sample (150,000 rows).** The 150,000 rows are shared evenly over the 8 classes; a class
with fewer clean rows gives up the difference (Web has 3,982, BruteForce 2,058, the
others about 23,994 each). Inside each class the quota is spread over the original
labels in proportion to their size with a floor of 500 rows, so small attack types such
as DDoS-SlowLoris are still represented. Every one of the 34 labels is present.

**Splits.** Five 80/20 splits with seeds 0–4, stratified on the 34-way label.
The same five splits are used for every model, task and feature set.

## 3. Method

```
FeatureSelector (mutual information, top-k)  ->  Preprocessor  ->  model
```

* **Tasks.** Binary (benign vs malicious) and 8-class.
* **Models.** Gaussian Naive Bayes, decision tree, **pruned decision tree**, random forest
  (100 trees), **small random forest**, MLP (64-32, early stopping).
* **Feature reduction.** Mutual information is estimated on 30,000 random training rows of
  each split (never on test rows), and the top 20, 15 or 10 features are kept. This is
  compared with all 46 features. Across the 5 splits the top-10 set is identical for 9 of
  10 features.
* **Pruning.** The pruned tree uses cost-complexity pruning with the largest `ccp_alpha`
  whose validation macro-F1 is within 0.002 of the best. The small forest is the best
  validation macro-F1 among 3/5/10 trees x 64/128/256/512 leaves whose compressed
  pipeline is at most 100 KB; the winner was 3 trees of at most 256 leaves. Both were
  tuned on an inner validation split of split 0's training rows. A first attempt that
  capped depth instead of leaves reached at most 0.75 validation F1 within the 100 KB
  budget (against 0.88 for the leaf-budget form), so the leaf-budget form was used.
* **Preprocessing per model.** Trees: none. Naive Bayes: signed `log1p` and standardising.
  MLP: a 100-point quantile map to a normal (with log scaling the MLP reached 0.69
  macro-F1 on split 0; with the quantile map 0.87).
* **IAT ablation.** Every configuration is run twice, with all features and with the IAT
  feature excluded (45 features), for reasons given in section 5.2.
* **Metrics.** Accuracy, macro precision, macro recall, macro-F1, false positive rate and
  ROC-AUC, mean ± std (sample std) over the 5 splits. **FPR** is the share of benign flows
  flagged as any attack, for both tasks. Per-class recall, confusion matrices (summed over
  splits) and ROC curves (split 0) are also stored.
* **Efficiency (single thread, split-0 models).** Size: the whole pipeline saved with
  joblib (zlib level 3). Latency: `predict_proba` on one 1x46 row, 300 calls after warm-up,
  median and 95th percentile. Throughput: 10,000-row batch. RAM: Python heap held by the
  loaded model (`tracemalloc`). Training time: single thread, mean over splits.
* **Machine.** Linux x86-64 cloud container, 4 vCPUs, Python 3.13, scikit-learn 1.10.

## 4. Results

### 4.1 Eight classes, all 46 features

| Model | Accuracy % | Precision % | Recall % | Macro-F1 % | FPR % | ROC-AUC |
|---|---|---|---|---|---|---|
| GaussianNB | 56.87 ± 0.81 | 70.77 ± 6.56 | 54.87 ± 0.41 | 48.48 ± 0.31 | 29.51 ± 7.09 | 0.9128 ± 0.0009 |
| DecisionTree | 91.76 ± 0.16 | 86.06 ± 0.43 | 86.03 ± 0.08 | 86.04 ± 0.20 | 13.29 ± 0.20 | 0.9242 ± 0.0004 |
| DecisionTree-pruned | 92.52 ± 0.17 | 91.97 ± 0.54 | 85.03 ± 0.34 | 87.60 ± 0.22 | 9.36 ± 0.47 | 0.9908 ± 0.0006 |
| RandomForest | 92.78 ± 0.11 | 92.71 ± 0.20 | 84.15 ± 0.31 | 87.12 ± 0.26 | 7.79 ± 0.34 | 0.9913 ± 0.0003 |
| RandomForest-small | 92.70 ± 0.06 | 92.50 ± 0.35 | 85.03 ± 0.22 | 87.77 ± 0.12 | 8.69 ± 0.16 | 0.9927 ± 0.0003 |
| MLP | 92.58 ± 0.19 | 90.75 ± 0.87 | 84.51 ± 0.24 | 86.84 ± 0.40 | 7.91 ± 1.12 | 0.9924 ± 0.0003 |

### 4.2 Cost

| Model | Size KB | Latency p50 ms | p95 ms | Flows/s (batch) | RAM KB | Train s |
|---|---|---|---|---|---|---|
| GaussianNB | 7.0 | 0.229 | 0.268 | 780,891 | 33 | 0.35 |
| DecisionTree | 215.6 | 0.090 | 0.118 | 4,555,655 | 1,763 | 1.70 |
| DecisionTree-pruned | 22.7 | 0.097 | 0.122 | 5,104,549 | 88 | 1.75 |
| RandomForest | 36,240.7 | 4.295 | 4.490 | 47,393 | 277,208 | 20.26 |
| RandomForest-small | 74.2 | 0.337 | 0.386 | 2,363,295 | 276 | 3.23 |
| MLP | 56.2 | 0.378 | 0.414 | 309,016 | 206 | 21.45 |

![trade-off](figures/tradeoff_multiclass_all.png)

* **Pruning pays.** The pruned tree is 9.5x smaller than the unpruned one (22.7 vs 215.6 KB)
  and 1.6 points *better* in macro-F1 (87.60 vs 86.04), presumably because the unpruned tree
  overfits (pruning was not isolated from the other differences).
* **The small forest versus the full forest.** 488x smaller (74.2 vs 36,241 KB), 12.7x
  faster per flow, and 0.65 points higher macro-F1. The full forest here is the untuned
  scikit-learn default (100 trees, no leaf limit), so the comparison is "default versus
  tuned for size", not an equal-effort comparison.
* **The pruned tree and the small forest are statistically close** (87.60 ± 0.22 vs
  87.77 ± 0.12). The fixed selection rule (best macro-F1 within 100 KB and 1 ms) picked the
  forest; the pruned tree is 3.3x smaller and 3.5x faster for 0.17 points less, and is the
  better choice where either budget is tighter.
* **Naive Bayes does not work on these features** (48 % macro-F1). The likely reason (not tested)
  is that the features are strongly non-Gaussian and correlated, which breaks its assumptions.

### 4.3 Feature reduction

Macro-F1 %, 8-class (mean ± std over 5 splits):

| Model | All 46 | Top 20 | Top 15 | Top 10 |
|---|---|---|---|---|
| DecisionTree | 86.04 ± 0.20 | 85.01 ± 0.47 | 83.22 ± 0.18 | 81.68 ± 0.31 |
| DecisionTree-pruned | 87.60 ± 0.22 | 86.75 ± 0.18 | 86.07 ± 0.27 | 85.16 ± 0.31 |
| RandomForest | 87.12 ± 0.26 | 87.51 ± 0.36 | 86.26 ± 0.31 | 85.69 ± 0.32 |
| RandomForest-small | 87.77 ± 0.12 | 86.94 ± 0.18 | 86.10 ± 0.20 | 85.30 ± 0.27 |
| MLP | 86.84 ± 0.40 | 86.48 ± 0.36 | 85.15 ± 0.34 | 84.47 ± 0.83 |

![feature reduction](figures/f1_vs_features.png)

* Going from 46 to 10 features costs the pruned tree and the small forest **2.4 and 2.5
  macro-F1 points**, and raises the benign false-alarm rate from 9.4 to 15.0 % and from
  8.7 to 13.4 %. The binary task loses much less (about 0.4 points).
* **Feature reduction does not make tree models smaller or faster.** Size and latency of the
  pruned tree and small forest are flat across feature sets (22.7 to 16.5 KB; 0.34 ms at
  every size for the forest), because both are set by the number of nodes, not by the number
  of inputs. It does shrink the MLP (56 to 34 KB, 0.378 to 0.163 ms). The real saving is
  upstream: a gateway only has to compute 10 of the 46 features. That saving was not measured.
* Naive Bayes in the binary task *improves* with fewer features (37.6 % to 74.0 % macro-F1),
  consistent with its independence assumption being less violated, but it stays far below
  every other model.

### 4.4 Per-class recall (%), all features

| Model | Benign | DDoS | DoS | Recon | Web | BruteForce | Spoofing | Mirai |
|---|---|---|---|---|---|---|---|---|
| DecisionTree-pruned | 90.6 | 99.8 | 99.8 | 88.0 | 59.2 | 57.4 | 85.6 | 99.8 |
| RandomForest | 92.2 | 99.7 | 99.8 | 88.9 | 51.0 | 55.4 | 86.6 | 99.7 |
| **RandomForest-small** | 91.3 | 99.8 | 99.8 | 88.0 | 57.7 | 57.5 | 86.3 | 99.8 |
| MLP | 92.1 | 99.7 | 99.9 | 88.4 | 53.5 | 57.6 | 85.1 | 99.9 |

![per-class recall](figures/per_class_recall.png)
![confusion matrix](figures/confusion_default.png)

The three high-volume attack classes are detected at 99.7 to 99.9 % by every tree model and
the MLP. The errors are in the stealthy classes. From the confusion matrix of the default
model, Web flows are mistaken for Recon (22 %) and Spoofing (17 %); brute-force flows for
Recon (24 %) and Spoofing (10 %); and 6 to 8 % of Recon, brute-force and spoofing flows are
called benign.

### 4.5 Binary task

| Model | Accuracy % | Macro-F1 % | FPR % | ROC-AUC | Size KB | Latency ms |
|---|---|---|---|---|---|---|
| DecisionTree-pruned | 96.30 ± 0.04 | 93.13 ± 0.10 | 11.37 ± 0.58 | 0.9897 | 10.4 | 0.110 |
| RandomForest | 96.76 ± 0.07 | 93.91 ± 0.12 | 11.24 ± 0.23 | 0.9921 | 14,235 | 3.969 |
| RandomForest-small | 96.52 ± 0.07 | 93.50 ± 0.13 | 11.38 ± 0.37 | 0.9907 | 83.7 | 0.485 |
| MLP | 96.41 ± 0.16 | 93.28 ± 0.33 | 11.89 ± 1.61 | 0.9919 | 54.2 | 0.295 |

Binary accuracy looks high because 84 % of the sample is malicious; macro-F1 and the
**11 % false-alarm rate** are the informative figures. Benign flows are the hard part of
the binary task: they are the minority and overlap with the stealthy attacks.

![binary ROC](figures/roc_binary.png)

## 5. What the results do and do not show

### 5.1 The "99 %" claim

It holds for DDoS, DoS and Mirai (99.8 % recall each) and for nothing else. Overall
accuracy is 92.7 % and macro-F1 87.8 % on a class-balanced sample.

On **further rows of the same dataset** (CICIoT2023's test file, class mix as recorded; 22,037
rows after removing every row whose 46 feature values also occur in the development sample),
accuracy of the default model is **99.50 %**, macro-F1 over the six classes present is 91.42 %
and the false-alarm rate is **11.48 %**. DDoS is 74 % of that sample, so the 99.5 % reflects the
floods. This is how a "99 % accuracy" figure can coexist with a one-in-nine false-alarm
rate on benign traffic. Web and brute force are absent from that check: the development
sample already holds every Web and brute-force row of the source, so none were left to
test on. Only exact duplicates were removed, so near-identical flows from the same capture can
remain: this is **not** validation on an independent dataset.

### 5.1a Levels of evidence

| Level | Data | Default model | Independent of the development data? |
|---|---|---|---|
| A. Benchmark | five seeded random 80/20 splits of the 150,000-row sample | macro-F1 87.77 ± 0.12 %, accuracy 92.70 % | No: same sample, same recordings |
| B. Held-out re-test | 3,001 split-0 test rows (never trained on), re-run on Google Colab; see `TEST_REPORT.md` | macro-F1 87.68 %, accuracy 92.20 % | No: same recordings |
| C. Extra rows, same dataset | 22,037 further CICIoT2023 rows, exact duplicates of sample rows removed | accuracy 99.50 %, macro-F1 91.42 % (6 classes), false alarms 11.48 % | Partly: new rows, same recording campaign |
| D. Independent external dataset | a different dataset, testbed or capture session | **not performed** | Yes, but missing |

Only level D would show how the detector behaves on another network. Levels A to C all measure
the same data distribution, and section 5.2 explains why they probably overstate it.

### 5.2 IAT

Mutual information ranks inter-arrival time (IAT) first by a wide margin (1.60 nats against
0.97 for the next feature). Plotting it shows why: it takes three near-constant values
(about 0, 0.83x10^8 and 1.67x10^8) that line up with the traffic groups, with DDoS, DoS and
Mirai almost entirely at 0.83x10^8.

![IAT bands](figures/iat_bands.png)

This looks like an artefact of how the data was captured or the features extracted rather
than behaviour a detector on another network could rely on, **but that cause was not
verified**. Excluding IAT:

| | 8-class macro-F1 % | 8-class FPR % | Binary macro-F1 % | Binary FPR % |
|---|---|---|---|---|
| RandomForest-small, with IAT | 87.77 | 8.69 | 93.50 | 11.38 |
| RandomForest-small, without | 66.87 | 18.52 | 87.19 | 21.50 |
| RandomForest (100), without | 71.46 | 15.18 | 87.93 | 21.60 |

Without IAT, DDoS and DoS recall falls from 99.8 % to 78 to 85 %, and Web and brute-force
recall to 12 to 25 %. A "no IAT" detector is shipped (`randomforest_small__all__no_iat`) so
the app can show the difference; the headline results above all include IAT, as the task
specified all 46 features. A deployment should assume the lower figures until IAT is shown
to be reproducible on the target network.

**Audit follow-up** (`scripts/audit.py`, full detail in [AUDIT.md](AUDIT.md)). No train/test
overlap, no duplicates across the split, train-only fitting and exact reproduction of 30
retrained configurations were all confirmed. The audit also showed that coarsening IAT to its
three levels gives the same macro-F1 as removing it (0.66 to 0.71 against 0.87 with raw IAT),
that 1e4-wide IAT buckets predict the 34-way label with 77.5 % purity (chance 0.16), and that
holding out whole IAT buckets gives 61 % to 62 % macro-F1 with IAT and 43 % to 46 % without
(a harsh lower bound confounded with class starvation). IAT therefore behaves like a
capture identifier; the reason was not verified. The headline numbers are unchanged but
should be read as an upper estimate for unseen networks.

![IAT ablation](figures/iat_ablation.png)

### 5.3 Threats to validity

* **Random row splits.** Flows from the same capture fall on both sides of every split, so
  near-duplicate rows can appear in train and test. Results are probably optimistic. A
  session-level split was not possible because the data carries no session identifier.
* **Subset of the dataset.** About 16.8 % of the full release was available; rare classes
  (Web, brute force) have few rows and noisy recall.
* **Hyperparameter reuse.** The pruned tree and small forest were tuned on split 0's
  training rows and applied to all five splits, so splits 1 to 4 test sets overlap split-0's
  tuning data. Only two hyperparameters were tuned, which limits the effect.
* **Timing.** Measured on a cloud CPU with scikit-learn and a Python interpreter, one thread.
  Inside the Streamlit app single predictions were observed at about 0.6 to 1.0 ms (server
  overhead, first-call effects), against a 0.337 ms median in the isolated benchmark. Nothing was run on gateway
  hardware (a Raspberry Pi class CPU would be several times slower). The 74 KB model is small
  but Python, NumPy and scikit-learn are not; a real gateway would export the trees to C or
  ONNX.
* **RAM** is the Python heap of the loaded model, not process memory.
* **Feature extraction cost is not included.** Latency is model inference on precomputed
  features; computing the 46 flow features from packets is a separate cost.

## 6. The application

The operational app has five pages (README table): Dashboard, Single prediction, Bulk CSV, Traffic replay and
Detection logs. The research views (model comparison, global explainability, data audit) were moved out of the
app to `app/research/` because they belong to this report, not to an intrusion-detection tool. Design points
worth noting:

* Every prediction goes through one `Detector` and is logged to SQLite with its source
  (single, bulk, replay), so the dashboard and logs reflect everything the app did.
* Bulk scoring checks that the columns the selected model needs are present, treats
  non-numeric cells as missing, fills missing or infinite values with training medians and
  reports each of these before scoring. Extra columns are kept in the output.
* Explanations are exact for trees and forests: the path decomposition of a tree prediction
  sums to the predicted probability (tested). For Naive Bayes and the MLP the page uses
  occlusion (feature set to its training median) and labels the method. The explanation is not a
  separate page: **Explain prediction** is available on every prediction (single result, selected bulk
  row, paused replay flow, selected log row) and shows the record ID, source file and row, actual and
  predicted class, confidence, threat score, severity, feature values, the features that moved that
  record's score and a short reason. The logger stores each row's feature values and a reference
  (file and row) so a logged prediction can be explained later.
* Traffic replay and the sample buttons use only rows from the split-0 test set, which the
  shipped models never saw (checked: no overlap with split-0 training rows).

## 7. Testing

61 pytest tests: label mapping and cleaning, allocation of the sample, splits (stratified,
disjoint, seeded), the three preprocessing modes, the selector, every model, the FPR
definition on a known confusion matrix, aggregation, the profiler, input validation, exact
tree and forest explanations, the SQLite logger, the shipped models meeting the size and
latency budget, severity bands, the audit file, the explanation arithmetic (bias plus contributions equals the probability, for benign and attack
records), the logger's stored features and its migration of older databases, and the five pages (plus the
report-only research pages) rendering without error through Streamlit's `AppTest`. The app was also driven in Chromium and every page was inspected.
Bugs found by this process and fixed: a pandas 3 `groupby.apply` that dropped the `group`
column from the demo file, truncated metric cards, and overlapping chart labels.

## 8. Conclusions

* A 74 KB random forest answers in 0.34 ms and reaches 87.8 % macro-F1 and 92.7 % accuracy
  on eight classes, with 99.8 % recall on DDoS, DoS and Mirai. A 23 KB pruned tree is within
  noise of it and three times faster.
* Pruning and a leaf budget beat both raw size and raw accuracy here: the compact models
  matched or exceeded the unconstrained ones.
* Reducing to 10 features costs about 2.5 macro-F1 points and does not shrink tree models.
* The headline accuracy depends heavily on one feature (IAT) and on the class mix, and the
  stealthy attack classes remain the open problem. These, not the flood classes, are where
  further work should go: session-level validation, a check of IAT on other captures, and a
  benchmark on gateway hardware.
