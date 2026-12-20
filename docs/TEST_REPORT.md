# IoTShield: independent test report

**What this is.** The saved, trained models were re-tested in a fresh Google Colab session using
`notebooks/IoTShield_Colab_Test.ipynb` (script `scripts/colab_evaluate.py`). Nothing was retrained and no stored
result table was read: every number below was computed in that session on the 3,001 held-out flows in
`data/demo/holdout_traffic.csv` (480 benign, 2,521 attacks). The raw output is in `results/colab_verification/`.

**Environment of the run.** Linux-6.6.159+-x86_64-with-glibc2.39, Python 3.13.18, scikit-learn 1.10.0,
numpy 2.4.6, pandas 2.2.3. A separate run on the build machine (numpy 2.5.3, pandas 3.0.5)
gave **identical** accuracy, per-class results, confusion matrices and noise-test values in all 14 result files
(only timings differ), so the numbers do not depend on the library versions or the machine.

## 1. The models are trained

Each saved file holds learned parameters:

| Model | Learned parameters |
|---|---|
| RandomForest-small | RandomForestClassifier: 3 trees, 1,533 nodes |
| DecisionTree-pruned | DecisionTreeClassifier: 409 nodes |
| MLP | MLPClassifier: 5,248 weights, 66 epochs |
| DecisionTree | DecisionTreeClassifier: 11,125 nodes |
| GaussianNB | GaussianNB: class means (8, 46) |
| RandomForest-small (no IAT) | RandomForestClassifier: 3 trees, 1,533 nodes |

## 2. Accuracy of all six models on flows never used for training

| Model | Size (KB) | 8-class accuracy % | Macro-F1 % | Attack vs normal % | Attacks caught % | False alarms % | Median ms/flow |
|---|---|---|---|---|---|---|---|
| RandomForest-small | 74.2 | 92.2 | 87.7 | 96.3 | 97.4 | 9.4 | 0.79 |
| DecisionTree-pruned | 22.7 | 92.2 | 87.8 | 95.8 | 97.2 | 11.2 | 0.27 |
| MLP | 56.2 | 92.0 | 86.8 | 96.1 | 97.3 | 10.6 | 0.91 |
| DecisionTree | 215.6 | 91.5 | 85.7 | 96.0 | 97.8 | 13.3 | 0.26 |
| GaussianNB | 7.0 | 56.2 | 49.3 | 84.3 | 88.5 | 37.7 | 0.60 |
| RandomForest-small (no IAT) | 86.0 | 80.0 | 67.6 | 92.5 | 94.4 | 17.3 | 0.77 |

Default model (RandomForest-small, 74.2 KB): **92.20 %** of the 8-class decisions are right, macro-F1 **87.68 %**,
**97.42 %** of attacks are flagged and **9.38 %** of normal flows raise a false alarm. The stored 5-split mean macro-F1 is
87.8 %, so the held-out result is consistent with the benchmark. GaussianNB fails (56.2 %) and is not
recommended. The latency column was measured on a shared Colab CPU: the median is under the 1 ms budget,
the 95th percentile of the default model is 1.09 ms, so the budget holds at the median, not at every flow.

## 3. Per-class results (default model)

| Class | Flows | Precision % | Recall % | F1 % |
|---|---|---|---|---|
| Benign | 480 | 87.0 | 90.6 | 88.8 |
| DDoS | 480 | 100.0 | 100.0 | 100.0 |
| DoS | 480 | 99.8 | 99.8 | 99.8 |
| Recon | 480 | 82.2 | 88.3 | 85.1 |
| Web | 80 | 88.0 | 55.0 | 67.7 |
| BruteForce | 41 | 100.0 | 61.0 | 75.8 |
| Spoofing | 480 | 85.2 | 84.0 | 84.6 |
| Mirai | 480 | 100.0 | 99.4 | 99.7 |

Flood attacks (DDoS, DoS, Mirai) are caught almost perfectly. Web and BruteForce have the lowest recall; they
are rare (80 and 41 flows): Web flows are mostly mistaken for Recon (19) and Spoofing (13), BruteForce flows mostly for Recon (13).

Confusion matrix:

| True \ predicted | Benign | DDoS | DoS | Recon | Web | BruteForce | Spoofing | Mirai |
|---|---|---|---|---|---|---|---|---|
| Benign | 435 | 0 | 0 | 17 | 1 | 0 | 27 | 0 |
| DDoS | 0 | 480 | 0 | 0 | 0 | 0 | 0 | 0 |
| DoS | 0 | 0 | 479 | 0 | 0 | 0 | 1 | 0 |
| Recon | 28 | 0 | 0 | 424 | 3 | 0 | 25 | 0 |
| Web | 4 | 0 | 0 | 19 | 44 | 0 | 13 | 0 |
| BruteForce | 1 | 0 | 0 | 13 | 0 | 25 | 2 | 0 |
| Spoofing | 32 | 0 | 0 | 43 | 2 | 0 | 403 | 0 |
| Mirai | 0 | 0 | 1 | 0 | 0 | 0 | 2 | 477 |

## 4. Explanations, validation, noise

* Explanations: for one flow of each class, bias + sum of feature contributions equals the model's probability
  to machine precision (`explanations add up exactly: True`).
* A file with a missing required column is rejected with a clear message (`True`).
* Noise test (8-class accuracy, default model, noise as a share of each feature's standard deviation, seed 0):

| Noise added to | 0 % (clean) | 1 % | 5 % | 10 % | 25 % |
|---|---|---|---|---|---|
| IAT only | 92.2 | 55.0 | 51.9 | 51.0 | 50.9 |
| All features except IAT | 92.2 | 87.6 | 84.1 | 80.9 | 74.3 |
| All features | 92.2 | 53.1 | 47.1 | 44.1 | 38.9 |
| All features, relative jitter | 92.2 | 58.1 | 53.3 | 51.6 | 45.5 |

Shifting **only IAT** by 1 % of its spread drops accuracy from 92.2 % to 55.0 %, while shifting all the other
features by the same amount drops it only to 87.6 %. Without IAT the model scores 67.6 % macro-F1 (80.0 % accuracy).

## 5. What this does and does not show

* **Shown:** the models are trained, load, and reproduce the reported accuracy on held-out flows; the
  explanations are exact; the result is machine-independent.
* **Not shown:** performance on a different network or dataset. The held-out flows come from the same recording
  as the training data. The IAT feature behaves almost like a capture identifier (`docs/AUDIT.md`), and the noise
  test above supports that concern without proving it, so **88 % macro-F1 is an upper bound for a new network,
  not an expected field result.** No test on real gateway hardware was done.
