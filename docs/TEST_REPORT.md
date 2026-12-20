# IoTShield: held-out re-test and verification report

**Scope in one sentence.** This report re-tests the saved, trained models on **held-out flows of CICIoT2023**
(Google Colab) and records the automated unit-test results. It is **not** a validation on an independent
external dataset: none was used (section 2).

## 1. Summary

* The models are trained: every saved file holds learned parameters (section 4).
* Default model (RandomForest-small, 74.2 KB) on 3,001 held-out flows: **92.20 %** 8-class accuracy, macro-F1
  **87.68 %**, **97.42 %** of attacks flagged, **9.38 %** false alarms. The 5-split benchmark gives macro-F1
  87.77 ± 0.12 % and accuracy 92.70 %: consistent (section 3.1).
* Flood attacks (DDoS, DoS, Mirai) are caught at 99.4 to 100 %; Web and BruteForce only 55 % and 61 %.
* Explanations add up exactly to the model's probability; a missing column is rejected.
* All 61 automated unit tests pass on Python 3.13 and 3.12 (build machine) and the Colab run finished at 100 %
  with no failures (section 8).
* **Limit.** Everything comes from one dataset and one recording campaign. The model leans on the exact IAT
  value (section 7), so 88 % macro-F1 is an upper bound for a new network.

## 2. What kind of testing this is

| Level | Data | Default model | Independent of the development data? |
|---|---|---|---|
| A. Benchmark | five seeded random 80/20 splits of the 150,000-row sample | macro-F1 87.77 ± 0.12 %, accuracy 92.70 % | No: same sample, same recordings |
| B. **Held-out re-test (this report)** | 3,001 split-0 test rows never used for training, re-run on Colab | macro-F1 87.68 %, accuracy 92.20 % | No: same recordings |
| C. Extra rows of the same dataset | 22,037 further CICIoT2023 rows (its test file), exact duplicates of sample rows removed; computed earlier with `scripts/external_check.py`, **not** part of the Colab run | accuracy 99.50 %, macro-F1 91.42 % (6 classes), false alarms 11.48 % | Partly: new rows, same recording campaign |
| D. **Independent external dataset** | a different dataset, testbed or capture session | **not performed** | Yes, but missing |

Level B shows that the shipped models reproduce the benchmark on rows they never saw. It does not show how
they behave on another network: only level D could, and it was not done. Level C removes only rows with
identical feature values, so near-identical flows from the same capture can remain.

## 3. Method

The notebook `notebooks/IoTShield_Colab_Test.ipynb` (script `scripts/colab_evaluate.py`) loads each model from the
repository, scores `data/demo/holdout_traffic.csv` (480 benign and 2,521 attack flows, 8 classes), and writes
`results/colab_verification/`. Nothing was retrained and no stored result table was read.
Environment: Linux-6.6.159+-x86_64-with-glibc2.39, Python 3.13.18, scikit-learn 1.10.0, numpy 2.4.6, pandas 2.2.3.
A second run on the build machine (numpy 2.5.3, pandas 3.0.5) gave identical accuracy, per-class results,
confusion matrices and noise-test values in all 14 result files; only timings differ.

### 3.1 Consistency of the reported numbers (default model)

| Metric | A. 5-split benchmark (mean) | B. Held-out 3,001 flows | C. Extra rows, same dataset |
|---|---|---|---|
| 8-class macro-F1 | 87.77 % (± 0.12) | 87.68 % | 91.42 % (6 classes present) |
| 8-class accuracy | 92.70 % | 92.20 % | 99.50 % |
| Benign flows flagged | 8.69 % | 9.38 % | 11.48 % |
| Recall DDoS / DoS / Mirai | 99.79 / 99.80 / 99.85 % | 100.0 / 99.8 / 99.4 % | not tabulated |
| Recall Web / BruteForce | 57.7 / 57.5 % | 55.0 / 61.0 % | absent from this sample |

A and B agree within 0.1 points of macro-F1. The other differences are explained by the data, not by errors:
B is class-balanced (480 flows per large class; Web 80, BruteForce 41, so their recall moves by several
points per flow), and C has a natural mix in which DDoS is 74 % of the rows, which inflates accuracy.

## 4. The models are trained

| Model | Learned parameters |
|---|---|
| RandomForest-small | RandomForestClassifier: 3 trees, 1,533 nodes |
| DecisionTree-pruned | DecisionTreeClassifier: 409 nodes |
| MLP | MLPClassifier: 5,248 weights, 66 epochs |
| DecisionTree | DecisionTreeClassifier: 11,125 nodes |
| GaussianNB | GaussianNB: class means (8, 46) |
| RandomForest-small (no IAT) | RandomForestClassifier: 3 trees, 1,533 nodes |

## 5. Accuracy of all six models on held-out flows (level B)

| Model | Size (KB) | 8-class accuracy % | Macro-F1 % | Attack vs normal % | Attacks caught % | False alarms % | Median ms/flow |
|---|---|---|---|---|---|---|---|
| RandomForest-small | 74.2 | 92.2 | 87.7 | 96.3 | 97.4 | 9.4 | 0.79 |
| DecisionTree-pruned | 22.7 | 92.2 | 87.8 | 95.8 | 97.2 | 11.2 | 0.27 |
| MLP | 56.2 | 92.0 | 86.8 | 96.1 | 97.3 | 10.6 | 0.91 |
| DecisionTree | 215.6 | 91.5 | 85.7 | 96.0 | 97.8 | 13.3 | 0.26 |
| GaussianNB | 7.0 | 56.2 | 49.3 | 84.3 | 88.5 | 37.7 | 0.60 |
| RandomForest-small (no IAT) | 86.0 | 80.0 | 67.6 | 92.5 | 94.4 | 17.3 | 0.77 |

Latency was measured on a shared Colab CPU: the median is under the 1 ms budget for every model, but the 95th
percentile of the default model is 1.09 ms, so the budget holds at the median, not for every flow.
GaussianNB fails (56.2 %).

## 6. Per-class results and confusion matrix (default model, level B)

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

Flood attacks are caught almost perfectly. Web and BruteForce are rare and mostly mistaken for Recon
(Web: 19 of 80 to Recon, 13 to Spoofing; BruteForce: 13 of 41 to Recon).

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

## 7. Explanations, validation, noise

* Explanations: for one flow of each class, bias + sum of feature contributions equals the model's probability to
  machine precision (largest gap 1.1 × 10⁻¹⁶).
* A file with a missing required column is rejected with a clear message.
* Noise test (8-class accuracy, default model, noise as a share of each feature's standard deviation, seed 0):

| Noise added to | 0 % (clean) | 1 % | 5 % | 10 % | 25 % |
|---|---|---|---|---|---|
| IAT only | 92.2 | 55.0 | 51.9 | 51.0 | 50.9 |
| All features except IAT | 92.2 | 87.6 | 84.1 | 80.9 | 74.3 |
| All features | 92.2 | 53.1 | 47.1 | 44.1 | 38.9 |
| All features, relative jitter | 92.2 | 58.1 | 53.3 | 51.6 | 45.5 |

Shifting only IAT by 1 % of its spread drops accuracy from 92.2 % to 55.0 %; shifting all other features by the same
amount drops it only to 87.6 %. Without IAT the model reaches 67.6 % macro-F1. This supports, without proving,
the concern in `docs/AUDIT.md` that IAT acts almost like a capture identifier.

## 8. Automated unit tests

The suite has 61 tests: data loading, label mapping, sampling and splits; preprocessing and feature selection;
model training; evaluation metrics and the profiler; the detector and its input validation; exact explanations;
the logger; every application page through Streamlit's `AppTest`; the audit file; and the agreement of the Colab
script with the stored holdout accuracy.

| Environment | Setup | Result |
|---|---|---|
| Build machine, Python 3.13.18 | new virtual environment, `pip install -r requirements.txt` (scikit-learn 1.10.0) | **61 passed** in 12.1 s |
| Build machine, Python 3.12.3 | new virtual environment, same requirements | **61 passed** in 13.6 s |
| Google Colab (notebook cell 6) | `pip install streamlit altair pytest matplotlib`, then `pytest` | progress line completed to **100 %** with no failure or error marks; 52 s for the whole cell including the install. The screenshot shows the progress line only, not the final count. |
| Python 3.11 or older | `pip install -r requirements.txt` | **not supported**: pip refuses `scikit-learn==1.10.0`. Without the pin, an older scikit-learn is installed and the saved models cannot be loaded (reproduced: `TypeError` while loading). |

## 9. What this report does and does not show

* **Shown:** the models are trained, load, and reproduce the reported accuracy on held-out flows of CICIoT2023; the
  explanations are exact; the results do not depend on the machine or library versions (Python 3.12 and 3.13);
  the unit tests pass.
* **Not shown:** performance on a different dataset, network or capture session (level D was not performed).
  The held-out flows come from the same recording as the training data and the sample kept no capture identifier,
  so a split by capture could not be made. **88 % macro-F1 is an upper bound for a new network, not an expected
  field result.** No test on real gateway hardware was done. Severity levels in the application are bands of model
  confidence, not a rating of attack impact.
* **What would settle it:** re-splitting by capture file, testing on a second dataset or session, and measuring on
  gateway hardware.

## 10. Running it on Windows

Use Python 3.13 (or 3.12). Exact commands and fixes: `docs/WINDOWS.md`. In short (PowerShell, inside the folder with
`requirements.txt`):

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -c "import sklearn; print(sklearn.__version__)"   # must print 1.10.0
python -m pytest -o addopts=                             # last line: 61 passed
streamlit run app\streamlit_app.py
```

The two `.bat` launchers were updated for this and were not run on Windows by the author; the Linux equivalent
of these steps was run on Python 3.13 and 3.12.

## Files

`notebooks/IoTShield_Colab_Test.ipynb`, `scripts/colab_evaluate.py`, `results/colab_verification/` (raw output),
`docs/AUDIT.md`, `docs/WINDOWS.md`, `docs/IoTShield_Test_Report.docx` (Word version of this report).
