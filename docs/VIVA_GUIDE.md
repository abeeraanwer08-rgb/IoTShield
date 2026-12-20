# IoTShield: viva guide for beginners

Read this once from top to bottom, then use section 12 (60 questions) as practice. Every
number is from this repository (`results/`, `docs/WRITEUP.md`, `docs/AUDIT.md`). Where
something is a limitation or is not proven, the guide says so, because **an honest
"this is a weakness, and here is the evidence" answer scores better than a confident wrong
one.**

Contents: 1 Problem · 2 Dataset · 3 Preprocessing · 4 Algorithms · 5 Feature selection ·
6 Training and testing · 7 Metrics · 8 Lightweight model · 9 The audit (read this twice) ·
10 App architecture · 11 Every app feature · 12 Limitations · 13 Questions and answers ·
14 One-minute summary

---

## 1. Problem and objectives

**Problem.** IoT devices (cameras, sensors, smart plugs) are weak targets: little security,
always online. Attackers use them for floods (DDoS), scanning, and botnets such as Mirai. A
network *intrusion detection system* (IDS) looks at traffic and raises an alarm. A gateway
in a home or factory has little CPU, memory and storage, so the detector must be **small and
fast**.

**Objectives.**

1. Build and compare several machine-learning detectors on a real IoT attack dataset.
2. Compare them on **accuracy and cost**: file size, time per flow, memory.
3. Pick a **lightweight** model that fits an edge budget (at most 100 KB and 1 ms per flow).
4. Wrap it in an app that scores one flow, a CSV, or a replayed stream, logs everything and
   explains the decision.
5. Report honestly what the numbers do and do not prove.

**Two tasks.** *Binary*: benign or malicious. *Eight-class*: Benign, DDoS, DoS, Recon, Web,
BruteForce, Spoofing, Mirai.

**Headline result (default model).** Small random forest, all 46 features: **74.2 KB**,
**0.337 ms** median per flow, **87.77 ± 0.12 %** macro-F1, 92.7 % accuracy on 8 classes,
99.8 % recall on DDoS, DoS and Mirai, **8.7 %** of benign flows falsely flagged. The pitch
line "99 % detection, under 100 KB, under 1 ms" is true for the three flood classes and **not**
for all classes.

---

## 2. Dataset and input features

**CICIoT2023** (Canadian Institute for Cybersecurity, 2023): a testbed of 105 IoT devices
attacked with 33 attack types; traffic was captured and converted into **flows** (one row
per conversation) with **46 numeric features**. The full release has 46.7 million records.

**What we used.** A public mirror holding **7,845,673 records (about 16.8 %)** of the
release. After cleaning we drew a **150,000-row, class-balanced sample**. The dataset is
from 2023, not from before 2019, and the original has 33 attack types, not five.

The **46 features** (`iotshield/config.py`) fall into groups:

| Group | Examples |
|---|---|
| Timing and rate | `flow_duration`, `Duration`, `Rate`, `Srate`, `Drate`, `IAT` |
| Packet size and header | `Header_Length`, `Tot sum`, `Min`, `Max`, `AVG`, `Std`, `Tot size`, `Magnitue`, `Radius`, `Covariance`, `Variance`, `Weight`, `Number` |
| TCP flags and counts | `fin_flag_number`, `syn_flag_number`, `rst_flag_number`, `psh_flag_number`, `ack_flag_number`, `ece_flag_number`, `cwr_flag_number`, `ack_count`, `syn_count`, `fin_count`, `urg_count`, `rst_count` |
| Protocol present (0/1) | `HTTP`, `HTTPS`, `DNS`, `Telnet`, `SMTP`, `SSH`, `IRC`, `TCP`, `UDP`, `DHCP`, `ARP`, `ICMP`, `IPv`, `LLC`, `Protocol Type` |

("Magnitue" is spelled that way in the dataset.) The label has 34 values (33 attacks +
benign) which we group into the 8 classes.

**Class mix of the mirror:** DDoS 72.8 %, DoS 17.3 %, Mirai 5.6 %, Benign 2.4 %, Spoofing 1.0 %,
Recon 0.8 %, Web 0.05 %, BruteForce 0.03 %. This is very imbalanced, which is why we
balance the sample and why accuracy alone misleads.

**How the 150,000 rows were chosen.** About 236,000 candidate rows after cleaning (2,137 exact
duplicates removed, 0 label conflicts); each class gets an equal share (a class with fewer
clean rows gives up the difference: Web 3,982, BruteForce 2,058, others about 23,994); inside a
class every original label gets at least 500 rows.

---

## 3. Preprocessing: every step

1. **Cleaning (before sampling).** Drop rows with infinite or missing values, drop exact
   duplicate rows, drop rows whose features are identical but whose label differs (0 found).
2. **Label mapping.** 34 labels to 8 groups to 2 (benign/malicious).
3. **Stratified sampling** to 150,000 rows (above), seed 42.
4. **Stratified 80/20 split** into 120,000 training and 30,000 test rows, repeated for seeds
   0 to 4 (5 splits).
5. **Median imputation.** If a value is missing or infinite when predicting, it is replaced by
   the *training* median of that feature.
6. **Scaling, depending on the model:**
   * trees and forests: **none** (they only compare values, so scale does not matter);
   * Gaussian Naive Bayes: signed `log1p` then standardise (heavy-tailed features);
   * MLP: a 100-point **quantile transform to a normal distribution** (with log scaling the
     MLP reached 0.69 macro-F1 on split 0, with the quantile transform 0.87).
7. **Feature selection** (section 5) comes before scaling inside the pipeline.

**The golden rule:** steps 5 to 7 are *fitted on training rows only*, then applied to the test
rows. The audit verified this (section 9).

---

## 4. Algorithms: what each one is

| Model | In one sentence | Strength | Weakness here |
|---|---|---|---|
| **Gaussian Naive Bayes** | Assumes features are independent and bell-shaped per class, multiplies probabilities | Tiny (7 KB), fast | Features are strongly dependent, so it is poor: 56.9 % accuracy, 48.5 % macro-F1 (8 classes) |
| **Decision tree** | A flowchart of yes/no questions on features | Readable, fast (0.09 ms) | Fully grown: 215 KB, over-fits detail |
| **Pruned decision tree** | Same, but cut back with cost-complexity pruning (`ccp_alpha`, chosen as the largest value within 0.002 of the best validation macro-F1; `min_samples_leaf=5`) | **22.7 KB**, 87.60 % macro-F1 | Slightly weaker on the rare classes |
| **Random forest** (100 trees) | Many trees vote; each sees a random part of the data | Most accurate on accuracy (92.78 %), lowest FPR (7.79 %) | **36 MB**, 4.3 ms, far over budget |
| **Small random forest** | Only 3 trees, each at most 256 leaves, picked from 3/5/10 trees x 64/128/256/512 leaves on validation | **74.2 KB, 0.337 ms, best macro-F1 in budget (87.77 %)** | Voting among 3 trees is coarse |
| **MLP** (64-32) | A small neural network, two hidden layers, early stopping | 56 KB, 86.84 % macro-F1 | Needs the quantile transform; hardest to explain |

**Ideas to be able to explain:** *over-fitting* (memorising training data), *pruning* (cutting
branches to generalise and shrink), *ensemble* (many weak models voting), *bias/variance*.

---

## 5. Feature selection

**Method: mutual information (MI).** MI measures how much knowing a feature reduces
uncertainty about the label (0 = independent). We compute it for each of the 46 features on
**30,000 random training rows** of each split, and keep the top *k*: 20, 15, 10 or all 46.

**Why.** Fewer features mean a smaller model, faster feature extraction and less noise.

**Findings.** With the small forest, 8-class macro-F1 is 87.77 % (46 features), 86.94 %
(top 20), 86.10 % (top 15), 85.30 % (top 10). **Feature reduction costs accuracy here**, so
the default keeps all 46. MI ranks **IAT** first by a wide margin (1.60 nats vs 0.97 for the
next), which led to the audit in section 9.

---

## 6. Training and testing methodology

* **5 repeated stratified 80/20 splits** (seeds 0 to 4): the same splits for every model,
  task and feature set, so comparisons are fair. Result tables are **mean ± standard
  deviation over the 5 splits**.
* **Everything is trained from scratch** on each split's 120,000 training rows (the audit
  retrained 30 configurations and matched the stored numbers to 1e-16).
* **The shipped models** are the split-0 models. The app's demo holdout (3,001 flows) comes
  from split-0 *test* rows, so the app never scores flows the model trained on.
* **Tuning.** The two lightweight models were tuned on an *inner* validation split of split
  0's training rows, never on test rows.
* **Default selection.** Among the 16 configurations inside 100 KB and 1 ms, the highest mean
  macro-F1 wins (ties: smaller model). That choice used the same five test splits that are
  reported, so it is slightly optimistic (the gap to the runner-up, 0.0017, is within noise).
* **IAT ablation.** Every experiment is also run with IAT removed (45 features).

---

## 7. Evaluation metrics

For a class: *TP* correctly flagged, *FP* wrongly flagged, *FN* missed, *TN* correctly
ignored.

| Metric | Meaning | Use |
|---|---|---|
| **Accuracy** | share of all flows classified right | Misleading when classes are imbalanced |
| **Precision** | of flows called attack X, how many really were | Cost of false alarms |
| **Recall** | of real attack X flows, how many were caught | Cost of missed attacks |
| **F1** | harmonic mean of precision and recall | One number per class |
| **Macro-F1** | average of F1 over classes, each class counts equally | **Our main metric**: rare classes matter |
| **FPR** | share of *benign* flows flagged as any attack | Alarm fatigue |
| **ROC-AUC** | ability to rank attacks above benign over all thresholds | Threshold-free |
| **Confusion matrix** | rows = true class, columns = predicted | Shows which classes are confused |

Per-class recall for the default model: Benign 91.3, DDoS 99.8, DoS 99.8, Recon 88.0, Web 57.7,
BruteForce 57.5, Spoofing 86.3, Mirai 99.8 (%).

**Latency** = median time of `predict_proba` on one row (300 calls after warm-up). **Size** =
the whole pipeline saved with joblib, compressed. **RAM** = Python heap held by the model.

---

## 8. Lightweight model selection

* **Budget:** at most **100 KB** and **1 ms** per flow (a plausible gateway budget, not a
  measured hardware limit).
* **Candidates inside the budget (8-class, all features):** Naive Bayes, pruned tree, small
  forest and MLP, plus top-k variants. The full tree (215 KB) and full forest (36 MB, 4.3 ms)
  are out.
* **Winner:** small random forest, all 46 features (87.77 %), over the pruned tree (87.60 %,
  22.7 KB, 0.097 ms). **If memory or speed matters more than the last 0.2 points, the pruned
  tree is the better engineering choice**, and the app lets you switch to it.
* **Size is 74.2 KB, latency 0.337 ms** on a cloud CPU with scikit-learn, one thread. On
  a Raspberry Pi class CPU expect several times slower, and the Python runtime is far larger
  than the model; a real gateway would export the trees to C or ONNX.

---

## 9. The audit (the most important section for tough questions)

`scripts/audit.py` checks whether the numbers can be trusted. Full detail in
[AUDIT.md](AUDIT.md); the audit page is kept for the report in `app/research/`, not in the operational app.

**Passed.** No train/test overlap in any split. No duplicate rows across train and test. Mutual
information and preprocessing fitted on training rows only. 30 of 30 configurations
retrained from scratch reproduce the stored metrics. Shipped models are fresh scikit-learn
estimators trained on 120,000 rows.

**The problem: IAT.** Inter-arrival time takes three levels (about 0, 0.83e8 and 1.67e8), which
line up with the traffic types: 99.9 % of DDoS, DoS and Mirai are on the 0.83e8 level.
A depth-4 tree using IAT alone gets 80.1 % accuracy. Replacing IAT by its three levels gives
the *same* result as removing it (about 0.66 to 0.71 macro-F1), so the gain from IAT comes
from its **fine values**, which are almost a **capture identifier**: knowing which 1e4-wide IAT
bucket a flow is in tells you its 34-way label with 77.5 % purity (chance 16 %). **Why this
happens is not verified.**

**Consequences.**

| Setting | 8-class macro-F1 |
|---|---|
| Headline (random split, with IAT) | 87.8 % |
| IAT removed (random split) | 66.9 % |
| IAT kept, whole IAT-buckets held out (harsh, confounded stress test) | 61 % to 62 % |
| IAT removed, whole IAT-buckets held out | 43 % to 46 % |

So the honest statement: **the 87.8 % very probably overstates performance on a new network; the
true figure is unknown and may be well below it.**

**Why nothing was retrained.** There was no methodological *error* (no leak, no bug); the
issue is the evaluation design (random row splits, no capture identifiers) plus one feature,
and retraining on the same splits cannot fix that. So results were kept and the *claims* were
corrected. The no-IAT model is called the **IAT-free variant**, not "leakage-robust".

---

## 10. Application architecture

```
Streamlit pages (app/views/*.py)  --->  app/common.py (theme, cards, severity, caches)
        |                                        |
        v                                        v
 iotshield.Detector  <---  models/*.joblib + registry.json      iotshield.Logger  --->  SQLite
 (validate, predict, explain)                                   (predictions table)
```

* **`iotshield/`** is the library: `data.py` (DataLoader), `preprocessing.py` (Preprocessor),
  `features.py` (FeatureSelector), `models.py` (ModelTrainer), `evaluation.py` (Evaluator),
  `profiling.py` (Profiler), `detector.py` (Detector), `explain.py`, `logger.py` (Logger).
* **A model bundle** is one joblib file: selector, preprocessor, model, class names, feature
  list and metrics. `models/registry.json` lists the bundles and the default.
* **Detector** validates the input (missing columns are an error; extra columns are ignored;
  NaN/infinite cells are replaced by training medians) and returns class, threat score,
  confidence and latency.
* **Logger** stores every prediction in SQLite (`logs/predictions.db`, or the path in
  `IOTSHIELD_DB`).
* **Streamlit** (`app/streamlit_app.py`) builds the navigation. Styling is custom CSS in
  `app/assets/theme.css` (navy and white, compact console layout); reusable pieces (metric strips,
  banners, stepper, severity badges) are in `app/common.py`.
* **Why Streamlit and not React/FastAPI:** the whole project is Python; Streamlit already
  gives uploads, caching and tests (`AppTest`), so there is one language, one process, no API
  layer to keep in sync, and nothing extra to install for the teacher. A React front end
  would add a build chain and failure points without changing any prediction.
* **Tests:** 59 pytest tests (data, preprocessing, models, evaluation, profiling, detector,
  logger, every page rendering without exceptions, the single, bulk and replay flows,
  severity bands, and the audit file).
* **Launchers:** `Start_IoTShield.bat` (Windows: creates a virtual environment, installs
  requirements once, starts the app), `run.bat`, `run.sh`.

---

## 11. Every front-end feature

| Page | Features |
|---|---|
| **Dashboard** | Quick-action buttons; **Live activity** tab (metric strip, recent alerts, verdict donut, attack mix, **threat-severity** chart, source table) and **Detector info** tab (size, latency, macro-F1, per-class recall, features the model relies on); caveat banner |
| **Single prediction** | Normal / Malicious / Random held-out sample buttons, editable feature table, verdict banner, **severity badge**, threat score, confidence, latency, class-probability chart, **Explain prediction** |
| **Bulk CSV** | **Upload, Validate, Results stepper**; drag-and-drop or the demo file; template download; validation messages (missing columns, ignored columns, repaired cells); metric strip; **Results table** tab (coloured severity, threats-only filter, CSV download) and **Charts** tab |
| **Traffic replay** | Start/Pause/Reset, speed slider (1 to 500 flows/s), live KPIs, latest-flow banner, **traffic strip** (one coloured square per flow), threat-score chart, alerts table |
| **Detection logs** | Filters (text, verdict, class, source, **severity**, dates), KPI cards, history table with threat-score bars, CSV export, row selection with **Explain prediction** |

**Severity levels** (a band of the *threat score* = 1 minus the probability of Benign):
Critical at least 0.90, High at least 0.70, Medium at least 0.50, Low at least 0.20, Clear below
0.20. It says **how sure the model is that the flow is malicious**, not how damaging the
attack is.

**Explain prediction.** Every page that shows a prediction has it (single result, selected bulk row, paused replay flow, selected log row). The window shows the record ID, source file and row, actual class when known, predicted class, confidence, threat score, severity, the feature values, the features that moved this record's score and a plain-English reason. The sidebar **About this detector** note lists the capabilities and limits. The model comparison, global importance and data audit views are not in the operational app: they are in `app/research/` and the report.

**Explainability method.** For trees: an exact decomposition of the predicted probability along
the path (the contributions add up to the probability). For the MLP and Naive Bayes:
occlusion (replace a feature by its median and see how the probability changes).

---

## 12. Technical limitations (say these before the examiner does)

1. IAT acts like a capture identifier; the headline probably overstates generalisation.
2. Random row splits put near-identical flows on both sides (28.9 % of test rows have a
   training neighbour within 0.05 std on 45 features).
3. 16.8 % subset of the dataset; no capture or session identifier retained.
4. Web (3,982 rows) and BruteForce (2,058 rows) are small; recall is about 58 %.
5. The balanced sample hides what happens on a natural mix (99.5 % accuracy but 11.5 % false
   alarms on 22,037 further rows of the same dataset with a natural mix).
6. Default model picked on the same splits that are reported.
7. Latency and RAM measured on a cloud CPU with Python, not on gateway hardware; feature
   extraction time from packets is not included.
8. The severity level is a confidence band, not an impact rating.
9. The Windows launcher was written but not run on Windows in this work.

---

## 13. Expected viva questions and answers

### A. Problem and data

**1. What problem does your project solve?**
It detects malicious traffic in IoT networks using machine learning, with models small and fast
enough to run on a gateway, and it compares them on accuracy *and* cost.

**2. Why IoT specifically?**
IoT devices are numerous, hard to patch and often have default settings, so they are used in
botnets like Mirai. Gateways are resource-limited, so lightweight detection matters.

**3. What is an intrusion detection system?**
A system that watches network traffic and raises alerts on malicious activity. Ours is
*anomaly/classification-based*: a trained model classifies each flow.

**4. Which dataset did you use and how big is it?**
CICIoT2023: 105 devices, 33 attacks, 46 features, 46.7 M records in the full release. We used
a public mirror with 7,845,673 records (16.8 %) and a 150,000-row balanced sample.

**5. Is it recent?**
Yes, 2023. It is not the older 2019-era benchmarks.

**6. Why did you sample 150,000 rows?**
The full dataset is hundreds of gigabytes, and 150k rows run 24 model configurations over 5
splits in reasonable time. It is balanced across the 8 classes so that rare attacks are
learned.

**7. What is a flow?**
A group of packets between two endpoints in a time window, summarised into one row of 46
numbers (duration, rates, flags, sizes, and so on).

**8. Name the eight classes.**
Benign, DDoS, DoS, Recon, Web, BruteForce, Spoofing, Mirai (the 33 attacks are grouped as in the
CICIoT2023 paper).

**9. Why is balancing the sample a problem?**
It makes overall accuracy different from what a real network shows (real traffic is mostly
floods in this data). So we report macro-F1, per-class recall and FPR as well.

**10. Did you train the models yourself?**
Yes. Every model is trained from scratch on 120,000 training rows per split with scikit-learn;
the audit retrained 30 configurations and matched stored numbers to 1e-16.

### B. Preprocessing and features

**11. What preprocessing did you do?**
Cleaning (infinite/missing/duplicate/conflicting rows), label grouping, stratified sampling,
stratified splits, median imputation, and a per-model scaling: none for trees, log for Naive
Bayes, quantile-to-normal for the MLP.

**12. Why no scaling for trees?**
A tree only asks "is the value above a threshold?", so any monotonic rescaling gives the same
tree.

**13. Why a quantile transform for the MLP?**
Flow features are heavy-tailed (rates and sizes vary by orders of magnitude). The quantile map
makes them roughly normal. Log scaling gave 0.69 macro-F1 on split 0; quantile gave 0.87.

**14. What is mutual information?**
A measure of how much a feature tells you about the label; it can detect non-linear
relationships, unlike correlation.

**15. Why did you not keep only the top 10 features?**
Accuracy dropped: 87.77 % with all 46 features vs 85.30 % with the top 10 (small forest, 8
classes). The size saved was small, so the default keeps all 46.

**16. Where does feature selection happen, and why does that matter?**
Inside the pipeline, fitted on training rows only. If it were fitted on all rows, test labels
would leak into the choice of features. The audit confirmed it is training-only (recomputing
on all rows changes scores by up to 0.017).

**17. What is data leakage?**
Information from the test set influencing training, inflating the score. Examples: fitting a
scaler on all data, duplicates across train and test, using features that encode the answer.

**18. Which feature is most important and is that a problem?**
IAT. Yes, it is a problem: see questions 40 to 49.

### C. Models

**19. Which algorithms did you use?**
Gaussian Naive Bayes, decision tree, pruned decision tree, random forest, small random forest
and an MLP.

**20. How does a decision tree work?**
It repeatedly picks the feature and threshold that best separates the classes (lowest Gini
impurity), until a stopping rule.

**21. How does a random forest differ?**
Many trees, each trained on a bootstrap sample with random feature subsets, vote. This lowers
variance.

**22. What is pruning and why use it?**
Removing branches that add little accuracy. Our pruned tree is 22.7 KB instead of 215 KB, and
its macro-F1 is higher (87.60 % vs 86.04 %).

**23. How did you pick the small forest's size?**
By validation macro-F1 over 3/5/10 trees x 64/128/256/512 leaves, restricted to a compressed
pipeline of at most 100 KB. The winner: 3 trees with at most 256 leaves.

**24. Why did you cap leaves and not depth?**
Capping depth reached only 0.75 validation F1 within 100 KB; capping leaves reached 0.88.

**25. Why is Naive Bayes so poor?**
Its independence assumption is badly wrong for flow features (rates, sizes and counts are
strongly related). It reached 56.9 % accuracy and 48.5 % macro-F1. It is shown as a baseline.

**26. Why include an MLP if it is not the best?**
To compare a neural approach. It reaches 86.84 % macro-F1 at 56 KB and 0.38 ms, close to the
forest, but needs careful scaling and is harder to explain.

**27. Which model is best?**
It depends on the criterion. Highest accuracy and lowest FPR: the 100-tree forest (36 MB, 4.3 ms,
over budget). Best in budget on macro-F1: the small forest. Smallest and fastest: the pruned
tree.

**28. Why did the full random forest not win?**
It is not better on macro-F1 (87.12 %) and is 500 times larger and 13 times slower.

### D. Training and evaluation

**29. How did you split the data?**
Five stratified 80/20 splits (seeds 0 to 4), the same for all models; 120,000 train rows and
30,000 test rows each.

**30. Why five splits?**
To report a mean and standard deviation instead of one lucky split. Std of the default model's
macro-F1 is 0.12 points.

**31. What is stratification?**
Splitting so every class keeps the same share in train and test.

**32. Why macro-F1 and not accuracy?**
Accuracy hides weak classes. Macro-F1 gives each class equal weight, so Web (57.7 % recall)
shows up.

**33. What is FPR and why does it matter?**
The share of benign flows flagged as attacks: 8.7 % for the default model. High FPR means alert
fatigue; a "99 % accurate" system can still flag one benign flow in nine.

**34. What is ROC-AUC?**
The probability that a random attack scores higher than a random benign flow, over all
thresholds. Ours is 0.9927 (8 classes).

**35. Read your confusion matrix.**
Rows are the true class. The three flood classes are almost never confused with anything
(99.8 % on the diagonal). Web attacks are mistaken for Recon 22.3 % of the time and for
Spoofing 17.1 %; brute force for Recon 24.0 %, Spoofing 9.7 % and Benign 7.5 %. That is why
their recall is about 58 %. Benign is flagged as Recon or Spoofing 8.5 % of the time.

**36. Binary vs 8-class: which is better?**
Binary is easier (93.5 % macro-F1) but its FPR is higher (11.4 %). Eight-class tells you
*which* attack.

**37. How do you know your numbers are genuine?**
The audit retrains 30 configurations and matches the stored metrics to 1e-16, recomputes
`summary.csv` from `runs.csv`, and checks the confusion matrices against the accuracy.

**38. Was the demo data used for training?**
No: the 3,001 demo flows are split-0 *test* rows (0 in the training set; checked).

**39. Did you tune on the test set?**
The two tuned models were tuned on an inner split of training rows. The default *choice*
between 16 candidates used the reported test splits, which is mildly optimistic (the winning
margin, 0.17 points, is within noise).

### E. The IAT problem and the audit

**40. What is IAT?**
Inter-arrival time of packets in a flow.

**41. Why did you investigate it?**
Mutual information ranked it first by a large margin (1.60 vs 0.97), and removing it dropped
macro-F1 from 87.8 % to 66.9 %: a suspicious dependence on one feature.

**42. What did you find?**
IAT sits on three levels that line up with traffic types, and its *fine* values act almost
like a capture identifier: 1e4-wide IAT buckets predict the 34-way label with 77.5 % purity
(chance 16 %).

**43. Is it data leakage?**
Not in the strict sense: no test row is in training and preprocessing is train-only. It is a
*shortcut feature* plus random row splits, which makes the benchmark easy. I call it an
evaluation-validity problem. The reason IAT behaves this way is not verified.

**44. How do you know the gain is from fine values?**
Coarsening IAT to its three levels gives the same macro-F1 as deleting it (about 0.66 to 0.71),
while raw IAT gives 0.87.

**45. What happens if IAT is changed on the shipped model?**
Setting IAT to 0 on floods drops the right-class rate from 99.8 % to 64.7 %; setting IAT to
0.83e8 on benign flows flags 99.9 % as malicious. (A sensitivity probe: those inputs are
unrealistic.)

**46. So what is your real accuracy?**
Unknown. 87.8 % is the random-split headline; 66.9 % without IAT; 43 % to 62 % in blocked
stress tests (which are harsh and confounded). On a truly new network it could be anywhere
in a wide range, probably well below 88 %.

**47. Why did you not retrain or fix it?**
There was no bug to fix. Retraining on the same splits cannot fix a design limit, and new splits
would lack capture identifiers. I kept the results unchanged, flagged the weakness in the app and
docs, and kept an IAT-free model for comparison.

**48. Did the audit find any duplicates?**
0 exact duplicates in the sample and 0 test rows identical to a training row. Ignoring IAT,
340 to 372 test rows per split match a training row on the other 45 features, and 28.9 % have
a close neighbour, which is typical for bursty traffic.

**49. What would fix the validation problem?**
Split by capture file or session, or test on another dataset or testbed. The sample kept no
capture identifier.

### F. Lightweight claims

**50. Is your model really "lightweight"?**
The model is 74.2 KB and 0.337 ms in Python on a cloud CPU. The Python/scikit-learn runtime is
much larger, and nothing was measured on gateway hardware. I would export the trees to C or
ONNX for a real device.

**51. How did you measure latency and size?**
Size: the whole pipeline saved with joblib. Latency: median of 300 single-row `predict_proba`
calls after warm-up, one thread. In the app a call takes 0.6 to 1 ms because of overheads.

**52. Does the latency include feature extraction?**
No, only model inference on the 46 precomputed features.

**53. Why a 100 KB / 1 ms budget?**
It is a plausible gateway budget chosen for the pitch, not a measured hardware limit.

**54. Is "99 % detection" true?**
For DDoS, DoS and Mirai (99.8 % recall each). Overall accuracy is 92.7 % and macro-F1 87.8 %;
Web and BruteForce are about 58 %.

### G. The application

**55. Explain the architecture.**
Streamlit pages call the `Detector` (loads a joblib bundle, validates, predicts, explains) and
the `Logger` (SQLite). Shared styling and components live in `app/common.py` and `theme.css`.

**56. Why Streamlit instead of React and FastAPI?**
Everything is Python, so there is one process and no API layer to keep in sync; Streamlit's
`AppTest` lets me test every page. React would add a build chain and risk without improving
detection.

**57. What happens if a CSV has missing columns?**
The page shows the missing column names and stops. Extra columns are ignored and NaN or infinite
cells are replaced by training medians, with a message saying how many.

**58. What is the threat score and what are the severity levels?**
Threat score = 1 minus P(Benign). Severity bands: Critical at least 0.90, High at least 0.70,
Medium at least 0.50, Low at least 0.20, Clear below. It is a confidence band, not an impact
rating.

**59. How does Explain prediction work?**
It is a button on every prediction, not a separate page. For trees it decomposes the predicted probability exactly along the decision path, so the
contributions sum to it; for the MLP and Naive Bayes it uses occlusion. It warns when IAT
drives the decision.

**60. How are predictions stored?**
Every prediction (source, model, verdict, class, threat score, confidence, latency, time) goes
into an SQLite table; the Detection logs page filters it, exports CSV and can explain any stored row.

**61. How did you test the app?**
61 pytest tests, including `AppTest` runs of the five pages (and the report-only research pages), the single, bulk and replay
flows, the severity bands and the audit file; plus manual browser checks with a bad CSV, a
download, replay pause/reset and log filters.

**62. What would you do next?**
Re-split by capture or test on a second dataset; measure on real gateway hardware; replace the
rule-based "severity" by one that includes asset value and attack impact; add drift monitoring.

### H. Curveballs

**63. "Your result looks too good. Convince me."**
Part of it is. The audit shows IAT works like a capture identifier, and without it macro-F1
is 66.9 %. I report both, plus stress-test results of 43 to 62 %.

**64. "Why should I trust your audit?"**
It is a script (`scripts/audit.py`) anyone can rerun; output is in `results/audit.json`; it
checks its own claims against the stored numbers.

**65. "What is the single biggest weakness?"**
Random row splits plus the IAT shortcut: the benchmark cannot tell memorising a capture from
detecting an attack.

---

## 14. One-minute summary to say out loud

"IoTShield compares six models for detecting IoT attacks on CICIoT2023, using a 150,000-row
balanced sample and five stratified splits. A 3-tree random forest is the best model within a
100 KB and 1 ms budget: 74 KB, 0.34 ms, 87.8 % macro-F1, with 99.8 % recall on the three flood
classes but only about 58 % on Web and brute force, and 8.7 % false alarms. I audited the
work: no train/test overlap, preprocessing and feature selection are train-only, and all
numbers reproduce exactly. But one feature, inter-arrival time, acts like a capture
identifier, so the 87.8 % probably overstates performance on a new network. I did not hide
that: the documents (and the report-only audit page) state the stress-test range. Next
steps are capture-level splits and gateway-hardware tests."
