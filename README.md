# IoTShield

A lightweight intrusion detector for IoT networks, benchmarked on CICIoT2023, with a
Streamlit app. It compares Gaussian Naive Bayes, a decision tree (plus a pruned
one), a random forest (plus a small one) and an MLP on **accuracy, size, speed and
memory**, and ships the best model that fits an edge budget of 100 KB and 1 ms.

![architecture](docs/architecture.png)

## What the experiments found

Measured on a 150,000-row stratified sample, 5 seeded splits, mean ± std
(full tables: [docs/results_tables.md](docs/results_tables.md), write-up:
[docs/WRITEUP.md](docs/WRITEUP.md)).

| | **Default: small random forest** | Pruned decision tree | Full random forest |
|---|---|---|---|
| Size (compressed pipeline) | **74.2 KB** | 22.7 KB | 36,241 KB |
| Median latency per flow | **0.337 ms** (p95 0.386) | 0.097 ms | 4.295 ms |
| 8-class macro-F1 | **87.77 ± 0.12 %** | 87.60 ± 0.22 % | 87.12 ± 0.26 % |
| 8-class accuracy | 92.70 ± 0.06 % | 92.52 ± 0.17 % | 92.78 ± 0.11 % |
| Benign flows flagged (FPR) | 8.69 ± 0.16 % | 9.36 ± 0.47 % | 7.79 ± 0.34 % |

**The pitch line is half true.** The model is under 100 KB and answers in under 1 ms,
and it detects the high-volume attacks at the 99 % level: recall is **99.8 %** for
DDoS, 99.8 % for DoS and 99.8 % for Mirai. It does **not** detect everything at that
level: macro-F1 is 87.8 %, recall is 57.7 % for Web attacks, 57.5 % for brute force,
88.0 % for reconnaissance and 86.3 % for spoofing, and 8.7 % of benign flows raise a
false alarm. Four further caveats are in the write-up and matter before anyone
relies on these numbers:

1. **IAT carries the result.** One feature, inter-arrival time, takes three near-constant
   values that line up with the traffic groups. Removing it drops 8-class macro-F1 from
   87.8 % to 66.9 % and roughly doubles the false-alarm rate. A technical audit
   ([docs/AUDIT.md](docs/AUDIT.md)) found no train/test overlap and exact reproducibility,
   but showed that IAT's *fine* values act almost like a capture identifier: stress tests that
   hold out whole IAT buckets give 43 % to 62 % macro-F1 (harsh and confounded, so a lower
   bound). **Treat 87.8 % as an upper estimate for unseen networks.** The cause of the IAT
   behaviour was not verified. An IAT-free model is shipped for comparison.
2. **Accuracy depends on the class mix.** On the natural mix, where DDoS is 74 % of
   rows, accuracy is 99.5 % but the false-alarm rate is still 11.5 % (checked on 22,037 further rows of
   the same dataset, see the write-up). A "99 % accuracy" headline mostly measures the
   floods.
3. **Speed was measured on a cloud x86-64 CPU with scikit-learn, single-threaded.**
   Nothing was run on gateway hardware, and the Python runtime is far larger than the model.
4. **No independent external dataset was used.** Every result comes from CICIoT2023: five random
   splits of the 150k sample, 3,001 held-out flows (re-run on Google Colab, see
   [docs/TEST_REPORT.md](docs/TEST_REPORT.md)) and 22,037 further rows of the same dataset. These
   show how the model behaves on unseen rows of one recording campaign, not on another network.

## Quick start

**Windows:** install **Python 3.13** (3.12 also works; older versions do not, see
[docs/WINDOWS.md](docs/WINDOWS.md) for the exact steps), then double-click `Start_IoTShield.bat`
(first run sets up a private Python environment and installs the packages; later runs start in
seconds). `run.bat` does the same
in a terminal and also offers `run.bat test` and `run.bat rebuild`. It creates a virtual
environment, installs `requirements.txt` and opens the app at
<http://localhost:8501>.

Python 3.12 or 3.13 is required because the saved models are scikit-learn 1.10.0 pickles
(`requirements.txt` pins that version).

```bash
./run.sh            # Linux / macOS: same thing
./run.sh test       # run the test suite
./run.sh rebuild    # download data and redo everything (about 1 hour on 4 cores)
```

By hand:

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
python -m pytest
```

The repository ships the trained models (`models/`, 0.5 MB), the benchmark results
(`results/*.csv|json`), the figures and a 3,001-flow held-out demo file, so the app
and the tests run without downloading the dataset. The 500 MB data download is only
needed to redo the experiments.

## The app

| Page | What it does |
|---|---|
| Dashboard | Quick actions; live activity (alerts, attack mix, severity) and a short "Detector info" tab |
| Single prediction | Normal / malicious / random held-out sample, editable values, verdict, attack class, threat score, confidence, latency |
| Bulk CSV | Validates columns and types, scores the file, highlights threats, downloads results |
| Traffic replay | Plays held-out recorded flows through the detector at 1–500 flows/s with live alerts |
| Detection logs | Every prediction in SQLite, searchable by text, verdict, class, severity, source and date; CSV export |

**Explain prediction.** Every prediction can be explained: press **Explain prediction** on a single result,
on a selected row of the bulk results, on a paused replay flow, or on a selected row of the logs. The
dialog shows the record ID, source (file and row), actual class when known, predicted class, confidence,
threat score, severity, the real feature values, the features that pushed this record's score up or down,
and a plain-English reason. The numbers come from the model itself (an exact path decomposition for the
tree models, occlusion for the neural network and Naive Bayes), not from stored text. A concise
**About this detector** note in the sidebar lists what the detector is good at and its limits.

The research views (model comparison, global explainability, data audit) are not part of the operational
app. They are kept in `app/research/` for the report; see `app/research/README.md`. The benchmark
results, evaluation scripts, figures and audit findings are all still in the repository.

The sidebar switches between the shipped detectors (default marked ★).

The interface is a compact navy-and-white console built on Streamlit (custom CSS in `app/assets/theme.css`,
shared components in `app/common.py`): metric strips, tabs, light sidebar, red for malicious and green for
benign traffic. The redesign changed only `app/` and `.streamlit/`; models, data, preprocessing,
evaluation results and prediction code are untouched. The previous interface is kept in
`backups/ui_v1/` (run it with `Start_IoTShield_Previous_UI.bat`); it is also commit `e83175c`
in the git history.

Threat severity (Critical, High, Medium, Low, Clear) is a band of the threat score, 1 minus the
probability of Benign: it expresses model confidence, not attack impact.

Studying for a viva? See [docs/VIVA_GUIDE.md](docs/VIVA_GUIDE.md) (concepts and 65 questions with answers).
Recording your own demo video? See [docs/RECORDING_GUIDE.md](docs/RECORDING_GUIDE.md).

Presenting it? See [docs/DEMO.md](docs/DEMO.md) for how to test it, an 8–10 minute demo script and
likely questions with honest answers. Screenshots are in `docs/screenshots/`.
To re-test the saved models on Google Colab, see [docs/COLAB.md](docs/COLAB.md) (`notebooks/IoTShield_Colab_Test.ipynb`); the result of that test is in [docs/TEST_REPORT.md](docs/TEST_REPORT.md) (Word version: `docs/IoTShield_Test_Report.docx`). To test on rows the models never saw (30,000 flows, plus a 900-flow file to upload in the app), see [docs/UNSEEN_TEST.md](docs/UNSEEN_TEST.md). A full project report (design, experiments, audit, application, verification; 43 pages, with all 11 app screenshots) is in `docs/IoTShield_Detailed_Report.docx`. The short course report in the CIS-315 template (cover plus 5 pages, 8 sections) is `docs/IoTShield_CIS315_Report.docx` / `.pdf`.

## Repository layout

```
iotshield/            library
  data.py             DataLoader      download, stream, clean, stratified sample, splits
  preprocessing.py    Preprocessor    median imputation + none / log / quantile scaling
  features.py         FeatureSelector mutual-information top-k (optional exclusions)
  models.py           ModelTrainer    six models, pipeline assembly, light tuning
  evaluation.py       Evaluator       metrics, FPR, ROC, mean ± std
  profiling.py        Profiler        size, latency, throughput, RAM
  detector.py         Detector        load bundle, validate input, predict, explain
  explain.py          exact path decomposition for trees, occlusion for others
  logger.py           Logger          SQLite prediction history
app/                  Streamlit app (streamlit_app.py + views/); research/ holds the report-only pages
scripts/              prepare_data, run_experiments, train_final, make_figures,
                      make_tables, external_check, audit, colab_evaluate
notebooks/            Colab notebook that re-tests the shipped models
tests/                61 tests (pytest)
models/               shipped joblib bundles + registry.json
results/              benchmark outputs (runs, summary, profile, tuning, ROC, MI)
docs/                 WRITEUP.md, AUDIT.md, VIVA_GUIDE.md, DEMO.md, architecture, figures/, results_tables.md
data/README.md        data source, sampling and split definitions
```

The fitted pipeline (selector, preprocessor, model, metadata) is saved with joblib.

## Reproducing the experiments

```bash
python scripts/prepare_data.py      # sample, 5 splits, demo holdout      (~1 min + download)
python scripts/run_experiments.py   # 2 tasks x 2 feature variants x 4 feature sets
                                    # x 6 models x 5 splits + profiling   (~25 min, 4 cores)
python scripts/train_final.py       # export shipped models, pick the default
python scripts/make_figures.py      # docs/figures/
python scripts/make_tables.py       # docs/results_tables.md
```

Seeds are fixed (splits 0–4, sample seed 42), so reruns reproduce the accuracy
numbers; timings vary with the machine.

## Data

The experiments use a public mirror of the original 46-feature CICIoT2023 release that
holds **7.85 M of the 46.7 M records** (about 16.8 %), not the full release. All 34
labels are present. Details, the sampling plan and the class table are in
[data/README.md](data/README.md). CICIoT2023: Neto et al., *Sensors* 23(13):5941, 2023,
Canadian Institute for Cybersecurity, University of New Brunswick.

## Limitations

- **IAT shortcut.** See finding 1 above and [docs/AUDIT.md](docs/AUDIT.md): the headline macro-F1
  probably overstates generalisation to a new network.

- Rows are split at random, so flows from the same capture session fall on both sides of
  every split. This probably flatters all models; no session-level split was possible
  because the CSVs carry no session identifier.
- The sample is balanced across classes (8 classes, 150k rows), so overall accuracy is
  not what a real network would see. Per-class recall and benign FPR are the numbers to trust.
- Web (3,982 rows) and brute force (2,058 rows) are small classes: their recalls are
  noisy across attack types and weakest overall.
- RAM is the Python heap held by the loaded model, not the process footprint.
- The two lightweight models were tuned on split 0's training rows and reused on the
  other splits, a mild reuse of split 0 data for two hyperparameters.
