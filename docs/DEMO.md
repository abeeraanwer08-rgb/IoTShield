# IoTShield: how to test it and how to demo it

A plain-English guide for a live presentation (about 8–10 minutes).

Presentation slides about the project: `docs/IoTShield_Final_Presentation.pptx` (29 slides: training pipeline, one slide for each of the six models, final comparison, prediction pipeline, app screenshots, tests, limits, demo video on slide 28 and a technical appendix on slide 29; about 20 minutes in full, plain Cambria style, a speaker script and Roman Urdu explanation in each slide's notes). The same video is `docs/IoTShield_Demo_Video.mp4` (about 115 seconds, no sound, captions on screen; Bulk CSV shows a real file upload).

## 1. Before you present (2 minutes)

1. Start the app.
   - Windows: install Python 3.13 (or 3.12) first, then double-click `Start_IoTShield.bat` (first run installs packages, needs internet). Exact steps: `docs/WINDOWS.md`.
   - Linux / macOS: `./run.sh`
   - By hand: `pip install -r requirements.txt` then `streamlit run app/streamlit_app.py`
2. Open <http://localhost:8501>. The Dashboard should show four navy and white cards at the top and the
   sidebar should say **RandomForest-small ★**.
3. Run the tests once so you can say "all pass": `python -m pytest` (61 tests, under a few minutes).
4. Keep `data/demo/holdout_traffic.csv` handy. It is the file for the Bulk CSV page.
5. Do not clear the logs before you start. Clearing is part of the demo (step 7).

If something looks wrong, refresh the browser. Everything the app needs is in the repository
(models, results, demo data), so no internet is needed.

## 2. How to test it

| What | How | Expected |
|---|---|---|
| Unit and app tests | `python -m pytest` | 61 passed |
| Every page opens | The tests drive the 5 pages (and the report-only research pages) with Streamlit's `AppTest` | No exceptions |
| Explain | Single prediction, click **Malicious sample**, then **Explain prediction** | A window with record ID, actual and predicted class, severity, feature values and a reason |
| Single prediction | Single prediction page, click **Malicious sample** | Red card, an attack class, threat score near 1 |
| Benign flow | Click **Normal sample** | Green "Benign traffic" card |
| Bulk file | Bulk CSV page, switch on **Use the held-out demo file** | 3,001 flows scored, results table, download works |
| Bad input | Upload a CSV with a column removed | A validation message naming the missing column, no crash |
| Replay | Traffic replay page, **Start** | Live counters and alerts grow |
| Logs | Detection logs page, filter verdict = Malicious | Only malicious rows, export CSV works; select a row and press **Explain prediction** |

## 3. Demo script

Say the one-line idea first: **"A small model that can sit on an IoT gateway and tell normal
traffic from attacks, trained by me on 150,000 CICIoT2023 flows."**

**1. Dashboard (1 min).** The **Live activity** tab shows what the app has scored so far. Click
**Score 500 samples** (top row) to fill it: counters, recent alerts, attack mix and severity. Then open
the **Detector info** tab: model size 74.2 KB, 0.34 ms per flow, 87.8% macro-F1, recall per class and
the features the model relies on. Say the weak spots (Web and brute-force, about 58% recall) *before*
the teacher asks; the amber box and the **About this detector** note in the sidebar already say them.

**2. Single prediction (2 min).** Click **Malicious sample**, then **Normal sample**. Show
the verdict card, the threat score, the class probabilities and the latency. Switch on
**Show all 46 features** to show the input. Edit one value and press **Predict** again.
Then click **Explain prediction**: the window shows the record ID, the actual class, the predicted
class, confidence, threat score, severity, the real feature values and the features that pushed the
score up or down. Read the plain-English reason aloud. Say that the contributions add up exactly to the
model's probability (they are exact for trees), so nothing in it is written by hand.

**3. Bulk CSV (1.5 min).** Switch on the demo file. Show the validation step and the results table
(**Threats only**). Type its row number in **Row number** (or tick the box at the left of the row) and press **Explain row N**. Show that the window
names the file and the row number. Pick a row where the actual class differs from the predicted one:
it is an honest example of an error. Open the **Charts** tab and download the results CSV.

**4. Traffic replay (1.5 min).** Press **Start** at 20 flows per second. Say: "This is what a
gateway would see: flows arriving one by one." Pause, type a flow number in **Explain a flow**
(it starts on the latest alert) and press **Explain prediction**. Then Reset.

**5. Detection logs (1 min).** Every prediction above is stored in SQLite. Search, filter, export.
Type a record id (or tick a row) and press **Explain**: the stored feature values are scored again by the same model.

**6. If asked about the research.** The model comparison, the global feature importance and the data audit are
not part of the app; they are in the report (`docs/WRITEUP.md`, `docs/AUDIT.md`, `results/`, `docs/figures/`).
Say: "I also checked my own work": 0 overlap, 0 duplicates, 30/30 metrics reproduced, and one feature,
IAT, behaves like a capture identifier, so 87.8% probably overstates performance on a new network.
Saying this yourself, before the teacher finds it, is a strength. If you want to show those pages
live, they still run: `PYTHONPATH=app streamlit run app/research/data_audit.py` (see `app/research/README.md`).

**Closing line (use this one):** "The 100 KB and 1 ms budgets are met. 99% detection holds for
flood attacks (DDoS, DoS, Mirai). Overall macro-F1 is 87.8%, because Web and brute-force
attacks are hard to separate from normal traffic."

## 4. Questions a teacher is likely to ask

**Did you train the models yourself?**
Yes. `scripts/run_experiments.py` trains every model (2 tasks, 4 feature sets, 6 models,
5 seeded splits) and `scripts/train_final.py` exports the shipped ones. The numbers in the
app come from those runs.

**How big is the dataset and how old is it?**
CICIoT2023 was released in 2023. The full release has 46.7 million flows. I worked with a
public mirror of about 7.8 million of them (roughly 16.8%) and sampled 150,000 rows from it,
shared out over the 8 classes. Duplicates were removed (2,137), and there were no
infinite or missing values.

**Is 99% accuracy real?**
Only for the flood classes (DDoS, DoS, Mirai: 99.8% recall). Overall accuracy is 92.7% and
macro-F1 is 87.8%. Web attacks and brute-force are about 58% recall.

**What is the IAT feature and why does it matter?**
Without it, macro-F1 falls from 87.8% to 66.9%. Its values cluster in three near-constant
levels that line up with the traffic groups, and the audit (`docs/AUDIT.md`; the audit page is kept
for the report in `app/research/`) shows that its *fine* values act almost like a capture identifier: coarsening
IAT to its three levels gives the same score as removing it, and 1e4-wide IAT buckets predict the
34-way label with 77.5% purity (chance 16%). I did not verify why. So the 87.8% probably
overstates performance on an unseen network; stress tests that hold out whole IAT buckets give
43% to 62%, which are harsh and confounded, so the true figure is unknown.

**Did you check for data leakage?**
Yes, with `scripts/audit.py`. No row is in both train and test (5 splits), there are no
duplicate rows across the split, mutual information and preprocessing are fitted on training
rows only, and 30 of 30 retrained configurations reproduce the stored metrics. What I found is
not leakage in that sense but a shortcut feature plus random row splits (see above). I did
not retrain: there was no bug to fix, so I kept the results and corrected the claims.

**What do the severity levels mean?**
They are bands of the threat score (1 minus the probability of Benign): Critical at least
0.90, High at least 0.70, Medium at least 0.50, Low at least 0.20, Clear below. They show
how sure the model is, not how damaging the attack is.

**Why not use all 46 features, or only 10?**
I tested 46, 20, 15 and 10 using mutual information. Going from 46 to 10 costs about 2.5 F1
points and does not shrink tree models, so the shipped default uses all 46.

**What are the limits?**
- Splits are random by row, so flows from the same capture session may appear on both sides.
- Only a subset of the dataset was used.
- Hyperparameters were tuned using split 0's training rows.
- The model is tiny, but Python and scikit-learn are not, so this is not yet a device test.
- No real gateway hardware was tested.
- RAM figures are the Python heap only.
- `run.bat` was written but not run on Windows by me.

**Why is latency about 0.6–1 ms in the app but 0.34 ms in the table?**
The table is a clean single-thread benchmark. Inside Streamlit there is extra overhead.

**Did you check on any other data?**
Only on more rows of the same dataset: 22,037 rows of CICIoT2023's test file, after removing rows
already in my sample. Accuracy 99.5%, 6-class macro-F1 91.4%, 11.5% false alarms. That is not an
independent external dataset (same recordings), it has no Web or brute-force rows left, and 74% of
it is DDoS, so it flatters the model. I did not test on another dataset or on real gateway hardware.

Full list of 60+ viva questions with answers: [VIVA_GUIDE.md](VIVA_GUIDE.md).

## 5. If something goes wrong

- **Prefer the old look?** Double-click `Start_IoTShield_Previous_UI.bat` (same models and results, port 8502).

- **Blank page or old data:** refresh the browser.
- **Port busy:** `streamlit run app/streamlit_app.py --server.port 8502`
- **Missing package:** `pip install -r requirements.txt`
- **Screenshots as a backup:** see `docs/screenshots/`.
