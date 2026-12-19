# Data

## Source

**CICIoT2023** (Neto et al., *Sensors* 23(13):5941, 2023; Canadian Institute for
Cybersecurity, University of New Brunswick). 105 IoT devices in a lab topology,
33 attacks in 7 groups plus benign traffic, 46 numeric features per flow window.
The full release has 46.7 M records.

`scripts/prepare_data.py` downloads a public mirror of the **original 46-feature
release** (merged CSVs re-split into train/validation/test by a Kaggle uploader):

```
https://huggingface.co/datasets/bhoomig0630/ciciot2023  (archive (1).zip, ~500 MB)
```

The mirror holds **7,845,673 rows**, about 16.8 % of the 46.7 M records. Its
class mix: DDoS 72.8 %, DoS 17.3 %, Mirai 5.6 %, Benign 2.4 %, Spoofing 1.0 %,
Recon 0.8 %, Web 0.05 %, BruteForce 0.03 %. All 34 labels are present; the
rarest, Uploading_Attack, has 208 rows. To use the official files from UNB
instead, pass them with `--source` (a zip, one CSV, or a folder of CSVs): the loader only needs the 46
feature columns and `label`.

> Several Hugging Face repositories called "CIC-IoT-2023" hold a later, re-extracted
> version with 39 features (e.g. `Time_To_Live`, `IGMP`, no `flow_duration`).
> IoTShield's schema is the original 46 features, so those mirrors will not load.

## Sample (`processed/ciciot2023_sample150k.parquet`)

Built in two streaming passes, so the 7.8 M rows never sit in memory at once:

1. Count the 34 labels.
2. Read every row; drop rows with infinite or missing values (the mirror has none);
   keep each row with a label-specific probability (1.6 × its planned share).
3. Remove exact duplicates and rows whose features match a row with a different
   label (2,137 duplicates removed, 0 conflicts), then draw the final plan.

**Plan (capped stratified):** the 150,000 rows are shared evenly over the 8
classes; a class that has fewer clean rows gives up the difference (Web has
3,982, BruteForce 2,058). Inside each class the quota is spread over the
original labels in proportion to their size, with a floor of 500 rows (or
everything there is), so small sub-types such as DDoS-SlowLoris and
Recon-PingSweep are not reduced to a handful of rows.

| Class | Rows | Class | Rows |
|---|---:|---|---:|
| Benign | 23,993 | Web | 3,982 |
| DDoS | 23,994 | BruteForce | 2,058 |
| DoS | 23,993 | Spoofing | 23,993 |
| Recon | 23,993 | Mirai | 23,994 |

This mix is far more balanced than the source, where DDoS is 72.8 % of rows and
Benign 2.4 %. Accuracy on this sample therefore weighs the hard minority classes
far more than real traffic would; the per-class recalls and the benign
false-positive rate do not depend on the mix.

## Splits (`processed/splits.npz`)

Five 80/20 train/test splits with seeds 0–4, stratified on the 34-way label, so
every sub-type keeps its share on both sides. Every model uses the same splits.

## Demo traffic (`demo/holdout_traffic.csv`, committed)

3,001 rows drawn from the **split-0 test set** in proportion to the sample's
class mix, in random order. The shipped models were trained on split 0's
training rows, so the app's samples, bulk demo and traffic replay are flows those
models never saw. Columns: the 46 features, `label` (34-way), `group` (8-way)
and `is_malicious`.

## Audit note

`scripts/audit.py` (results in `results/audit.json`, discussion in `docs/AUDIT.md`) checked this
sample: 0 exact duplicates, 0 rows shared between train and test in any of the five splits, and
no capture or session identifier is retained, so splits are by row. The IAT feature behaves
almost like a capture identifier (see `docs/AUDIT.md`); the cause was not verified.
