"""Data audit: independent checks of the experiments (reads results/audit.json)."""

import altair as alt
import pandas as pd
import streamlit as st

import common

common.page_header(
    "Data audit",
    "Independent checks of the experiments: what holds up, and what does not. "
    "Produced by `scripts/audit.py`; nothing here retrains or changes the shipped models.",
    "shield-check")

A = common.audit()
if A is None:
    st.warning("results/audit.json not found. Run `python scripts/audit.py` to create it.")
    st.stop()

splits = A["split_rows"]
rep = A["reproduction"]
iat_only = A["iat_only_tree_depth4"]
blocked = common.audit_csv("audit_iat_blocked_cv.csv")
abl = common.audit_csv("audit_iat_ablation.csv")


def f1_of(df, **kw):
    q = df
    for k, v in kw.items():
        q = q[q[k] == v]
    return float(q["f1_macro"].iloc[0])


rs = f1_of(blocked, cv="random 5-fold (reference)", model="RandomForest-small", variant="with IAT")
bl = f1_of(blocked, cv="blocked by IAT bucket", model="RandomForest-small", variant="with IAT")
common.kpi_cards([
    dict(label="Train / test overlap", value=f"{sum(r['index_overlap'] for r in splits)}", icon="shield-check",
         tone="green", sub="rows shared, all 5 splits"),
    dict(label="Duplicate rows", value=f"{sum(r['exact_feature_duplicates_test_in_train'] for r in splits)}",
         icon="database", tone="green", sub="identical test row found in train"),
    dict(label="Metrics reproduced", value=f"{rep['n_exact']} / {rep['n_configs']}", icon="check",
         tone="green", sub=f"retrained, max difference {rep['max_abs_diff']:.0e}"),
    dict(label="Capture shortcut", value=f"{100 * (rs - bl):.0f} pts", icon="shield-alert", tone="red",
         sub="macro-F1 lost when IAT buckets are held out"),
])

common.notice(
    "**Bottom line.** The experiments are clean in the narrow sense: no row appears in both training and test, "
    "preprocessing and feature selection use training rows only, and every number can be regenerated. "
    "The weakness is the *evaluation design*: with random row splits, the **IAT** column acts almost like a "
    "capture identifier, so the headline 87.8 % macro-F1 probably overstates performance on unseen networks. "
    "On unseen captures the true figure could lie anywhere between the stress-test results (43 % to 62 %) "
    "and the headline 88 %; this audit cannot narrow that range.", tone="amber", ico="gauge")

# ------------------------------------------------------------------ passed checks
with common.card("passed"):
    common.card_title("Checks that passed", "Each line is computed by scripts/audit.py", "check")
    mi = A["mutual_information"]
    pre = A["preprocessor"]
    tun = A["tuning_scope"]["split0_minus_mean_of_splits_1to4"]
    rows = [
        ("Train and test rows are disjoint", "Pass", f"0 shared row indices in every one of the 5 splits; "
                                                    f"train + test = all {A['sample_rows']:,} rows"),
        ("No duplicate flows across the split", "Pass",
         "0 exact feature-vector duplicates in the sample and 0 test rows identical to a training row"),
        ("Mutual information uses training rows only", "Pass",
         f"scores recomputed on training rows match the stored ones (max difference "
         f"{max(m['stored_vs_recomputed_on_train_max_abs_diff'] for m in mi):.0e}); computing them on all rows "
         f"would give different scores (difference {max(m['stored_vs_computed_on_all_rows_max_abs_diff'] for m in mi):.3f})"),
        ("Preprocessing is fitted on training rows only", "Pass",
         "medians equal the training medians (not the all-rows medians); refitting with the test rows "
         "multiplied by 1000 changes nothing" if pre["fit_independent_of_test_rows"] else "see audit.json"),
        ("Demo flows were never seen in training", "Pass",
         f"{A['holdout_demo']['rows']:,} demo rows: {A['holdout_demo']['in_split0_train']} in the training set, "
         f"{A['holdout_demo']['in_split0_test']:,} in the split-0 test set"),
        ("Every reported metric is reproducible", "Pass",
         f"{rep['n_configs']} configurations retrained from scratch match results/runs.csv "
         f"(max difference {rep['max_abs_diff']:.0e}); summary.csv and 96 confusion matrices recompute exactly"),
        ("Hyper-parameter tuning did not inflate results", "Pass",
         f"split-0 macro-F1 is {abs(tun['RandomForest-small']):.4f} "
         f"{'lower' if tun['RandomForest-small'] < 0 else 'higher'} than the mean of splits 1-4 for the small forest "
         "(tuning used split-0 training rows only)"),
    ]
    common.html_table([(f"<b>{common.html.escape(a)}</b>", common.badge(b, "green"), common.md_inline(c))
                       for a, b, c in rows], ["Check", "Result", "Evidence"], ["26%", "9%", "65%"])

# ------------------------------------------------------------------ IAT
st.markdown("")
left, right = st.columns(2, gap="medium")
with left, common.card("purity"):
    common.card_title("IAT behaves like a capture identifier",
                      "Share of flows whose 34-way label equals the majority label of their IAT bucket",
                      "target")
    pur = A["iat_structure"]["bucket_purity"]
    dfp = pd.DataFrame([{"bucket width": f"{float(k):,.0f}", "buckets": v["buckets"],
                         "Real labels": v["label34_purity"], "Shuffled labels (chance)": v["label34_purity_shuffled"]}
                        for k, v in pur.items()])
    long = dfp.melt(["bucket width", "buckets"], var_name="series", value_name="purity")
    ch = alt.Chart(long).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("bucket width:N", sort=None, title="IAT rounded to buckets of this width", axis=alt.Axis(labelAngle=0)),
        xOffset="series:N", y=alt.Y("purity:Q", title="Label purity", axis=alt.Axis(format="%"),
                                   scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("series:N", scale=alt.Scale(domain=["Real labels", "Shuffled labels (chance)"],
                                                     range=[common.SERIES, common.SOFT]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["bucket width", "buckets", "series", alt.Tooltip("purity:Q", format=".1%")])
    st.altair_chart(common.style(ch.properties(height=320)), width="stretch")
    st.caption(f"{A['iat_structure']['distinct_values']:,} distinct IAT values, but only "
               f"{pur['1e+04']['buckets']} buckets at width 10,000. Real traffic timings would not cluster "
               "this tightly. The cause is not verified here; it looks like a capture or extraction artefact.")
with right, common.card("ablation"):
    common.card_title("Where the accuracy comes from", "Split-0 macro-F1 when IAT is changed", "bars")
    order = ["raw IAT", "IAT coarsened to 3 levels", "no IAT", "no IAT, Number, Weight"]
    ab = abl.copy()
    ch = alt.Chart(ab).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("variant:N", sort=order, title=None, axis=alt.Axis(labelLimit=220)),
        yOffset="model:N", x=alt.X("f1_macro:Q", title="Macro-F1", axis=alt.Axis(format="%"),
                                   scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("model:N", legend=alt.Legend(orient="bottom", title=None),
                        scale=alt.Scale(domain=list(ab["model"].unique()),
                                        range=["#1E3F8F", "#5B86D6", "#A9C1EB"][:ab["model"].nunique()])),
        tooltip=["variant", "model", alt.Tooltip("f1_macro:Q", format=".1%")])
    st.altair_chart(common.style(ch.properties(height=320)), width="stretch")
    st.caption("Reducing IAT to its 3 coarse levels is as damaging as removing it, because Weight, Number and "
               "Rate already predict the level (99.97 % accuracy). The gain comes from IAT's fine-grained values.")

left, right = st.columns(2, gap="medium")
with left, common.card("blocked"):
    common.card_title("Stress test: hold out whole IAT buckets",
                      "5-fold CV where flows with the same IAT bucket never appear on both sides", "layers")
    bl_df = blocked.copy()
    bl_df["setting"] = bl_df["cv"].map({"random 5-fold (reference)": "Random folds", "blocked by IAT bucket": "IAT buckets held out"})
    ch = alt.Chart(bl_df).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("model:N", title=None, axis=alt.Axis(labelAngle=0)), xOffset="setting:N",
        y=alt.Y("f1_macro:Q", title="Macro-F1", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("setting:N", scale=alt.Scale(domain=["Random folds", "IAT buckets held out"],
                                                      range=[common.SERIES, common.CRITICAL]),
                        legend=alt.Legend(orient="bottom", title=None)),
        column=alt.Column("variant:N", title=None),
        tooltip=["model", "variant", "setting", alt.Tooltip("f1_macro:Q", format=".1%")])
    st.altair_chart(common.style(ch.properties(height=300, width=160)), width="stretch")
    g = A["iat_blocked_cv_groups"]["groups_per_class"]
    st.caption("A harsh proxy for 'unseen captures', and confounded: Benign, BruteForce, Spoofing and Web have only "
               f"{min(g['Benign'], g['BruteForce'])}-{max(g['Spoofing'], g['Web'])} IAT buckets each, so a held-out bucket "
               "removes a large part of the class from training. Read it as a lower bound, not an estimate.")
with right, common.card("counter"):
    common.card_title("What happens if IAT is changed?", "Shipped RandomForest-small, split-0 test flows", "gauge")
    cf = A["counterfactual_IAT_on_shipped_model"]
    tbl = pd.DataFrame([
        ("Flood flows, as recorded", f"{100 * cf['flood_flows']['flagged']:.1f} % flagged",
         f"{100 * cf['flood_flows']['class_correct']:.1f} % correct class"),
        ("Flood flows, IAT set to 0", f"{100 * cf['flood_IAT_set_to_0']['flagged']:.1f} % flagged",
         f"{100 * cf['flood_IAT_set_to_0']['class_correct']:.1f} % correct class"),
        ("Benign flows, IAT set to 8.3e7", f"{100 * cf['benign_IAT_set_to_8.3e7']['flagged']:.1f} % flagged",
         f"{100 * cf['benign_flows']['false_positive_rate']:.1f} % flagged as recorded"),
        ("Recon / web / brute-force / spoofing, IAT set to 8.3e7", "",
         f"{100 * cf['nonflood_attacks']['class_correct_IAT_set_to_8.3e7']:.1f} % correct class "
         f"(was {100 * cf['nonflood_attacks']['class_correct']:.1f} %)"),
    ], columns=["Test", "Detection", "Classification"])
    common.html_table([(f"<b>{common.html.escape(a)}</b>", b, c) for a, b, c in tbl.itertuples(index=False)],
                      list(tbl.columns), ["38%", "24%", "38%"])
    st.caption("Changing IAT alone creates flows that real traffic would not produce (Weight and IAT disagree), so "
               "this shows that the model *uses* IAT, not what a real flood would do on another network.")

# ------------------------------------------------------------------ limits
with common.card("limits"):
    common.card_title("Limitations that remain", "Not fixed by this audit", "list")
    nn = A["nearest_neighbour_distance_no_IAT"]
    sel = A["default_selection"]
    st.markdown(f"""
- **Random row splits.** {100 * nn['share_test_within_0.05']:.0f} % of test flows have a training flow within 0.05 standard
  deviations in the other 45 features, so many test flows are near-copies of training flows.
- **No capture or session identifiers** were kept in the 150,000-row sample, so a true session-held-out
  evaluation is impossible here. The IAT-bucket test above is only a proxy.
- **The default model was chosen on the same test splits** it is reported on (best of {sel['candidates_in_budget']}
  in-budget configurations; the top two differ by {100 * (sel['top3'][0]['f1'] - sel['top3'][1]['f1']):.1f} points, about as
  much as the split-to-split spread). The optimism is probably small but is not measured.
- **Subset of the dataset.** The sample comes from a public mirror holding about 16.8 % of the full release.
- **Models were trained on 120,000 rows**, the training part of each split, not on all 150,000.
  The shipped models are the split-0 models.
- **Latency and size** were measured on one Linux machine in Python; no gateway hardware was tested.
""")
