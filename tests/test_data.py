import numpy as np
import pandas as pd
import pytest

from iotshield import config as C
from iotshield.data import DataLoader, allocate_equal, allocate_with_floor, sample_plan

from conftest import synthetic_frame


def test_all_34_labels_map_to_8_groups():
    assert len(C.LABEL_TO_GROUP) == 34
    assert set(C.LABEL_TO_GROUP.values()) == set(C.CLASSES_8)
    attacks = [k for k, v in C.LABEL_TO_GROUP.items() if v != "Benign"]
    assert len(attacks) == 33


def test_label_mapping_is_case_insensitive_and_strict():
    assert DataLoader.to_group("DDOS-PSHACK_FLOOD") == "DDoS"
    assert DataLoader.to_group(" Recon-PingSweep ") == "Recon"
    assert DataLoader.to_group("VulnerabilityScan") == "Recon"
    with pytest.raises(ValueError):
        DataLoader.to_group("NotAnAttack")


def test_add_targets_builds_group_and_binary(frame):
    assert set(frame[C.GROUP_COL]) == set(C.CLASSES_8)
    benign = frame[C.GROUP_COL] == "Benign"
    assert (frame.loc[benign, C.BINARY_COL] == 0).all()
    assert (frame.loc[~benign, C.BINARY_COL] == 1).all()


def test_clean_removes_inf_nan_duplicates_and_conflicts():
    df = synthetic_frame(5)[C.FEATURES + [C.LABEL_COL]].reset_index(drop=True)
    df.loc[0, "Rate"] = np.inf
    df.loc[1, "IAT"] = np.nan
    dup = df.iloc[[2]].copy()
    conflict = df.iloc[[3]].copy()
    conflict[C.LABEL_COL] = "XSS"
    dirty = pd.concat([df, dup, conflict], ignore_index=True)
    clean, stats = DataLoader.clean(dirty)
    assert stats["rows_inf"] == 1 and stats["rows_nan"] == 1
    assert stats["rows_duplicate"] == 1
    assert stats["rows_label_conflict"] == 2      # both rows of the disagreeing pair
    assert len(clean) == len(dirty) - 1 - 1 - 1 - 2
    assert np.isfinite(clean[C.FEATURES].to_numpy()).all()
    assert not clean.duplicated(subset=C.FEATURES).any()


def test_allocate_equal_respects_caps_and_total():
    alloc = allocate_equal(100, {"a": 10, "b": 80, "c": 80})
    assert alloc["a"] == 10 and sum(alloc.values()) == 100
    assert abs(alloc["b"] - alloc["c"]) <= 1


def test_allocate_with_floor_gives_small_subtypes_their_floor():
    alloc = allocate_with_floor(1000, {"big": 100_000, "small": 300, "tiny": 50}, floor=200)
    assert sum(alloc.values()) == 1000
    assert alloc["tiny"] == 50 and alloc["small"] >= 200


def test_sample_plan_hits_total_and_covers_every_label():
    counts = {lab: 100_000 for lab in C.LABEL_TO_GROUP}
    counts.update({"Uploading_Attack": 208, "DictionaryBruteForce": 2150, "XSS": 608})
    plan = sample_plan(counts, total=150_000)
    assert sum(plan.values()) == 150_000
    assert all(v > 0 for v in plan.values())
    assert plan["DictionaryBruteForce"] == 2150          # rare group: take everything


def test_build_sample_from_csv(tmp_path):
    src = synthetic_frame(40, seed=3)[C.FEATURES + [C.LABEL_COL]]
    src.loc[5, "Rate"] = np.inf
    path = tmp_path / "flows.csv"
    src.to_csv(path, index=False)
    sample, stats = DataLoader(path, chunksize=50).build_sample(total=200, seed=1)
    assert len(sample) == 200
    assert set(sample[C.GROUP_COL]) == set(C.CLASSES_8)
    assert stats["source_rows"] == len(src) and stats["source_rows_inf"] == 1
    assert np.isfinite(sample[C.FEATURES].to_numpy()).all()


def test_splits_are_stratified_disjoint_and_seeded(frame):
    s1 = DataLoader.make_splits(frame, seeds=[0, 1], test_size=0.25)
    s2 = DataLoader.make_splits(frame, seeds=[0], test_size=0.25)
    tr, te = s1[0]
    assert len(np.intersect1d(tr, te)) == 0 and len(tr) + len(te) == len(frame)
    assert np.array_equal(te, s2[0][1])                       # same seed, same split
    assert not np.array_equal(s1[0][1], s1[1][1])             # new seed, new split
    share = frame.iloc[te][C.GROUP_COL].value_counts(normalize=True)
    assert np.allclose(share.values, 1 / 8, atol=0.01)


def test_save_and_load_splits(tmp_path, frame):
    s = DataLoader.make_splits(frame, seeds=[0, 4])
    p = DataLoader.save_splits(s, tmp_path / "s.npz")
    back = DataLoader.load_splits(p)
    assert sorted(back) == [0, 4] and np.array_equal(back[4][0], s[4][0])


def test_xy_encodes_tasks(frame):
    X, y, classes = DataLoader.xy(frame, "binary")
    assert X.shape == (len(frame), 46) and classes == ["Benign", "Malicious"]
    _, y8, classes8 = DataLoader.xy(frame, "multiclass")
    assert classes8 == C.CLASSES_8 and set(y8) == set(range(8))
    with pytest.raises(ValueError):
        DataLoader.xy(frame, "regression")
