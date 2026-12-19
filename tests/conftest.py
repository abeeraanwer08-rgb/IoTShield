"""Shared fixtures: a small synthetic CICIoT2023-shaped dataset and fitted bundles."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from iotshield import config as C  # noqa: E402
from iotshield.data import DataLoader  # noqa: E402
from iotshield.models import ModelTrainer  # noqa: E402

# one representative raw label per group
GROUP_LABEL = {
    "Benign": "BenignTraffic", "DDoS": "DDoS-ICMP_Flood", "DoS": "DoS-UDP_Flood",
    "Recon": "Recon-PortScan", "Web": "SqlInjection", "BruteForce": "DictionaryBruteForce",
    "Spoofing": "DNS_Spoofing", "Mirai": "Mirai-udpplain",
}


def synthetic_frame(n_per_class: int = 60, seed: int = 0) -> pd.DataFrame:
    """Rows whose first few features shift with the class, the rest noise."""
    rng = np.random.default_rng(seed)
    rows, labels = [], []
    for g, lab in GROUP_LABEL.items():
        k = C.CLASSES_8.index(g)
        X = rng.lognormal(mean=1.0, sigma=0.5, size=(n_per_class, len(C.FEATURES)))
        X[:, 0] += 10 * k                     # flow_duration: strongly informative
        X[:, 4] += 3 * k + rng.normal(0, 1, n_per_class)   # Rate: informative
        X[:, 2] = k % 3                       # Protocol Type: discrete
        rows.append(X)
        labels += [lab] * n_per_class
    df = pd.DataFrame(np.vstack(rows), columns=C.FEATURES)
    df[C.LABEL_COL] = labels
    return DataLoader.add_targets(df)


@pytest.fixture(scope="session")
def frame() -> pd.DataFrame:
    return synthetic_frame()


@pytest.fixture(scope="session")
def xy(frame):
    return DataLoader.xy(frame, "multiclass")


def make_bundle(frame: pd.DataFrame, model: str = "DecisionTree-pruned", k: int | None = 10) -> dict:
    X, y, classes = DataLoader.xy(frame, "multiclass")
    trainer = ModelTrainer(n_jobs=1, params={"DecisionTree-pruned": {"ccp_alpha": 0.0}})
    pipe, _ = trainer.fit(trainer.build(model, k=k), X, y)
    return {"name": model, "model": model, "task": "multiclass", "classes": classes,
            "features": list(C.FEATURES), "pipeline": pipe, "feature_set": f"top{k}"}


@pytest.fixture(scope="session")
def tree_bundle(frame):
    return make_bundle(frame, "DecisionTree-pruned")


@pytest.fixture(scope="session")
def forest_bundle(frame):
    return make_bundle(frame, "RandomForest-small")


@pytest.fixture(scope="session")
def nb_bundle(frame):
    return make_bundle(frame, "GaussianNB")
