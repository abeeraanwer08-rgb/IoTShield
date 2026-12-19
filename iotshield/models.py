"""ModelTrainer: the model zoo, pipeline assembly, timed fitting and light tuning."""

from __future__ import annotations

import io
import time
from dataclasses import dataclass, field

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from . import config as C
from .features import FeatureSelector
from .preprocessing import Preprocessor

MODEL_NAMES: list[str] = [
    "GaussianNB", "DecisionTree", "DecisionTree-pruned",
    "RandomForest", "RandomForest-small", "MLP",
]

# Preprocessing per model family (see Preprocessor): trees need none, Naive Bayes
# gets log scaling, the MLP gets a 100-point quantile map to a normal.
PREP_METHOD: dict[str, str] = {
    "GaussianNB": "log",
    "DecisionTree": "none",
    "DecisionTree-pruned": "none",
    "RandomForest": "none",
    "RandomForest-small": "none",
    "MLP": "quantile",
}

# Attributes only needed to continue training; dropped before export.
_TRAINING_ONLY = ("_optimizer", "_best_coefs", "_best_intercepts", "_no_improvement_count")


def compressed_size_kb(obj) -> float:
    buf = io.BytesIO()
    joblib.dump(obj, buf, compress=3)
    return buf.getbuffer().nbytes / 1024


def set_n_jobs(pipeline: Pipeline, n_jobs: int) -> Pipeline:
    """Set ``n_jobs`` on every step that has it (inference runs single-threaded,
    as it would on a gateway)."""
    for _, step in pipeline.steps:
        if hasattr(step, "n_jobs"):
            step.n_jobs = n_jobs
    return pipeline


@dataclass
class ModelTrainer:
    """Builds and fits ``FeatureSelector -> Preprocessor -> model`` pipelines.

    ``params`` holds per-model hyper-parameter overrides; the tuned values for the
    pruned tree and the small forest are put here by :meth:`tune`.
    """

    n_jobs: int = -1
    params: dict[str, dict] = field(default_factory=dict)

    # ------------------------------------------------------------------ zoo
    def make_model(self, name: str, seed: int = 0):
        p = dict(self.params.get(name, {}))
        if name == "GaussianNB":
            return GaussianNB(**p)
        if name == "DecisionTree":
            return DecisionTreeClassifier(random_state=seed, **p)
        if name == "DecisionTree-pruned":
            p.setdefault("ccp_alpha", 1e-4)
            p.setdefault("min_samples_leaf", 5)
            return DecisionTreeClassifier(random_state=seed, **p)
        if name == "RandomForest":
            p.setdefault("n_estimators", 100)
            return RandomForestClassifier(random_state=seed, n_jobs=self.n_jobs, **p)
        if name == "RandomForest-small":
            # Few trees grown best-first to a leaf budget, each considering every
            # feature at a split: far stronger per KB than depth-capped trees with
            # sqrt-feature sampling (see results/tuning.json for the grid).
            p.setdefault("n_estimators", 3)
            p.setdefault("max_leaf_nodes", 256)
            p.setdefault("max_features", None)
            p.setdefault("min_samples_leaf", 5)
            return RandomForestClassifier(random_state=seed, n_jobs=self.n_jobs, **p)
        if name == "MLP":
            p.setdefault("hidden_layer_sizes", (64, 32))
            p.setdefault("early_stopping", True)
            p.setdefault("validation_fraction", 0.1)
            p.setdefault("n_iter_no_change", 10)
            p.setdefault("max_iter", 200)
            p.setdefault("batch_size", 256)
            return MLPClassifier(random_state=seed, **p)
        raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")

    def build(self, name: str, k: int | None = None, scores: np.ndarray | None = None,
              seed: int = 0, exclude: list[str] | None = None) -> Pipeline:
        return Pipeline([
            ("select", FeatureSelector(k=k, scores=scores, exclude=exclude, random_state=seed)),
            ("prep", Preprocessor(method=PREP_METHOD[name])),
            ("model", self.make_model(name, seed)),
        ])

    @staticmethod
    def strip(pipeline: Pipeline) -> Pipeline:
        """Drop state that only matters for further training (the MLP's Adam
        moment estimates and early-stopping weight copies). Predictions are
        unchanged; the saved MLP shrinks to roughly the size of its weights."""
        model = pipeline.named_steps["model"]
        for attr in _TRAINING_ONLY:
            if hasattr(model, attr):
                setattr(model, attr, None)
        return pipeline

    @classmethod
    def fit(cls, pipeline: Pipeline, X, y) -> tuple[Pipeline, float]:
        t0 = time.perf_counter()
        pipeline.fit(X, y)
        elapsed = time.perf_counter() - t0
        return cls.strip(pipeline), elapsed

    # ------------------------------------------------------------------ tuning
    def tune(self, X, y, k: int | None, scores: np.ndarray | None, seed: int = 0,
             exclude: list[str] | None = None, max_size_kb: float = C.EDGE_MAX_SIZE_KB,
             tol: float = 0.002) -> dict:
        """Pick hyper-parameters for the two "lightweight" models on an inner
        validation split of the training data (the test data is never used).

        * Pruned tree: cost-complexity pruning. Among the candidate ``ccp_alpha``
          values, take the largest (smallest tree) whose validation macro-F1 is
          within ``tol`` of the best.
        * Small forest: grid over number of trees x leaves per tree; take the best
          validation macro-F1 whose compressed pipeline fits in ``max_size_kb``.
        """
        Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, random_state=seed,
                                              stratify=y)
        sel = FeatureSelector(k=k, scores=scores, exclude=exclude).fit(Xtr, ytr)
        prep = Preprocessor(method="none").fit(sel.transform(Xtr))
        Ztr, Zva = prep.transform(sel.transform(Xtr)), prep.transform(sel.transform(Xva))
        report: dict = {}

        # --- pruned decision tree
        path = DecisionTreeClassifier(random_state=seed, min_samples_leaf=5) \
            .cost_complexity_pruning_path(Ztr, ytr)
        alphas = np.unique(path.ccp_alphas[path.ccp_alphas > 0])
        grid = np.unique(np.quantile(alphas, np.linspace(0.0, 0.995, 40)))
        rows = []
        for a in grid:
            m = DecisionTreeClassifier(random_state=seed, min_samples_leaf=5, ccp_alpha=a)
            m.fit(Ztr, ytr)
            rows.append((float(a), float(f1_score(yva, m.predict(Zva), average="macro")),
                         int(m.tree_.node_count)))
        best = max(r[1] for r in rows)
        alpha, f1, nodes = max((r for r in rows if r[1] >= best - tol), key=lambda r: r[0])
        self.params["DecisionTree-pruned"] = {"ccp_alpha": alpha, "min_samples_leaf": 5}
        report["DecisionTree-pruned"] = {"ccp_alpha": alpha, "val_f1_macro": f1,
                                         "nodes": nodes, "val_f1_best": best,
                                         "grid": rows}

        # --- small random forest
        rows = []
        for n_est in (3, 5, 10):
            for leaves in (64, 128, 256, 512):
                m = RandomForestClassifier(n_estimators=n_est, max_leaf_nodes=leaves,
                                           max_features=None, min_samples_leaf=5,
                                           random_state=seed, n_jobs=self.n_jobs).fit(Ztr, ytr)
                f1 = float(f1_score(yva, m.predict(Zva), average="macro"))
                size = compressed_size_kb(Pipeline([("select", sel), ("prep", prep),
                                                    ("model", m)]))
                rows.append({"n_estimators": n_est, "max_leaf_nodes": leaves,
                             "val_f1_macro": f1, "size_kb": size})
        fitting = [r for r in rows if r["size_kb"] <= max_size_kb] or \
            [min(rows, key=lambda r: r["size_kb"])]
        pick = max(fitting, key=lambda r: (r["val_f1_macro"], -r["size_kb"]))
        self.params["RandomForest-small"] = {"n_estimators": pick["n_estimators"],
                                             "max_leaf_nodes": pick["max_leaf_nodes"],
                                             "max_features": None,
                                             "min_samples_leaf": 5}
        report["RandomForest-small"] = {**pick, "grid": rows}
        return report
