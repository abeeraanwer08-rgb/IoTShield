"""Local explanations for single predictions.

* Tree models (decision tree, random forest): exact additive path decomposition
  (Saabas). The predicted probability of a class equals the root prior plus,
  for every split on the path, the change in class probability it caused; each
  change is credited to the split's feature. For a forest the per-tree terms
  are averaged, which matches ``predict_proba``.
* Other models (Naive Bayes, MLP): occlusion. Each feature in turn is replaced
  by its training median and the drop in the predicted class's probability is
  its contribution.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier


def _node_probs(tree: DecisionTreeClassifier) -> np.ndarray:
    v = tree.tree_.value[:, 0, :].astype(float)
    s = v.sum(axis=1, keepdims=True)
    return np.divide(v, s, out=np.zeros_like(v), where=s > 0)


def _path(tree: DecisionTreeClassifier, z: np.ndarray) -> np.ndarray:
    # sklearn grows trees depth-first, so node ids increase from root to leaf.
    return np.sort(tree.decision_path(z.reshape(1, -1)).indices)


def tree_contributions(tree: DecisionTreeClassifier, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(bias, contrib)`` with ``bias`` of shape (n_classes,) and
    ``contrib`` of shape (n_features, n_classes)."""
    probs = _node_probs(tree)
    nodes = _path(tree, z)
    contrib = np.zeros((z.shape[-1], probs.shape[1]))
    feat = tree.tree_.feature
    for parent, child in zip(nodes[:-1], nodes[1:]):
        contrib[feat[parent]] += probs[child] - probs[parent]
    return probs[nodes[0]], contrib


def forest_contributions(model, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(model, DecisionTreeClassifier):
        return tree_contributions(model, z)
    if isinstance(model, RandomForestClassifier):
        parts = [tree_contributions(t, z) for t in model.estimators_]
        return np.mean([p[0] for p in parts], axis=0), np.mean([p[1] for p in parts], axis=0)
    raise TypeError("path decomposition needs a decision tree or random forest")


def occlusion_contributions(model, z: np.ndarray, baseline: np.ndarray) -> np.ndarray:
    """Contribution of each (transformed) feature to every class probability:
    ``p(x) - p(x with feature j set to baseline_j)``."""
    z = z.reshape(1, -1)
    p0 = model.predict_proba(z)[0]
    probe = np.repeat(z, z.shape[1], axis=0)
    probe[np.arange(z.shape[1]), np.arange(z.shape[1])] = baseline
    return p0[None, :] - model.predict_proba(probe)


def decision_path_rules(tree: DecisionTreeClassifier, z: np.ndarray, raw: np.ndarray,
                        names: list[str], inverse, classes: list[str]) -> list[dict]:
    """Human-readable rules on the path of one sample through ``tree``.

    ``inverse(j, threshold)`` maps a threshold on transformed feature ``j`` back to
    raw units so rules read like ``Rate > 1,532``.
    """
    t = tree.tree_
    probs = _node_probs(tree)
    nodes = _path(tree, z)
    rules = []
    for depth, node in enumerate(nodes):
        leaf = t.children_left[node] == -1
        row = {
            "depth": depth,
            "node": int(node),
            "samples": int(t.n_node_samples[node]),
            "majority": classes[int(np.argmax(probs[node]))],
            "majority_share": float(probs[node].max()),
        }
        if leaf:
            row["rule"] = "leaf"
        else:
            j = int(t.feature[node])
            go_left = z[j] <= t.threshold[node]
            thr = inverse(j, float(t.threshold[node]))
            row.update({
                "feature": names[j],
                "rule": f"{names[j]} {'≤' if go_left else '>'} {thr:.6g}",
                "value": float(raw[j]),
                "threshold": thr,
            })
        rules.append(row)
    return rules
