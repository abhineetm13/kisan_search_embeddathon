"""Assign queries and documents to the fixed topic groups and crop list (taxonomy.json) with Param 2 Embedding vectors.

Methods (all vector arithmetic on stored embeddings; no other model):
  proto_max   score(class) = max cosine similarity to the class's prototype texts (description + example phrases)
  proto_mean  score(class) = cosine similarity to the mean of the class's prototype vectors
  knn / combo the kNN vote and its combination with prototypes are implemented in search.Classifier (FAISS-backed)
"Other" classes: bank items that fit no fixed class keep a label of their own (OTHER_CROP, NO_CROP, OTHER_GROUP), so a
query surrounded by them is assigned to "other" (= unassigned) instead of being forced into the nearest listed class.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
OTHER_GROUP, OTHER_CROP, NO_CROP = "other", "other_crop", "no_crop"
UNASSIGNED = {OTHER_GROUP, OTHER_CROP, NO_CROP}
GENERIC_CROP_LABELS = {"", "Others", "0"}


def load_taxonomy(path=HERE / "taxonomy.json"):
    tx = json.load(open(path, encoding="utf-8"))
    groups = [g["id"] for g in tx["groups"]]
    qtype2group = {q: g["id"] for g in tx["groups"] for q in g["kcc_qtypes"]}
    crops = [c["label"] for c in tx["crops"]]
    g_texts = [(g["id"], t) for g in tx["groups"] + tx.get("other_groups", []) for t in [g["description"]] + g["examples"]]
    c_texts = [(c["label"], t) for c in tx["crops"] for t in c["names"]]
    return tx, groups, qtype2group, crops, g_texts, c_texts


def is_missing(x):
    return x is None or (isinstance(x, float) and np.isnan(x)) or x is pd.NA or (isinstance(x, str) and x == "")


def group_label(qtype, q2g):
    """KCC query type -> fixed group, or OTHER_GROUP when it maps to none of them."""
    return q2g.get(qtype, OTHER_GROUP) if not is_missing(qtype) else OTHER_GROUP


def crop_label(crop, crops):
    """KCC crop -> listed crop, NO_CROP for generic labels, OTHER_CROP for crops outside the list."""
    if is_missing(crop) or crop in GENERIC_CROP_LABELS:
        return NO_CROP
    return crop if crop in crops else OTHER_CROP


def norm(E):
    """L2-normalise rows."""
    E = np.atleast_2d(np.asarray(E, dtype=np.float32))
    return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)


class Prototypes:
    def __init__(self, classes, owner, P):
        self.classes = list(classes)
        self.P = norm(P)
        self.owner = np.array([self.classes.index(o) for o in owner])
        self.mean = norm(np.stack([self.P[self.owner == i].mean(0) for i in range(len(self.classes))]))

    def scores(self, X, how="max"):
        X = norm(X)
        if how == "mean":
            return X @ self.mean.T
        S = X @ self.P.T
        out = np.full((len(X), len(self.classes)), -1.0, dtype=np.float32)
        for i in range(len(self.classes)):
            out[:, i] = S[:, self.owner == i].max(1)
        return out


def softmax(S, T):
    Z = (S - S.max(1, keepdims=True)) / T
    P = np.exp(Z)
    return P / P.sum(1, keepdims=True)
