"""Why is crop recognition weak for native-script text? For each language: is the gold crop ranked first by the
name prototypes / kNN vote / combination (ranking problem), and how often does a correct top-1 fall below the
floor (calibration problem)? No model calls.
Sets: translated KCC queries (kcc_mt, en/hi/mr/te) and 300 held-out-style Telugu / Marathi bank answers
(their own bank entry is excluded from the kNN vote).
Usage: python diag_crop.py DEMO_DIR
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from classify import NO_CROP, OTHER_CROP, crop_label, load_taxonomy, softmax  # noqa: E402
from search import Classifier, trunc  # noqa: E402

D = Path(sys.argv[1]); C = D / "cls"
_, _, _, crops, _, _ = load_taxonomy()
clf = Classifier(C)
CL = clf.crops
UN = (OTHER_CROP, NO_CROP)
listed = np.array([c not in UN for c in CL])


def parts(X, self_ids=None):
    X = trunc(X)
    V, nn = clf.bank.search(X, clf.k + 1)
    knn = np.zeros((len(X), len(CL)), np.float32)
    for r in range(len(X)):
        keep = (nn[r] >= 0) & ((nn[r] != self_ids[r]) if self_ids is not None else True)
        ids, w = nn[r][keep][:clf.k], np.maximum(V[r][keep][:clf.k], 0)
        np.add.at(knn[r], clf.yc[ids], w / max(w.sum(), 1e-9))
    P = np.full((len(X), len(CL)), -1.0, np.float32)
    A = X @ clf.Pc.T
    for j in np.unique(clf.pc_owner):
        P[:, j] = A[:, clf.pc_owner == j].max(1)
    combo = clf.w_knn * knn + (1 - clf.w_knn) * softmax(P, clf.temp)
    return dict(proto=P, knn=knn, combo=combo)


def report(name, X, gold, self_ids=None):
    S = parts(X, self_ids)
    gold = np.array(gold, dtype=object)
    lab = np.array([g not in UN and g is not None for g in gold])
    row = dict(set=name, n=int(lab.sum()))
    for k, M in S.items():
        Ml = np.where(listed, M, -9)
        top = np.array([CL[i] for i in Ml.argmax(1)], dtype=object)
        row[f"{k}_top1"] = round(float((top[lab] == gold[lab]).mean()), 2)
        rank = [int((Ml[i] > Ml[i, CL.index(g)]).sum()) + 1 for i, g in enumerate(gold) if lab[i]]
        row[f"{k}_in_top3"] = round(float(np.mean([r <= 3 for r in rank])), 2)
    M = S["combo"]
    best = np.where(listed, M, -9).max(1)
    top = np.array([CL[i] for i in np.where(listed, M, -9).argmax(1)], dtype=object)
    ok = (top == gold) & lab
    row["combo_correct_but_below_floor"] = round(float((ok & (best < clf.floor_c)).sum() / max(ok.sum(), 1)), 2)
    row["mean_best_score"] = round(float(best[lab].mean()), 3)
    return row


rows = []
Q = pd.read_json(D / "native" / "native_queries.jsonl", lines=True)
E = np.load(D / "native" / "emb_native.npy")
for L in ("en", "hi", "mr", "te"):
    m = ((Q.set == "kcc_mt") & (Q.lang == L)).to_numpy()
    rows.append(report(f"kcc_mt/{L}", E[m], [crop_label(c, crops) for c in Q.crop[m]]))
nat = pd.read_json(C / "bank_native.jsonl", lines=True)
En = np.load(C / "emb_bank_native.npy")
offset = clf.bank.n - len(nat)                                  # native answers are the last block of the bank
rng = np.random.default_rng(3)
for L in ("te", "mr"):
    idx = np.flatnonzero((nat.lang == L).to_numpy() & nat.crop.map(lambda c: crop_label(c, crops) not in UN).to_numpy())
    idx = rng.choice(idx, 300, replace=False)
    rows.append(report(f"bank_answers/{L}", En[idx], [crop_label(c, crops) for c in nat.crop.iloc[idx]], idx + offset))
print(pd.DataFrame(rows).to_string(index=False))
print("floor_crop", clf.floor_c)

# ---------------------------------------------------------------- variants: crop centroids from labelled bank items
lab = pd.read_parquet(C / "clf_bank_labels.parquet")
B = trunc(np.load(C / "clf_bank.npy"))
script = np.array(["latin"] * (len(lab) - len(nat)) + [{"te": "telugu", "mr": "deva"}[l] for l in nat.lang])
script[(lab.source == "kcc_answer").to_numpy()] = "deva_or_latin"
held = set()
samples = {}
for L in ("te", "mr"):
    idx = np.flatnonzero((nat.lang == L).to_numpy() & nat.crop.map(lambda c: crop_label(c, crops) not in UN).to_numpy())
    idx = np.random.default_rng(5).choice(idx, 300, replace=False)
    samples[L] = idx
    held |= set((idx + offset).tolist())
keep = np.array([i not in held for i in range(len(lab))])


def centroids(by_script):
    cents, owner = [], []
    for j, c in enumerate(CL):
        if c in UN:
            continue
        m = keep & (clf.yc == j)
        groups = [m & (script == s) for s in np.unique(script)] if by_script else [m]
        for g in groups:
            if g.sum() >= 5:
                v = B[g].mean(0); cents.append(v / np.linalg.norm(v)); owner.append(j)
    return np.array(cents), np.array(owner)


def proto_scores(X, P, owner):
    S = np.full((len(X), len(CL)), -1.0, np.float32); A = X @ P.T
    for j in np.unique(owner):
        S[:, j] = A[:, owner == j].max(1)
    return S


Cg, og = centroids(False)
Cs, os_ = centroids(True)
rows = []
sets = []
for L in ("en", "hi", "mr", "te"):
    m = ((Q.set == "kcc_mt") & (Q.lang == L)).to_numpy()
    sets.append((f"kcc_mt/{L}", E[m], [crop_label(c, crops) for c in Q.crop[m]], None))
for L in ("te", "mr"):
    idx = samples[L]
    sets.append((f"bank_answers/{L}", En[idx], [crop_label(c, crops) for c in nat.crop.iloc[idx]], idx + offset))
for name, X, gold, self_ids in sets:
    X = trunc(X)
    base = parts(X, self_ids)
    names = base["proto"]
    cg, cs = proto_scores(X, Cg, og), proto_scores(X, Cs, os_)
    sm = lambda M: softmax(M, clf.temp)
    variants = {"current(knn+names)": base["combo"], "centroid": cg, "centroid_by_script": cs,
                "knn+names+centroid": (base["knn"] + sm(names) + sm(cs)) / 3,
                "names+centroid_by_script": (sm(names) + sm(cs)) / 2,
                "knn+centroid_by_script": (base["knn"] + sm(cs)) / 2}
    gold = np.array(gold, dtype=object); labm = np.array([g not in UN for g in gold])
    row = dict(set=name)
    for k, M in variants.items():
        Ml = np.where(listed, M, -9)
        row[k] = round(float((np.array([CL[i] for i in Ml.argmax(1)], dtype=object)[labm] == gold[labm]).mean()), 2)
    rows.append(row)
print("\n== top-1 crop accuracy by variant (bank items of the test samples held out of centroids and kNN)")
print(pd.DataFrame(rows).to_string(index=False))
