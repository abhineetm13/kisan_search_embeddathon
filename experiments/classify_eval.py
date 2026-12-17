"""Can Param 2 Embedding put queries and documents into the fixed groups and crops? (No model is called here.)

Labelled sets
  test     3,000 held-out KCC questions; gold = KCC query type mapped to a group, KCC crop if it is in the crop list
  answers  10,000 KCC answers of the demo groups; same gold (the vote excludes the answer itself and its own questions)
  faq      30 native-script FAQ questions (hi / mr / te), hand-labelled
  refs     60 reference passages (15 per language), hand-labelled
  weather  100 real KCC weather questions (none of the groups; should come out unassigned)
Gold "none" = fits no group / no listed crop (incl. crops outside the list): the right outcome is "unassigned".

Methods
  groups: proto_max, proto_mean (with an 'other' prototype), knnA, knnB, comboA, comboB
  crops : proto_max, knnA, knnB
  bank A = 40k KCC pool questions + 1,500 weather questions ("other");  bank B = A + 10k KCC answers (native scripts)
Unassigned = predicted class is an 'other' class, or the margin over the runner-up is below the cut-off.
Cut-offs: margin quantiles 0 / 20 / 40 % of the held-out test questions (per method).
Usage: python classify_eval.py DEMO_DIR
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from classify import (NO_CROP, OTHER_CROP, OTHER_GROUP, UNASSIGNED, Prototypes, crop_label, group_label,  # noqa: E402
                      is_missing, load_taxonomy, norm, softmax)


# kNN and margin decision used in this comparison (the product's version is search.Classifier)
class KNN:
    def __init__(self, classes, bank_vecs, bank_labels, k=30):
        self.classes = list(classes)
        self.B = norm(bank_vecs)
        idx = {c: i for i, c in enumerate(self.classes)}
        self.y = np.array([idx.get(l, -1) for l in bank_labels])
        assert (self.y >= 0).all(), "every bank item needs a class (use the 'other' classes)"
        self.k = k

    def scores(self, X, exclude=None, chunk=2048):
        X = norm(X)
        out = np.zeros((len(X), len(self.classes)), dtype=np.float32)
        for s in range(0, len(X), chunk):
            S = X[s:s + chunk] @ self.B.T
            if exclude is not None:
                for r, ex in enumerate(exclude[s:s + chunk]):
                    if ex is not None and len(ex):
                        S[r, ex] = -9
            nn = np.argpartition(-S, self.k, axis=1)[:, :self.k]
            w = np.maximum(np.take_along_axis(S, nn, axis=1), 0)
            for r in range(len(nn)):
                np.add.at(out[s + r], self.y[nn[r]], w[r])
            out[s:s + chunk] /= np.maximum(w.sum(1), 1e-9)[:, None]
        return out


def decide(S, classes, min_margin):
    """Top class per row, or None when it is an 'other' class or its margin over the runner-up is below min_margin."""
    o = np.argsort(-S, axis=1)
    top, second = S[np.arange(len(S)), o[:, 0]], S[np.arange(len(S)), o[:, 1]]
    margin = top - second
    pred = [classes[i] if (m >= min_margin and classes[i] not in UNASSIGNED) else None for i, m in zip(o[:, 0], margin)]
    return pred, margin


D = Path(sys.argv[1]); C = D / "cls"
tx, groups, q2g, crops, g_texts, c_texts = load_taxonomy()
G_CLS = groups + [OTHER_GROUP]
C_CLS = crops + [OTHER_CROP, NO_CROP]
gp = Prototypes(G_CLS, [g for g, _ in g_texts], np.load(C / "emb_protos_group.npy"))
cp = Prototypes(crops, [c for c, _ in c_texts], np.load(C / "emb_protos_crop.npy"))
hand = json.load(open(Path(__file__).resolve().parent.parent / "pipeline" / "eval" / "cls_hand_labels.json"))

# ------------------------------------------------ banks
pool = pd.read_parquet(D / "pool.parquet", columns=["pid", "qid", "crop", "qtype"])
Ew = np.load(C / "emb_bank_weather.npy")
K = pd.read_parquet(D / "kcc_demo.parquet")
Ea = np.load(D / "emb_kcc_a.npy")
bankA_vec = np.concatenate([np.load(D / "emb_pool.npy"), Ew])
bankA_g = [group_label(q, q2g) for q in pool.qtype] + [OTHER_GROUP] * len(Ew)
bankA_c = [crop_label(c, crops) for c in pool.crop] + [NO_CROP] * len(Ew)
bankB_vec = np.concatenate([bankA_vec, Ea])
bankB_g = bankA_g + [group_label(q, q2g) for q in K.qtype]
bankB_c = bankA_c + [crop_label(c, crops) for c in K.crop]
knn = {("A", "g"): KNN(G_CLS, bankA_vec, bankA_g), ("A", "c"): KNN(C_CLS, bankA_vec, bankA_c),
       ("B", "g"): KNN(G_CLS, bankB_vec, bankB_g), ("B", "c"): KNN(C_CLS, bankB_vec, bankB_c)}
nA = len(bankA_vec)

# ------------------------------------------------ labelled sets (gold "none" = should be unassigned)
def gold_g(x):
    if is_missing(x) or x == "none":
        return "none"
    return x


def gold_from_kcc(qtypes, crops_):
    g = [group_label(q, q2g) for q in qtypes]
    c = [crop_label(x, crops) for x in crops_]
    return ["none" if x == OTHER_GROUP else x for x in g], ["none" if x in (OTHER_CROP, NO_CROP) else x for x in c]


sets = {}
T = pd.read_parquet(D / "test.parquet")
g, c = gold_from_kcc(T.qtype, T.crop)
sets["test"] = dict(X=np.load(D / "emb_test.npy"), g=g, c=c, exA=None, exB=None)

qid2pid = dict(zip(pool.qid, pool.pid))
Gm = pd.read_parquet(D / "groups.parquet", columns=["gid", "member_qids"]).set_index("gid").member_qids
exA = [np.array([qid2pid[q] for q in Gm[gid] if q in qid2pid], dtype=int) for gid in K.gid]
exB = [np.append(e, nA + i) for i, e in enumerate(exA)]                      # also leave out the answer itself
g, c = gold_from_kcc(K.qtype, K.crop)
sets["answers"] = dict(X=Ea, g=g, c=c, exA=exA, exB=exB)

E = pd.read_json(D / "eval_queries.jsonl", lines=True)
fm = E.qid_eval.isin(hand["faq"]).to_numpy()
sets["faq"] = dict(X=np.load(D / "emb_eval_noinstr.npy")[fm], g=[gold_g(hand["faq"][q][0]) for q in E.qid_eval[fm]],
                   c=[gold_g(hand["faq"][q][1]) for q in E.qid_eval[fm]], exA=None, exB=None)
Er = np.concatenate([np.load(D / "emb_refs.npy"), np.load(D / "emb_refs_mrte.npy")])
rs = pd.read_json(C / "refs_sample.jsonl", lines=True)
sets["refs"] = dict(X=Er[rs.gcid.to_numpy()], g=[gold_g(hand["refs"][str(i)][0]) for i in rs.gcid],
                    c=[gold_g(hand["refs"][str(i)][1]) for i in rs.gcid], exA=None, exB=None)
wp = pd.read_json(C / "probe_weather.jsonl", lines=True)       # KCC 'Weather' labels are noisy: keep real weather questions
wk = wp.text.str.contains(r"(?i)weather|wether|whether|mausam|mosam|mausum|rain|barish|baarish|forecast|temperature|मौसम|बारिश|वर्षा").to_numpy()
sets["weather"] = dict(X=np.load(C / "emb_probe_weather.npy")[wk], g=["none"] * int(wk.sum()), c=["none"] * int(wk.sum()), exA=None, exB=None)


def score(method, kind, sd):
    if method.startswith("proto"):
        if kind == "g":
            return gp.scores(sd["X"], "max" if method == "proto_max" else "mean"), G_CLS
        return cp.scores(sd["X"], "max"), crops
    bank = method[-1]
    ex = sd["exA"] if bank == "A" else sd["exB"]
    S = knn[(bank, kind)].scores(sd["X"], exclude=ex)
    if method.startswith("combo"):
        S = 0.5 * S + 0.5 * softmax(gp.scores(sd["X"], "mean"), 0.02)
    return S, (G_CLS if kind == "g" else C_CLS)


METHODS = {"g": ["proto_max", "proto_mean", "knnA", "knnB", "comboA", "comboB"], "c": ["proto_max", "knnA", "knnB"]}
rows = []
for kind in ("g", "c"):
    for method in METHODS[kind]:
        cache = {s: score(method, kind, sd) for s, sd in sets.items()}
        S, cls = cache["test"]
        srt = np.sort(S, 1)
        m_test = srt[:, -1] - srt[:, -2]
        for level in (0, 20, 40):
            thr = float(np.quantile(m_test, level / 100)) if level else -np.inf
            for sname, sd in sets.items():
                S, cls = cache[sname]
                o = np.argsort(-S, 1)
                pred = np.array([cls[i] for i in o[:, 0]], dtype=object)
                margin = S[np.arange(len(S)), o[:, 0]] - S[np.arange(len(S)), o[:, 1]]
                assigned = (margin >= thr) & np.array([p not in UNASSIGNED for p in pred])
                gold = np.array(sd[kind], dtype=object)
                lab = np.array([x not in ("none", "?") for x in gold])
                none = gold == "none"
                rows.append(dict(what="group" if kind == "g" else "crop", method=method, cut=f"drop{level}", set=sname,
                                 n_lab=int(lab.sum()), n_none=int(none.sum()),
                                 coverage=float(assigned[lab].mean()) if lab.any() else np.nan,
                                 acc=float((pred[lab & assigned] == gold[lab & assigned]).mean()) if (lab & assigned).any() else np.nan,
                                 none_unassigned=float((~assigned[none]).mean()) if none.any() else np.nan))
R = pd.DataFrame(rows)
R.to_csv(C / "classify_eval.csv", index=False)
pd.set_option("display.width", 250)
for what in ("group", "crop"):
    for val, title in (("acc", "accuracy of assigned items"), ("coverage", "share of labelled items assigned"),
                       ("none_unassigned", "share of 'fits nothing' items correctly left unassigned")):
        t = R[R.what == what].pivot_table(index="set", columns=["method", "cut"], values=val)
        print(f"\n===== {what}: {title}")
        print(t.round(2).to_string())
print("\nitems:", R[(R.cut == "drop0") & (R.method == "knnA")].groupby(["what", "set"])[["n_lab", "n_none"]].max().to_dict("index"))
