"""Quick check: crop = kNN vote vs kNN + crop-name prototypes (softmax), on eval queries and hand-labelled passages.
No model calls. Usage: python crop_combo_check.py DEMO_DIR
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from classify import NO_CROP, OTHER_CROP, Prototypes, crop_label, load_taxonomy, softmax  # noqa: E402
from search import Classifier  # noqa: E402

D = Path(sys.argv[1]); C = D / "cls"
tx, groups, q2g, crops, g_texts, c_texts = load_taxonomy()
clf = Classifier(C)
CC = clf.crops
cp = Prototypes(crops, [c for c, _ in c_texts], np.load(C / "emb_protos_crop.npy"))
hand = json.load(open(Path(__file__).resolve().parent.parent / "pipeline" / "eval" / "cls_hand_labels.json", encoding="utf-8"))


def proto(X, how):
    S = cp.scores(X, how)                                   # listed crops only
    return np.concatenate([S, np.full((len(S), 2), -1.0, np.float32)], 1)   # other_crop / no_crop never from protos


def gold_hand(v):
    c = v[1] if v else None
    return NO_CROP if c == "none" else (None if c in (None, "?") else c)


ev = pd.read_json(D / "eval_queries.jsonl", lines=True)
sets = {}
Xi = np.load(D / "emb_eval_instr.npy")
kc = ev.kind.str.startswith("kcc").to_numpy()
sets["kcc_eval"] = (Xi[kc], [crop_label(c, crops) for c in ev.crop[kc]])
sets["faq_eval"] = (Xi[~kc], [gold_hand(hand["faq"].get(q)) for q in ev.qid_eval[~kc]])
fl = ev[~kc]
sets["faq_eval_by_lang"] = None
rs = pd.read_json(C / "refs_sample.jsonl", lines=True)
Er = np.concatenate([np.load(D / "emb_refs.npy"), np.load(D / "emb_refs_mrte.npy")])
sets["refs"] = (Er[rs.gcid.to_numpy()], [gold_hand(hand["refs"].get(str(g))) for g in rs.gcid])
Xt = np.load(D / "emb_test.npy")
test = pd.read_parquet(D / "test.parquet", columns=["crop"])
sets["test"] = (Xt, [crop_label(c, crops) for c in test.crop])
del sets["faq_eval_by_lang"]

_, knn_t = clf.scores(Xt)
methods = {"knn": lambda X: clf.scores(X)[1]}
for how in ("max",):
    methods[f"proto_{how}"] = lambda X, h=how: proto(X, h)
    for T in (0.01, 0.02, 0.05):
        for wk in (0.5, 0.3):
            methods[f"combo_{how}_T{T}_w{wk}"] = lambda X, h=how, T=T, wk=wk: wk * clf.scores(X)[1] + (1 - wk) * softmax(proto(X, h), T)
rows = []
for mname, f in methods.items():
    St = f(Xt); srt = np.sort(St, 1); thr = float(np.quantile(srt[:, -1] - srt[:, -2], 0.2))
    for sname, (X, gold) in sets.items():
        S = f(X); o = np.argsort(-S, 1)
        pred = np.array([CC[i] for i in o[:, 0]], dtype=object)
        margin = S[np.arange(len(S)), o[:, 0]] - S[np.arange(len(S)), o[:, 1]]
        asg = (margin >= thr) & np.array([p not in (OTHER_CROP, NO_CROP) for p in pred])
        gold = np.array(gold, dtype=object)
        lab = np.array([g is not None and g not in (OTHER_CROP, NO_CROP) for g in gold])
        none = np.array([g == NO_CROP for g in gold])
        rows.append(dict(method=mname, set=sname, acc=np.mean(pred[lab & asg] == gold[lab & asg]) if (lab & asg).any() else np.nan,
                         cov=asg[lab].mean(), none_left=(~asg[none]).mean() if none.any() else np.nan, n=int(lab.sum())))
R = pd.DataFrame(rows)
for m in ("acc", "cov", "none_left"):
    print(f"\n== {m}"); print(R.pivot(index="method", columns="set", values=m).round(2).to_string())
print(R.groupby("set").n.first().to_dict())
