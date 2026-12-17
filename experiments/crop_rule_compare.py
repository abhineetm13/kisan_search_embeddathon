"""Compare crop assignment rules (no model calls):
  floor_q30 / floor_q10 : best listed crop >= quantile floor of held-out KCC test questions AND >= 0.5 x best class
  relative_only         : no absolute floor; best listed crop >= 0.5 x best class (incl. 'no crop' / 'other crop')
  argmax                : assign a listed crop only if it is the single most likely class (beats 'no crop' / 'other crop')
Reported: coverage and accuracy (gold among predicted) on labelled items, share of no-crop items left unassigned.
Sets: held-out KCC test questions (dev data), translated KCC queries per language, Roman Hindi queries.
Usage: python crop_rule_compare.py DEMO_DIR
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from classify import NO_CROP, OTHER_CROP, crop_label, load_taxonomy  # noqa: E402
from search import Classifier  # noqa: E402

D = Path(sys.argv[1])
_, _, _, crops, _, _ = load_taxonomy()
clf = Classifier(D / "cls")
CL = clf.crops
UN = (OTHER_CROP, NO_CROP)
listed = np.array([c not in UN for c in CL])
T = pd.read_parquet(D / "test.parquet", columns=["crop"])
_, St = clf.scores(np.load(D / "emb_test.npy"))
best_t = np.where(listed, St, -9).max(1)
Q = pd.read_json(D / "native" / "native_queries.jsonl", lines=True)
E = np.load(D / "native" / "emb_native.npy")
sets = [("kcc_test", St, [crop_label(c, crops) for c in T.crop])]
for L in ("en", "hi", "mr", "te", "hi_roman"):
    m = (Q.set.isin(["kcc_mt", "roman"]) & (Q.lang == L)).to_numpy()
    sets.append((f"q/{L}", clf.scores(E[m])[1], [crop_label(c, crops) for c in Q.crop[m]]))


def rule(S, name):
    out = []
    for row in S:
        o = [i for i in np.argsort(-row) if listed[i]][:3]
        if name == "argmax":
            keep = [o[0]] if listed[row.argmax()] else []
            keep += [i for i in o[1:] if keep and row[i] >= 0.5 * row[o[0]]]
        else:
            floor = {"floor_q30": np.quantile(best_t, 0.3), "floor_q10": np.quantile(best_t, 0.1), "relative_only": 0}[name]
            keep = [i for i in o if row[i] >= max(floor, 0.5 * row.max())]
        out.append({CL[i] for i in keep})
    return out


rows = []
for name in ("floor_q30", "floor_q10", "relative_only", "argmax"):
    for sname, S, gold in sets:
        pred = rule(S, name)
        gold = np.array(gold, dtype=object)
        lab = np.array([g not in UN for g in gold]); none = ~lab
        asg = np.array([bool(p) for p in pred]); ok = np.array([g in p for g, p in zip(gold, pred)])
        rows.append(dict(rule=name, set=sname, assigned=asg[lab].mean(), right_when_assigned=ok[lab & asg].mean() if (lab & asg).any() else np.nan,
                         right_overall=ok[lab].mean(), wrong_overall=(asg & ~ok)[lab].mean(),
                         none_left_unassigned=(~asg[none]).mean() if none.any() else np.nan))
R = pd.DataFrame(rows)
for m in ("right_overall", "wrong_overall", "assigned", "right_when_assigned", "none_left_unassigned"):
    print(f"\n== {m}\n" + R.pivot(index="rule", columns="set", values=m).round(2).to_string())
