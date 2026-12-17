"""Choose the multi-mode floors: for each quantile q of the best listed class score on held-out KCC test questions,
report coverage and accuracy (gold class among the predicted set) on test questions and on the translated KCC
queries per language. No model calls. Usage: python floor_sweep.py DEMO_DIR
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from classify import NO_CROP, OTHER_CROP, OTHER_GROUP, crop_label, group_label, load_taxonomy  # noqa: E402
from search import Classifier  # noqa: E402

D = Path(sys.argv[1])
_, _, q2g, crops, _, _ = load_taxonomy()
clf = Classifier(D / "cls")
T = pd.read_parquet(D / "test.parquet", columns=["crop", "qtype"])
St_g, St_c = clf.scores(np.load(D / "emb_test.npy"))
Qn = pd.read_json(D / "native" / "native_queries.jsonl", lines=True)
m = (Qn.set == "kcc_mt").to_numpy()
Sq_g, Sq_c = clf.scores(np.load(D / "native" / "emb_native.npy")[m])
Qk = Qn[m].reset_index(drop=True)
UN = (OTHER_GROUP, OTHER_CROP, NO_CROP)


def listed_top(S, cls):
    return S[:, [i for i, x in enumerate(cls) if x not in UN]].max(1)


rows = []
for kind, St, Sq, cls, gold_t, gold_q in (
        ("crop", St_c, Sq_c, clf.crops, [crop_label(c, crops) for c in T.crop], [crop_label(c, crops) for c in Qk.crop]),
        ("group", St_g, Sq_g, clf.groups, [group_label(q, q2g) for q in T.qtype], [group_label(q, q2g) for q in Qk.qtype])):
    for qu in (0.1, 0.2, 0.3, 0.4, 0.5):
        floor = float(np.quantile(listed_top(St, cls), qu))
        for name, S, gold, lang in (("test", St, gold_t, None),) + tuple(("kcc_mt", Sq[(Qk.lang == L).to_numpy()],
                                     [g for g, l in zip(gold_q, Qk.lang) if l == L], L) for L in ("en", "hi", "mr", "te")):
            pred = clf._multi(S, cls, floor)
            gold = np.array(gold, dtype=object)
            lab = np.array([g not in UN for g in gold]); none = ~lab
            asg = np.array([bool(p) for p in pred])
            ok = np.array([g in p for g, p in zip(gold, pred)])
            rows.append(dict(kind=kind, quantile=qu, floor=round(floor, 3), set=name + (f"/{lang}" if lang else ""),
                             coverage=asg[lab].mean().round(2), acc=ok[lab & asg].mean().round(2) if (lab & asg).any() else np.nan,
                             none_left=(~asg[none]).mean().round(2) if none.any() else np.nan,
                             n_pred=np.mean([len(p) for p in pred]).round(2)))
R = pd.DataFrame(rows)
for kind in ("crop", "group"):
    print(f"\n== {kind}")
    print(R[R.kind == kind].pivot_table(index=["quantile", "floor"], columns="set", values=["coverage", "acc", "none_left"]).round(2).to_string())
