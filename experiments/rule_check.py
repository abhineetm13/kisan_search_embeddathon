"""Which multi-mode rule blocks the right crop? For translated KCC queries whose gold crop is ranked first among
listed crops: blocked by the absolute floor only, by the relative rule (score < 0.5 x best class incl. 'no crop' /
'other crop') only, by both, or assigned. No model calls. Usage: python rule_check.py DEMO_DIR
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
listed = np.array([c not in (OTHER_CROP, NO_CROP) for c in CL])
Q = pd.read_json(D / "native" / "native_queries.jsonl", lines=True)
E = np.load(D / "native" / "emb_native.npy")
rows = []
for L in ("en", "hi", "mr", "te", "hi_roman"):
    m = ((Q.set.isin(["kcc_mt", "roman"])) & (Q.lang == L)).to_numpy()
    _, Sc = clf.scores(E[m])
    gold = [crop_label(c, crops) for c in Q.crop[m]]
    c = dict(lang=L, gold_listed=0, gold_ranked_first=0, assigned=0, floor_only=0, relative_only=0, both=0,
             top_class_when_relative_blocks={})
    for row, g in zip(Sc, gold):
        if g in (OTHER_CROP, NO_CROP):
            continue
        c["gold_listed"] += 1
        Ml = np.where(listed, row, -9)
        if CL[Ml.argmax()] != g:
            continue
        c["gold_ranked_first"] += 1
        s = Ml.max(); f = s < clf.floor_c; r = s < 0.5 * row.max()
        k = "both" if f and r else "floor_only" if f else "relative_only" if r else "assigned"
        c[k] += 1
        if r:
            t = CL[row.argmax()]; c["top_class_when_relative_blocks"][t] = c["top_class_when_relative_blocks"].get(t, 0) + 1
    rows.append(c)
print(pd.DataFrame(rows).to_string(index=False))
print("floor_crop", round(clf.floor_c, 3))
