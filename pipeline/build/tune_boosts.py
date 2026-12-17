"""Choose the crop / topic-group boost weights on a DEV split, never on the evaluation queries (no model calls here).

Dev split = held-out KCC test questions whose own answer is in the demo index (strict relevance, relevance.py),
minus every question used as an evaluation query. Metric: MRR of the known answer in the call-centre panel
(classification mode "multi", as in the app). The same weights are used for the reference panel.
Usage:
  python pipeline/build/tune_boosts.py prep INDEX_DIR DEMO_DIR   -> DEMO_DIR/dev_queries.jsonl  (then embed with --query -> emb_dev.npy)
  python pipeline/build/tune_boosts.py tune DEMO_DIR PARQUET EMB [PARQUET EMB ...]
User-selected crops / topics are evaluated separately (eval/eval_selection.py).
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # pipeline/: shared modules

if sys.argv[1] == "prep":
    from relevance import relevant_kids
    I, D = Path(sys.argv[2]), Path(sys.argv[3])
    kcc = pd.read_parquet(D / "kcc_demo.parquet")
    T = relevant_kids(I, kcc, pd.read_parquet(D / "test.parquet"))
    ev = pd.read_json(D / "eval_queries.jsonl", lines=True)
    used = {int(q.split("-")[-1]) for q in ev.qid_eval if q.startswith("kcc_")}
    T = T[~T.tid.isin(used) & (T.relevant_kids.map(len) > 0)]
    T[["tid", "text", "crop", "qtype", "relevant_kids"]].to_json(D / "dev_queries.jsonl", orient="records", lines=True, force_ascii=False)
    print("dev queries with a known answer:", len(T), "(eval queries excluded:", len(used), ")")
    sys.exit()

from search import Index  # noqa: E402

D = Path(sys.argv[2])
idx = Index(D, list(zip(sys.argv[3::2], sys.argv[4::2])))
dev = pd.read_json(D / "dev_queries.jsonl", lines=True)
Q = np.load(D / "emb_dev.npy").astype(np.float32)
# classify and retrieve once; boosts are re-applied per grid point on the candidates
cache = []
for i, r in dev.iterrows():
    gw, cw = idx.classify(Q[i])
    V, ids = idx.kcc_ann.search(Q[i][None], idx.n_cand)
    cache.append((ids[0], V[0], gw, cw, set(r.relevant_kids)))
C, G, I = idx.clf.crops, idx.clf.groups, idx._idx
rows = []
for cb in (0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20):
    for gb in (0, 0.02, 0.04, 0.06, 0.08, 0.10):
        rr, r5 = [], []
        for ids, s, gw, cw, rel in cache:
            sc = s.copy()
            if cw:
                sc = sc + cb * idx._boost(cw, C, I["kc"][ids])
            if gw:
                sc = sc + gb * idx._boost(gw, G, I["kg"][ids])
            top = ids[np.argsort(-sc)[:10]]
            f = next((j for j, k in enumerate(top) if k in rel), None)
            rr.append(1 / (f + 1) if f is not None else 0.0); r5.append(f is not None and f < 5)
        rows.append(dict(crop_boost=cb, group_boost=gb, MRR=np.mean(rr), R5=np.mean(r5)))
R = pd.DataFrame(rows)
best = R.sort_values("MRR", ascending=False).iloc[0]
# prefer the smallest total boost within 0.002 MRR of the best (simpler, less risk of over-boosting)
near = R[R.MRR >= best.MRR - 0.002].assign(total=lambda x: x.crop_boost + x.group_boost).sort_values(["total", "crop_boost"]).iloc[0]
print("MRR by crop_boost (rows) x group_boost (cols)")
print(R.pivot(index="crop_boost", columns="group_boost", values="MRR").round(4).to_string())
print(f"no boost: {R.MRR[(R.crop_boost == 0) & (R.group_boost == 0)].iloc[0]:.4f}  best: {best.to_dict()}\nchosen: {near.to_dict()}")
out = dict(dev_n=len(dev), crop_boost=float(near.crop_boost), group_boost=float(near.group_boost), dev_MRR=float(near.MRR))
json.dump(out, open(D / "cls" / "boosts.json", "w"), indent=1)
print(out)
