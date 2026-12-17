"""Validation (not tuning) of the chance floors: share of judged passages hidden by the floor, by grade.
Usage: python check_floor.py DEMO_DIR PARQUET EMB [PARQUET EMB ...]"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from search import trunc
from textlang import script_of
D = Path(sys.argv[1]); pairs = list(zip(sys.argv[2::2], sys.argv[3::2]))
refs = pd.concat([pd.read_parquet(p, columns=["lang"]) for p, _ in pairs], ignore_index=True)
Er = trunc(np.concatenate([np.load(e) for _, e in pairs]))
Q = pd.read_json(D / "native" / "native_queries.jsonl", lines=True); E = trunc(np.load(D / "native" / "emb_native.npy"))
pos = dict(zip(Q.qid, range(len(Q))))
fl = json.load(open(D / "cls" / "chance_floor.json"))["floors"]
J = pd.concat([pd.read_json(p, lines=True) for p in (D / "native" / "judge").glob("*.jsonl") if p.name.startswith(("full_", "deep_"))])
rows = []
for pid, g in zip(J.pair_id, J.grade):
    q, c = pid.rsplit("|", 1); c = int(c); i = pos[q]
    s = script_of(Q["query"][i]); s = s if s in fl else "latin"
    sim = float(E[i] @ Er[c]); rows.append(dict(grade=g, hidden=sim < fl[s][refs.lang[c]], lang=Q.lang[i]))
R = pd.DataFrame(rows)
print(R.groupby("grade").hidden.agg(["mean", "size"]).round(3).to_string())
print(R.groupby(["lang", "grade"]).hidden.mean().unstack().round(2).to_string())
