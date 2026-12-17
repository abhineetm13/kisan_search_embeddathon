"""Label-free "better than chance" floors for showing results (no model calls).

For unlabelled real queries of each script (calibration queries, never evaluation queries) paired with RANDOM
documents, similarities are almost always unrelated pairs. The 99th percentile of that distribution, per query script
and per target (KCC questions, reference passages of each language), is the floor a result must beat to be shown:
below it, a result is no more similar than a random document typically is. Scores differ by script, so floors do too.
Usage: python pipeline/build/chance_floor.py DEMO_DIR PARQUET EMB [PARQUET EMB ...]   -> DEMO_DIR/cls/chance_floor.json
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # pipeline/: shared modules
from search import trunc  # noqa: E402

D = Path(sys.argv[1]); pairs = list(zip(sys.argv[2::2], sys.argv[3::2]))
cq = pd.read_json(D / "cls" / "calib_queries.jsonl", lines=True)
Qc = trunc(np.load(D / "cls" / "emb_calib.npy"))
refs = pd.concat([pd.read_parquet(p, columns=["lang"]) for p, _ in pairs], ignore_index=True)
Er = trunc(np.concatenate([np.load(e) for _, e in pairs]))
Ek = trunc(np.load(D / "emb_kcc_q.npy"))
rng = np.random.default_rng(0)
targets = {"kcc": Ek[rng.choice(len(Ek), 3000, replace=False)]}
for L in sorted(refs.lang.unique()):
    ii = np.flatnonzero((refs.lang == L).to_numpy())
    targets[L] = Er[rng.choice(ii, min(3000, len(ii)), replace=False)]
out = {}
for s in sorted(cq.script.unique()):
    Q = Qc[(cq.script == s).to_numpy()]
    out[s] = {t: round(float(np.quantile((Q @ X.T).ravel(), 0.99)), 4) for t, X in targets.items()}
json.dump(dict(quantile=0.99, floors=out), open(D / "cls" / "chance_floor.json", "w"), indent=1)
print(pd.DataFrame(out).T.to_string())
