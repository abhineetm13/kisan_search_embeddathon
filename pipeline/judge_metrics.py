"""Reference-panel metrics from graded relevance judgments (judged by an LLM for evaluation only; see README).

Grades: 2 relevant, 1 partially relevant, 0 not relevant, for every passage shown in the panel (2 best per language)
under two configs (single/none = plain similarity; multi/mid = multi-label crop / group boosts).
  P_rel     share of panel passages graded 2
  P_graded  mean grade / 2 (partial = half)
  hit       at least one passage graded 2 in the panel
  slot1     the first passage shown (best language group) graded 2
  by passage language: P_rel of the slots of each passage language
Usage: python judge_metrics.py NATIVE_DIR [PREFIX=full]   (reads judge/PREFIX_*.jsonl)
"""
import json, sys
from pathlib import Path

import pandas as pd

N = Path(sys.argv[1])
PFX = sys.argv[2] if len(sys.argv) > 2 else "full"
J = pd.concat([pd.read_json(p, lines=True) for p in sorted((N / "judge").glob(f"{PFX}_*.jsonl"))])
J = J.drop_duplicates("pair_id").set_index("pair_id").grade
pool = pd.read_json(N / "pool.jsonl", lines=True).set_index("pair_id")
panels = json.load(open(N / "pool_panels.json"))
missing = [p for p in pool.index if p not in J.index]
print(f"judged {len(J)} of {len(pool)} pairs; missing {len(missing)}")
rows, slot_rows = [], []
for key, cids in panels.items():
    cfg, qid = key.split("|", 1)
    g = [J.get(f"{qid}|{c}") for c in cids]
    langs = [pool.loc[f"{qid}|{c}", "passage_lang"] for c in cids]
    if any(x is None for x in g):
        continue
    qlang = pool.loc[f"{qid}|{cids[0]}", "lang"]
    rows.append(dict(config=cfg, qid=qid, qlang=qlang, P_rel=sum(x == 2 for x in g) / len(g),
                     P_graded=sum(g) / (2 * len(g)), hit=any(x == 2 for x in g), slot1=g[0] == 2))
    slot_rows += [dict(config=cfg, qlang=qlang, plang=l, rel=x == 2) for x, l in zip(g, langs)]
R, S = pd.DataFrame(rows), pd.DataFrame(slot_rows)
out = R.groupby(["config", "qlang"])[["P_rel", "P_graded", "hit", "slot1"]].mean().round(2)
out["n"] = R.groupby(["config", "qlang"]).size()
allq = R.groupby("config")[["P_rel", "P_graded", "hit", "slot1"]].mean().round(2)
bypl = S.pivot_table(index=["config", "qlang"], columns="plang", values="rel", aggfunc="mean").round(2)
print("\n== per query language\n", out.to_string())
print("\n== all queries\n", allq.to_string())
print("\n== P_rel by passage language (rows: query language)\n", bypl.to_string())
print("\n== grade distribution", J.value_counts().sort_index().to_dict())
json.dump(dict(per_lang=out.reset_index().to_dict("records"), overall=allq.reset_index().to_dict("records"),
               by_passage_lang=bypl.reset_index().to_dict("records")), open(N / f"judge_report_{PFX}.json", "w"), indent=1, default=float)
