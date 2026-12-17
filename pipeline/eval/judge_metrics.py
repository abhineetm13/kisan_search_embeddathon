"""Reference-panel metrics from graded relevance judgments (judged by an LLM for evaluation only; see README).

Grades: 2 relevant, 1 partially relevant, 0 not relevant, for every passage shown in the panel (2 best per language)
under two configs (single/none = plain similarity; multi/mid = multi-label crop / group boosts).
  P_rel     share of panel passages graded 2
  P_graded  mean grade / 2 (partial = half)
  hit       at least one passage graded 2 in the panel
  slot1     the first passage shown (best language group) graded 2
  same_lang hit with a passage in the query's own language (Roman Hindi counts as Hindi): the best case; a relevant
            passage in another language still counts for hit (relevance policy)
  answerable: queries for which ANY judged passage (panel or deep pool: ranks 3-6 per language) is graded 2;
            metrics are reported for all queries and for answerable ones; the rest are likely corpus gaps
  by passage language: P_rel of the slots of each passage language
Usage: python pipeline/eval/judge_metrics.py NATIVE_DIR [PREFIX=full] [POOL_SUFFIX]   (reads judge/PREFIX_*.jsonl)
"""
import json, sys
from pathlib import Path

import pandas as pd

N = Path(sys.argv[1])
PFX = sys.argv[2] if len(sys.argv) > 2 else "full"
J = pd.concat([pd.read_json(p, lines=True) for p in sorted((N / "judge").glob(f"{PFX}_*.jsonl")) + sorted((N / "judge").glob("deep_*.jsonl"))])
J = J.drop_duplicates("pair_id").set_index("pair_id").grade
SFX = sys.argv[3] if len(sys.argv) > 3 else ""          # eval tag of pool / panels, e.g. _faiss_full
pool = pd.read_json(N / f"pool{SFX}.jsonl", lines=True).set_index("pair_id")
panels = json.load(open(N / f"pool_panels{SFX}.json"))
missing = [p for p in pool.index if p not in J.index]
print(f"judged {len(J)} of {len(pool)} pairs; missing {len(missing)}")
answerable = {p.split("|")[0] for p, g in J.items() if g == 2}
rows, slot_rows = [], []
for key, cids in panels.items():
    cfg, qid = key.split("|", 1)
    g = [J.get(f"{qid}|{c}") for c in cids]
    langs = [pool.loc[f"{qid}|{c}", "passage_lang"] for c in cids]
    if any(x is None for x in g):
        print("unjudged pairs in", key); continue
    qlang = pool.loc[f"{qid}|{cids[0]}", "lang"]
    own = "hi" if qlang == "hi_roman" else qlang
    rows.append(dict(config=cfg, qid=qid, qlang=qlang, answerable=qid in answerable, P_rel=sum(x == 2 for x in g) / len(g),
                     P_graded=sum(g) / (2 * len(g)), hit=any(x == 2 for x in g), slot1=g[0] == 2,
                     same_lang=any(x == 2 and l == own for x, l in zip(g, langs))))
    slot_rows += [dict(config=cfg, qlang=qlang, plang=l, rel=x == 2) for x, l in zip(g, langs)]
R, S = pd.DataFrame(rows), pd.DataFrame(slot_rows)
M = ["P_rel", "P_graded", "hit", "same_lang", "slot1"]
out = R.groupby(["config", "qlang"])[M].mean().round(2)
out["n"] = R.groupby(["config", "qlang"]).size()
out["answerable"] = R.groupby(["config", "qlang"]).answerable.mean().round(2)
allq = R.groupby("config")[M].mean().round(2)
allq["answerable_share"] = R.groupby("config").answerable.mean().round(2)
ans = R[R.answerable].groupby("config")[M].mean().round(2)
ans_l = R[R.answerable].groupby(["config", "qlang"])[["hit", "same_lang", "P_rel"]].mean().round(2)
bypl = S.pivot_table(index=["config", "qlang"], columns="plang", values="rel", aggfunc="mean").round(2)
print("\n== per query language\n", out.to_string())
print("\n== all queries\n", allq.to_string())
print("\n== answerable queries only\n", ans.to_string())
print("\n== answerable, per query language\n", ans_l.to_string())
print("\n== P_rel by passage language (rows: query language)\n", bypl.to_string())
print("\n== grade distribution", J.value_counts().sort_index().to_dict())
json.dump(dict(per_lang=out.reset_index().to_dict("records"), overall=allq.reset_index().to_dict("records"),
               by_passage_lang=bypl.reset_index().to_dict("records")), open(N / f"judge_report_{PFX}{SFX}.json", "w"), indent=1, default=float)
