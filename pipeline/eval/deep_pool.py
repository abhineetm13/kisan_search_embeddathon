"""Second judging pool (no model calls):
  fill  panel passages shown by the configs of eval tag SFX that are not judged yet
  deep  for queries with no passage graded 2 so far: passages ranked 3-6 in every language (plain similarity and
        multi/mid boosts), to tell "the corpus has no relevant passage" (unanswerable) from retrieval misses
Usage: python deep_pool.py DEMO_DIR SFX PARQUET EMB [PARQUET EMB ...]     (SFX e.g. _faiss_full)
Reads native/judge/*.jsonl (all judgments so far); writes native/pool_deep.jsonl
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from search import Index, Weights  # noqa: E402

D, SFX = Path(sys.argv[1]), sys.argv[2]
N = D / "native"
idx = Index(D, list(zip(sys.argv[3::2], sys.argv[4::2])))
Q = pd.read_json(N / "native_queries.jsonl", lines=True)
E = np.load(N / "emb_native.npy").astype(np.float32)
pos = {q: i for i, q in enumerate(Q.qid)}
judged = {}
for p in sorted((N / "judge").glob("full_*.jsonl")) + sorted((N / "judge").glob("deep_*.jsonl")):
    for r in pd.read_json(p, lines=True).itertuples():
        judged[r.pair_id] = r.grade
panels = json.load(open(N / f"pool_panels{SFX}.json"))
qids = sorted({k.split("|", 1)[1] for k in panels})
gloss = dict(zip(Q.base[Q.set == "stt_en"], Q["query"][Q.set == "stt_en"]))
rows, seen = [], set(judged)


def add(qid, c, why):
    pid = f"{qid}|{int(c)}"
    if pid in seen:
        return
    seen.add(pid)
    r = Q.iloc[pos[qid]]
    rows.append(dict(pair_id=pid, qid=qid, why_added=why, lang=r.lang, query=r.query,
                     query_en_gloss=gloss.get(r.base) if r.set == "stt" else None, passage_lang=idx.ref_lang[c],
                     title=idx.refs.doc_title[c], section=idx.refs.section[c], text=str(idx.refs.text[c])[:700]))


for key, cids in panels.items():
    for c in cids:
        add(key.split("|", 1)[1], c, "fill")
n_fill = len(rows)
no_hit = [q for q in qids if not any(g == 2 for p, g in judged.items() if p.startswith(q + "|"))]
for q in no_hit:
    for w in (Weights(0, 0), Weights(0.05, 0.03)):
        (_, _), refs, _ = idx.candidates(E[pos[q]], None, w, "multi")
        for L, (ids, sc) in refs.items():
            for c in ids[np.argsort(-sc)[2:6]]:
                add(q, c, "deep")
pd.DataFrame(rows).to_json(N / "pool_deep.jsonl", orient="records", lines=True, force_ascii=False)
print(f"queries {len(qids)}, without a relevant passage so far {len(no_hit)}; new pairs: fill {n_fill}, deep {len(rows) - n_fill}")
