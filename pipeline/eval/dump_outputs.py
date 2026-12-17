"""Write what the product shows for every evaluation query (no model calls; query vectors precomputed).

For each query: detected topics / crops, the top-5 call-centre cards (question, KCC crop / query type, calls,
questions folded into the card, first answer) and the reference panel (best passages per language), exactly as
Index.search() returns them to the app.
Usage: python eval/dump_outputs.py DEMO_DIR OUT_DIR PARQUET EMB [PARQUET EMB ...]
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from search import Index  # noqa: E402

D, O = Path(sys.argv[1]), Path(sys.argv[2])
O.mkdir(parents=True, exist_ok=True)
idx = Index(D, list(zip(sys.argv[3::2], sys.argv[4::2])))


def show(r):
    return dict(
        topics=r["groups"], crops=r["crops"],
        call_centre=[dict(rank=j + 1, question=k["question"], kcc_crop=k["crop"], kcc_query_type=k["qtype"], calls=k["calls"],
                          score=k["score"], weak_match=k["weak"], also_asked_as=k["similar_questions"],
                          answer=(k["answers"][0]["text"][:600] if k["answers"] else ""),
                          answer_lang=(k["answers"][0]["lang"] if k["answers"] else None)) for j, k in enumerate(r["kcc"])],
        reference_panel=[dict(lang=g["lang"], passages=[dict(title=p["title"], section=p["section"], source=p["source"],
                                                             url=p["url"], score=p["score"], weak_match=p["weak"],
                                                             text=p["text"][:600]) for p in g["passages"]]) for g in r["refs"]])


sets = [("eval_100", pd.read_json(D / "eval_queries.jsonl", lines=True), np.load(D / "emb_eval_instr.npy"), "qid_eval", "kind"),
        ("native_590", pd.read_json(D / "native" / "native_queries.jsonl", lines=True), np.load(D / "native" / "emb_native.npy"), "qid", "set")]
for name, Q, E, idcol, setcol in sets:
    with open(O / f"outputs_{name}.jsonl", "w", encoding="utf-8") as f:
        for i, r in Q.iterrows():
            out = idx.search(E[i].astype(np.float32), query_text=r["query"])
            f.write(json.dumps(dict(qid=r[idcol], set=r[setcol], lang=r["lang"], query=r["query"], **show(out)),
                               ensure_ascii=False, default=str) + "\n")
    print(name, len(Q), "queries ->", O / f"outputs_{name}.jsonl")
