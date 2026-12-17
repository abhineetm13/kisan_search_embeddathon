"""Pick the demo KCC corpus from the merged question groups, and build the evaluation queries.

KCC corpus: N groups (default 10,000) from groups.parquet (near-duplicates already merged by dedup_questions.py),
most-asked first, with a cap per (crop, query type) so no single topic dominates.
Evaluation queries:
  kcc_heldout   held-out questions (never in the index) whose known answer is among a demo group's answers.
                Split into 'novel' (no near-duplicate in the pool, the honest case) and 'near_dup' (easy case).
  handwritten   English / Hindi / Roman-script Hindi farmer queries labelled with crop and query type.

Usage: python pipeline/prepare/select_demo.py INDEX_DIR DEMO_DIR HANDWRITTEN_JSON [N]
"""
import json, re, sys
from pathlib import Path

import numpy as np
import pandas as pd

D, DEMO, HW = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
N = int(sys.argv[4]) if len(sys.argv) > 4 else 10000

G = pd.read_parquet(DEMO / "groups.parquet")
EG = np.load(DEMO / "emb_groups.npy")
answers = pd.read_parquet(D / "answers.parquet", columns=["aid", "text_clean", "text", "script", "is_generic", "is_referral"]).set_index("aid")

# ---------------------------------------------------------------- selection with topic caps
G["bucket"] = G.crop.replace("", "Others") + " | " + G.qtype.replace("", "Unknown")
G = G.sort_values("n_calls", ascending=False)
cap = 30
while True:
    pick = G[G.groupby("bucket").cumcount() < cap]
    if len(pick) >= N or cap > 5000:
        break
    cap = int(cap * 1.25) + 1
pick = pick.head(N).copy()
print("groups", len(G), "-> picked", len(pick), "| cap per crop/type", cap, "| buckets", pick.bucket.nunique())

# answers shown with each group: up to 3 most-given distinct answers
def top_answers(aids, calls, k=3):
    out = []
    for a, c in zip(aids, calls):
        if a in answers.index:
            out.append({"aid": int(a), "calls": int(c), "text": answers.text_clean[a], "script": answers.script[a]})
        if len(out) == k:
            break
    return out

pick["answers"] = [top_answers(a, c) for a, c in zip(pick.aids, pick.aid_calls)]
pick["a_text"] = pick.answers.map(lambda x: x[0]["text"])
pick["a_script"] = pick.answers.map(lambda x: x[0]["script"])

# metadata from the calls behind each group
calls = pd.read_parquet(D / "calls.parquet", columns=["qid", "state", "district", "year", "month"])
q2g = {q: g for g, qs in zip(pick.gid, pick.member_qids) for q in qs}
c = calls[calls.qid.isin(q2g)].copy()
c["gid"] = c.qid.map(q2g)
pick["states"] = pick.gid.map(c.groupby("gid").state.agg(lambda s: s.value_counts().head(3).index.tolist()))
pick["months"] = pick.gid.map(c.groupby("gid").month.agg(lambda s: s.value_counts().head(3).index.astype(int).tolist()))

kcc = pick[["gid", "text", "text_clean", "variants", "n_variants", "n_calls", "crop", "qtype", "category", "a_text",
            "a_script", "answers", "aids", "states", "months", "first_year", "last_year"]].reset_index(drop=True)
kcc.insert(0, "kid", range(len(kcc)))
kcc.to_parquet(DEMO / "kcc_demo.parquet")
np.save(DEMO / "emb_kcc_q.npy", EG[kcc.gid.to_numpy()])
print("answer script", kcc.a_script.value_counts().to_dict())
print("query types", kcc.qtype.value_counts().head(10).to_dict())
print("crops", kcc.crop.value_counts().head(12).to_dict())

# ---------------------------------------------------------------- held-out queries with known answers
norm = lambda t: re.sub(r"[^\wऀ-෿]+", " ", t.lower()).strip()
key2kids = {}
for k, aids in zip(kcc.kid, kcc.aids):
    for a in aids:
        if a in answers.index:
            key2kids.setdefault(norm(answers.text_clean[a]), set()).add(k)
T = pd.read_parquet(DEMO / "test.parquet")
T["relevant_kids"] = T.answer_keys.map(lambda ks: sorted({k for key in ks for k in key2kids.get(key, ())}))
T = T[T.relevant_kids.map(len) > 0]
# a held-out question whose answer is given to hundreds of different questions is not a meaningful test
T = T[T.relevant_kids.map(len) <= 20]
print("held-out with a known answer in the demo:", len(T), "| near-dup", int(T.near_dup_in_pool.sum()))
novel = T[~T.near_dup_in_pool].sample(min(50, int((~T.near_dup_in_pool).sum())), random_state=3)
dup = T[T.near_dup_in_pool].sample(min(15, int(T.near_dup_in_pool.sum())), random_state=3)
ev = []
for kind, part in (("kcc_heldout_novel", novel), ("kcc_heldout_near_dup", dup)):
    for r in part.itertuples():
        ev.append(dict(qid_eval=f"{kind}-{r.tid}", kind=kind, lang="en_or_roman", query=r.text, crop=r.crop, qtype=r.qtype,
                       relevant_kids=[int(x) for x in r.relevant_kids], crop_regex=None, max_sim_pool=float(r.max_sim_pool)))

# ---------------------------------------------------------------- hand-written queries
for h in json.load(open(HW)):
    for lang in ("en", "hi", "hi_roman"):
        if lang in h["q"]:
            ev.append(dict(qid_eval=f"hw-{h['id']}-{lang}", kind="handwritten", lang=lang, query=h["q"][lang], crop=None,
                           qtype=h["qtype"], relevant_kids=[], crop_regex=h["crop"], max_sim_pool=None))
E = pd.DataFrame(ev)
E.to_json(DEMO / "eval_queries.jsonl", orient="records", lines=True, force_ascii=False)
print("eval queries", len(E), E.groupby(["kind", "lang"]).size().to_dict())
