"""Merge near-duplicate KCC questions using their Param 2 Embedding vectors (no other model).

Greedy leader clustering: questions are visited from most-asked to least; each one joins the first existing group whose
leader has cosine similarity >= THR and a compatible crop label, otherwise it starts a new group.

  --inspect        print sample pairs per similarity band and group counts per threshold (to choose THR)
  --thr X          merge at threshold X and write groups.parquet (+ test near-duplicate flags)

Usage: python pipeline/prepare/dedup_questions.py DEMO_DIR (--inspect | --thr 0.93)
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

D = Path(sys.argv[1])
pool = pd.read_parquet(D / "pool.parquet")
E = torch.from_numpy(np.load(D / "emb_pool.npy").astype(np.float32)).cuda()
assert len(E) == len(pool)
crop = pool.crop.replace({"Others": "", "0": ""}).fillna("").to_numpy(dtype=object)
crop_id = pd.factorize(crop)[0]
crop_id[crop == ""] = -1                            # unknown crop is compatible with anything
CID = torch.from_numpy(crop_id).cuda()


def compatible(i, js):
    return (CID[js] == CID[i]) | (CID[js] < 0) | (CID[i] < 0)


def cluster(thr):
    n = len(E)
    leader = torch.full((n,), -1, dtype=torch.long, device="cuda")
    for i in range(n):                              # pool is sorted by n_calls, most asked first
        if leader[i] >= 0:
            continue
        leader[i] = i
        s = E[i + 1:] @ E[i]
        js = torch.nonzero((s >= thr) & (leader[i + 1:] < 0)).squeeze(1) + i + 1
        if len(js):
            js = js[compatible(i, js)]
            leader[js] = i
    return leader.cpu().numpy()


if "--inspect" in sys.argv:
    rng = np.random.default_rng(0)
    bands = [(0.86, 0.88), (0.88, 0.90), (0.90, 0.92), (0.92, 0.94), (0.94, 0.96), (0.96, 1.01)]
    found = {b: [] for b in bands}
    idx = rng.choice(len(E), 4000, replace=False)
    S = E[idx] @ E.T
    S[torch.arange(len(idx)), torch.from_numpy(idx).cuda()] = -1
    v, j = S.max(dim=1)
    for a, b, s in zip(idx, j.cpu().numpy(), v.cpu().numpy()):
        for lo, hi in bands:
            if lo <= s < hi and len(found[(lo, hi)]) < 14:
                found[(lo, hi)].append((float(s), int(a), int(b)))
    with open(D / "dedup_inspect.txt", "w") as f:
        for (lo, hi), pairs in found.items():
            f.write(f"\n===== similarity {lo:.2f}-{hi:.2f}\n")
            for s, a, b in pairs:
                same = "same-answer" if pool.top_aid[a] == pool.top_aid[b] else ""
                f.write(f"{s:.3f} {same}\n  A [{pool.crop[a]}] {pool.text_clean[a][:90]}\n     -> {pool.a_text[a][:90]}\n"
                        f"  B [{pool.crop[b]}] {pool.text_clean[b][:90]}\n     -> {pool.a_text[b][:90]}\n")
        f.write("\n===== groups per threshold\n")
        for thr in (0.88, 0.90, 0.92, 0.93, 0.94, 0.95, 0.96):
            L = cluster(thr)
            f.write(f"thr {thr}: {len(set(L.tolist()))} groups from {len(L)} questions\n")
            print("thr", thr, len(set(L.tolist())), flush=True)
    print(open(D / "dedup_inspect.txt").read())
    sys.exit(0)

thr = float(sys.argv[sys.argv.index("--thr") + 1])
L = cluster(thr)
pool["leader"] = L
groups = []
for lead, g in pool.groupby("leader", sort=False):
    calls = {}
    for aids, cnts in zip(g.aids, g.aid_calls):
        for aid, c in zip(aids, cnts):
            calls[int(aid)] = calls.get(int(aid), 0) + int(c)
    ranked = sorted(calls.items(), key=lambda x: -x[1])
    r = pool.loc[lead]
    groups.append(dict(gid=len(groups), lead_pid=int(lead), text=r.text, text_clean=r.text_clean, crop=r.crop, qtype=r.qtype,
                       category=r.category, n_calls=int(g.n_calls.sum()), n_variants=len(g),
                       variants=g.text_clean.tolist()[:20], member_qids=g.qid.astype(int).tolist(),
                       aids=[a for a, _ in ranked], aid_calls=[c for _, c in ranked], top_aid=ranked[0][0],
                       first_year=int(g.first_year.min()), last_year=int(g.last_year.max())))
G = pd.DataFrame(groups)
G.to_parquet(D / "groups.parquet")
np.save(D / "emb_groups.npy", np.load(D / "emb_pool.npy")[G.lead_pid.to_numpy()])

# held-out test questions: flag those with a near-duplicate in the pool (an easy case for retrieval)
T = pd.read_parquet(D / "test.parquet")
Et = torch.from_numpy(np.load(D / "emb_test.npy").astype(np.float32)).cuda()
best = (Et @ E.T).max(dim=1)
T["max_sim_pool"] = best.values.cpu().numpy()
T["near_dup_in_pool"] = T.max_sim_pool >= thr
T.to_parquet(D / "test.parquet")
stats = dict(thr=thr, questions=len(pool), groups=len(G), merged_away=len(pool) - len(G),
             groups_with_variants=int((G.n_variants > 1).sum()), largest_group=int(G.n_variants.max()),
             test_with_near_dup=int(T.near_dup_in_pool.sum()), test_total=len(T))
json.dump(stats, open(D / "dedup_stats.json", "w"), indent=1)
print(stats)
for r in G.sort_values("n_variants", ascending=False).head(8).itertuples():
    print(f"\n[{r.n_variants} variants, {r.n_calls} calls] {r.text_clean}\n   ", " | ".join(r.variants[1:6]))
