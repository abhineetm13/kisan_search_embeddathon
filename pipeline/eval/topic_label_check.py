"""How noisy are the topic labels of KCC cards, and does the embedding classifier do better? (no model calls)

  prep  : sample 200 demo KCC cards; for each, the call centre's own topic (KCC query type -> group) and the
          classifier's topic from the question vector, the answer vector, and both (scores averaged). The card's
          own entries (its question variants in the pool, its answer) are left out of the kNN vote, so the classifier
          cannot copy the KCC label back.        -> DEMO_DIR/topic_check.jsonl (+ judge file for an LLM judge)
  score : compare both against independent topic grades (LLM judge, evaluation only)  -> accuracy table
Usage: python eval/topic_label_check.py prep DEMO_DIR | score DEMO_DIR JUDGED_JSONL
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
D = Path(sys.argv[2])

if sys.argv[1] == "prep":
    from classify import group_label, load_taxonomy
    from search import Classifier
    tx, groups, q2g, crops, _, _ = load_taxonomy()
    clf = Classifier(D / "cls")
    K = pd.read_parquet(D / "kcc_demo.parquet")
    pool = pd.read_parquet(D / "pool.parquet", columns=["qid", "pid"])
    Gm = pd.read_parquet(D / "groups.parquet", columns=["gid", "member_qids"]).set_index("gid").member_qids
    qid2pid = dict(zip(pool.qid, pool.pid))
    nA = len(pool) + len(np.load(D / "cls" / "emb_bank_weather.npy", mmap_mode="r"))
    rng = np.random.default_rng(7)
    pick = rng.choice(len(K), 200, replace=False)
    Eq, Ea = np.load(D / "emb_kcc_q.npy")[pick], np.load(D / "emb_kcc_a.npy")[pick]

    def scores_excluding(X):
        # leave out the card's own question variants and its own answer from the kNN vote
        out = []
        for j, i in enumerate(pick):
            own = {qid2pid[q] for q in Gm[K.gid[i]] if q in qid2pid} | {nA + int(i)}
            V, nn = clf.bank.search(X[j:j + 1] / np.linalg.norm(X[j]), clf.k + len(own))
            keep = [(v, n) for v, n in zip(V[0], nn[0]) if n >= 0 and int(n) not in own][:clf.k]
            w = np.array([max(v, 0) for v, _ in keep]); w = w / max(w.sum(), 1e-9)
            s = np.zeros(len(clf.groups), np.float32)
            np.add.at(s, clf.yg[[n for _, n in keep]], w)
            out.append(s)
        from classify import softmax
        X = X / np.linalg.norm(X, axis=1, keepdims=True)
        return clf.w_knn * np.array(out) + (1 - clf.w_knn) * softmax(X @ clf.Pg.T, clf.temp)

    Sq, Sa = scores_excluding(Eq), scores_excluding(Ea)
    G = clf.groups
    rows = []
    for j, i in enumerate(pick):
        ans = K.answers[i][0]["text"] if len(K.answers[i]) else ""
        rows.append(dict(kid=int(i), question=K.text_clean[i], answer=ans[:400], kcc_qtype=K.qtype[i],
                         kcc_topic=group_label(K.qtype[i], q2g), clf_question=G[int(Sq[j].argmax())],
                         clf_answer=G[int(Sa[j].argmax())], clf_both=G[int((Sq[j] + Sa[j]).argmax())]))
    df = pd.DataFrame(rows)
    df.to_json(D / "topic_check.jsonl", orient="records", lines=True, force_ascii=False)
    topics = {g["id"]: g["description"] for g in tx["groups"] + tx.get("other_groups", [])}
    with open(D / "topic_check_judge.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(dict(kid=r["kid"], question=r["question"], answer=r["answer"]), ensure_ascii=False) + "\n")
    json.dump(topics, open(D / "topic_definitions.json", "w"), indent=1, ensure_ascii=False)
    print(df[["kcc_topic", "clf_question", "clf_answer", "clf_both"]].apply(lambda c: (c == df.kcc_topic).mean()).round(2).to_string())
else:
    df = pd.read_json(D / "topic_check.jsonl", lines=True)
    J = pd.read_json(sys.argv[3], lines=True)[["kid", "topic"]].rename(columns={"topic": "judge"})
    df = df.merge(J, on="kid")
    print(f"n={len(df)}  agreement with the independent judge:")
    for c in ("kcc_topic", "clf_question", "clf_answer", "clf_both"):
        print(f"  {c:13s} {(df[c] == df.judge).mean():.2f}")
    print("\nKCC label vs judge (rows KCC, cols judge):")
    print(pd.crosstab(df.kcc_topic, df.judge).to_string())
