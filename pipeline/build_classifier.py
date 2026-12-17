"""Build the topic-group / crop classifier used by search.py, and label every reference passage with it.

Chosen methods (classify_eval.py):
  group = 0.5 * kNN vote + 0.5 * softmax(similarity to group prototype means / 0.02)     ("comboB")
  crop  = 0.5 * kNN vote + 0.5 * softmax(max similarity to the crop's name prototypes / 0.02)
          (names in English, Hindi, Roman Hindi, Marathi, Telugu; crop_combo_check.py: better than kNN alone on native script)
  kNN bank = 40k KCC pool questions + real weather questions ("other") + 10k demo KCC answers (native scripts)
  unassigned when the top class is an "other" class or its margin is below the 20% margin quantile of the
  held-out KCC test questions (re-estimated every time this runs, so it follows changes to classes or bank).
No model calls here: all inputs are stored Param 2 Embedding vectors.

Usage: python build_classifier.py DEMO_DIR REFS_PARQUET REFS_NPY [REFS_PARQUET REFS_NPY ...]
Writes DEMO_DIR/cls/: clf_meta.json, clf_bank.npy (float16), clf_bank_labels.parquet, clf_group_means.npy,
                      clf_crop_protos.npy,
                      ref_labels.parquet (one row per reference passage, in the order of the arguments)
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from classify import NO_CROP, OTHER_CROP, OTHER_GROUP, Prototypes, crop_label, group_label, load_taxonomy, norm  # noqa: E402
from search import Classifier  # noqa: E402

D = Path(sys.argv[1]); C = D / "cls"
ref_pairs = list(zip([a for a in sys.argv[2:] if not a.startswith("--")][0::2], [a for a in sys.argv[2:] if not a.startswith("--")][1::2]))
tx, groups, q2g, crops, g_texts, c_texts = load_taxonomy()
G_CLS, C_CLS = groups + [OTHER_GROUP], crops + [OTHER_CROP, NO_CROP]

pool = pd.read_parquet(D / "pool.parquet", columns=["qtype", "crop"])
K = pd.read_parquet(D / "kcc_demo.parquet", columns=["qtype", "crop"])
Ew = np.load(C / "emb_bank_weather.npy")
# native-script KCC answers (Telugu, Marathi; add_bank_answers.py), if built
NAT = C / "bank_native.jsonl"
nat = pd.read_json(NAT, lines=True) if NAT.exists() and "--no-native" not in sys.argv else pd.DataFrame(columns=["qtype", "crop", "lang"])
En = np.load(C / "emb_bank_native.npy") if len(nat) else np.zeros((0, Ew.shape[1]), Ew.dtype)
bank = np.concatenate([np.load(D / "emb_pool.npy"), Ew, np.load(D / "emb_kcc_a.npy"), En])
labels = pd.DataFrame(dict(
    group=[group_label(q, q2g) for q in pool.qtype] + [OTHER_GROUP] * len(Ew) + [group_label(q, q2g) for q in K.qtype]
          + [group_label(q, q2g) for q in nat.qtype],
    crop=[crop_label(c, crops) for c in pool.crop] + [NO_CROP] * len(Ew) + [crop_label(c, crops) for c in K.crop]
         + [crop_label(c, crops) for c in nat.crop],
    source=["kcc_question"] * len(pool) + ["weather_question"] * len(Ew) + ["kcc_answer"] * len(K)
           + [f"kcc_answer_{l}" for l in nat.lang]))
print("bank:", labels.source.value_counts().to_dict())
gp = Prototypes(G_CLS, [g for g, _ in g_texts], np.load(C / "emb_protos_group.npy"))
cp = Prototypes(crops, [c for c, _ in c_texts], np.load(C / "emb_protos_crop.npy"))
np.save(C / "clf_crop_protos.npy", cp.P.astype(np.float32))

np.save(C / "clf_bank.npy", norm(bank).astype(np.float16))
labels.to_parquet(C / "clf_bank_labels.parquet")
np.save(C / "clf_group_means.npy", gp.mean.astype(np.float32))
meta = dict(groups=G_CLS, crops=C_CLS, crop_proto_owner=[C_CLS.index(c) for c, _ in c_texts],
            k=30, temp=0.02, w_knn=0.5, thr_group=-1.0, thr_crop=-1.0,
            note="thresholds = 20% margin quantile on held-out KCC test questions (no instruction)")
json.dump(meta, open(C / "clf_meta.json", "w"), indent=1)

# thresholds from held-out test questions (excluding nothing: test questions are not in the bank)
clf = Classifier(C, backend="exact")
Sg, Sc = clf.scores(np.load(D / "emb_test.npy"))
marg = lambda S: np.sort(S, 1)[:, -1] - np.sort(S, 1)[:, -2]
meta["thr_group"] = float(np.quantile(marg(Sg), 0.2))
meta["thr_crop"] = float(np.quantile(marg(Sc), 0.2))
# multi mode: unsure when the best listed class scores below a quantile of its value on the same test questions
# (floor_sweep.py: groups 30%, crops 30% keep accuracy ~0.83 / ~0.91 and leave most "fits nothing" items unassigned)
listed = lambda S, cls: S[:, [i for i, x in enumerate(cls) if x not in (OTHER_GROUP, OTHER_CROP, NO_CROP)]].max(1)
meta["floor_group"] = float(np.quantile(listed(Sg, G_CLS), 0.3))
meta["floor_crop"] = float(np.quantile(listed(Sc, C_CLS), 0.3))   # single mode / reference only: multi mode assigns
# crops by the "most likely class" rule (crop_rule_compare.py), which needs no threshold
# (Per-script floors were tried -- quantiles of unlabelled real queries per script, and precision-targeted floors on
#  labelled KCC answers per script -- and did not improve native-script crop matching: see diag_crop.py / EVAL notes.
#  One floor per class type, calibrated on held-out KCC questions, is kept for simplicity.)
json.dump(meta, open(C / "clf_meta.json", "w"), indent=1)
clf = Classifier(C, backend="exact")
print("thresholds", meta["thr_group"], meta["thr_crop"], "floors", meta["floor_group"], meta["floor_crop"])

# topic of every demo KCC card from its question + answer vectors (scores averaged); the card's own question variants
# and answer are left out of the kNN vote. (The KCC query type, e.g. the catch-all "Cultural Practices", agreed less
# with independent judgments: eval/topic_label_check.py.) Crops keep the KCC crop field.
poolq = pd.read_parquet(D / "pool.parquet", columns=["qid", "pid"])
Gm = pd.read_parquet(D / "groups.parquet", columns=["gid", "member_qids"]).set_index("gid").member_qids
qid2pid = dict(zip(poolq.qid, poolq.pid))
Kg = pd.read_parquet(D / "kcc_demo.parquet", columns=["gid"])
own = [frozenset({qid2pid[q] for q in Gm[g] if q in qid2pid} | {len(pool) + len(Ew) + i}) for i, g in enumerate(Kg.gid)]
gq, cq_ = clf.scores(np.load(D / "emb_kcc_q.npy"), exclude=own)
ga, ca_ = clf.scores(np.load(D / "emb_kcc_a.npy"), exclude=own)
kg = clf._decide((gq + ga) / 2, clf.groups, -1.0)            # always the top class ("other" -> no topic)
# card crops the same way, with the "most likely class" rule used for queries (no crop when no-crop / other wins)
kc = [next(iter(d), None) for d in clf._multi((cq_ + ca_) / 2, clf.crops, max_k=1)]
pd.DataFrame(dict(group=kg, crop=kc)).to_parquet(C / "kcc_labels.parquet")
kq = pd.Series([group_label(q, q2g) for q in K.qtype])
kcr = pd.Series([crop_label(c, crops) for c in K.crop])
print("card topics: agree with KCC query type", round(float((pd.Series(kg).fillna("other") == kq).mean()), 3),
      pd.Series(kg).value_counts(dropna=False).to_dict())
listed = kcr.isin(crops).to_numpy()
kcs = pd.Series(kc)
print("card crops: KCC crop in our list", round(float(listed.mean()), 3),
      "| embedding crop assigned for those", round(float(kcs[listed].notna().mean()), 3),
      "| equals KCC crop when assigned", round(float((kcs[listed] == kcr[listed])[kcs[listed].notna()].mean()), 3),
      "| KCC no/other crop left without crop", round(float(kcs[~listed].isna().mean()), 3))

# label the reference passages (document vectors, no instruction)
Er = np.concatenate([np.load(e) for _, e in ref_pairs])
refs = pd.concat([pd.read_parquet(p, columns=["lang", "doc_id"]) for p, _ in ref_pairs], ignore_index=True)
g, c = clf.labels(Er)
out = pd.DataFrame(dict(group=g, crop=c))
out.to_parquet(C / "ref_labels.parquet")
refs = pd.concat([refs, out], axis=1)
print("reference passages:", len(out))
print("group assigned:", refs.group.notna().groupby(refs.lang).mean().round(2).to_dict())
print("crop assigned: ", refs.crop.notna().groupby(refs.lang).mean().round(2).to_dict())
print(out.group.value_counts(dropna=False).to_string())

# classify eval queries with and without the retrieval instruction (does one query vector suffice?)
ev = pd.read_json(D / "eval_queries.jsonl", lines=True)
kc = ev.kind.str.startswith("kcc").to_numpy()
gold_g = np.array([group_label(q, q2g) for q in ev.qtype], dtype=object)
gold_c = np.array([crop_label(x, crops) for x in ev.crop], dtype=object)
hand = json.load(open(Path(__file__).parent / "eval" / "cls_hand_labels.json", encoding="utf-8")).get("faq", {})
for i, q in enumerate(ev.qid_eval):
    if q in hand and hand[q]:
        hg, hc = hand[q]
        gold_g[i] = hg if hg not in (None, "?", "none") else (OTHER_GROUP if hg == "none" else None)
        gold_c[i] = hc if hc not in (None, "?", "none") else (NO_CROP if hc == "none" else None)
for variant in ("noinstr", "instr"):
    g, c = clf.labels(np.load(D / f"emb_eval_{variant}.npy"))
    for name, m in (("kcc", kc), ("faq", ~kc)):
        res = {}
        for what, pred, gold in (("group", g, gold_g), ("crop", c, gold_c)):
            pred = np.array(pred, dtype=object)
            lab = m & np.array([x is not None and x not in (OTHER_GROUP, OTHER_CROP, NO_CROP) for x in gold])
            asg = lab & np.array([p is not None for p in pred])
            res[what] = f"acc {np.mean(pred[asg] == gold[asg]):.2f} on {asg.sum()}/{lab.sum()} assigned"
        print(f"eval queries {variant:8s} {name}: {res}")
