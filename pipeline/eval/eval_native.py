"""Language-wise evaluation with native-script queries (no model calls here; queries embedded with embed_api.py).

Sets (native/ built by native_eval_prep.py + translate_it2.py; translation is for evaluation data only):
  kcc_mt  the 40 held-out English KCC queries with known answers, plus IndicTrans2 translations to hi / mr / te
          -> strict R@1/5/10, MRR, crop@5, qtype@5 and classification accuracy, per language (same questions)
  stt     100 Hindi + 100 Telugu real farmer questions (DigiGreen Agri STT transcripts) and English translations
          -> consistency: overlap of the top-5 KCC results / reference panel between the native question and its
             English translation, and whether the predicted crop / group agree
  roman   the 30 Roman-Hindi KCC queries of eval_queries.jsonl (known answers for 13)
Reference panel (2 best passages per language): ref_crop@panel = share of panel passages naming the query's crop
(crop-name lexicon used only as a judge); judged relevance comes from judge_metrics.py.
Configs: "plain" (similarity only) and "tuned" (crop / topic boosts chosen on the dev split, tune_boosts.py); both
measure exactly what the app shows (Index.ranked: duplicate cards folded, one passage per document per language).

Usage:
  python eval_native.py prep DEMO_DIR            -> native/native_queries.jsonl (then embed -> native/emb_native.npy)
  python eval_native.py eval DEMO_DIR PARQUET EMB [PARQUET EMB ...]   -> native/native_report.json, native/pool.jsonl
"""
import json, re, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

D = Path(sys.argv[2]); N = D / "native"
import os
SFX = "_" + os.environ["EVAL_TAG"] if os.environ.get("EVAL_TAG") else ""      # e.g. faiss_1024


def prep():
    rows = []
    k = pd.read_json(N / "kcc_en_mt.jsonl", lines=True)
    for _, r in k.iterrows():
        for L, col in (("en", "query"), ("hi", "query_hi"), ("mr", "query_mr"), ("te", "query_te")):
            rows.append(dict(qid=f"{r.qid_eval}:{L}", base=r.qid_eval, set="kcc_mt", lang=L, query=r[col],
                             relevant_kids=r.relevant_kids, crop=r.crop, qtype=r.qtype))
    for L in ("hi", "te"):
        s = pd.read_json(N / f"stt_{L}_en.jsonl", lines=True)
        for _, r in s.iterrows():
            rows.append(dict(qid=r.qid, base=r.qid, set="stt", lang=L, query=r.query))
            rows.append(dict(qid=f"{r.qid}:en", base=r.qid, set="stt_en", lang="en", query=r.query_en))
    ev = pd.read_json(D / "eval_queries.jsonl", lines=True)
    for _, r in ev[ev.kind == "kcc_roman_hi"].iterrows():
        rows.append(dict(qid=r.qid_eval, base=r.qid_eval, set="roman", lang="hi_roman", query=r.query,
                         relevant_kids=r.relevant_kids, crop=r.crop, qtype=r.qtype))
    df = pd.DataFrame(rows)
    df.to_json(N / "native_queries.jsonl", orient="records", lines=True, force_ascii=False)
    print(df.groupby(["set", "lang"]).size().to_string())


def evaluate(pairs):
    from classify import crop_label, group_label, load_taxonomy
    from search import Index, Weights
    from textlang import script_of
    idx = Index(D, pairs)
    Q = pd.read_json(N / "native_queries.jsonl", lines=True)
    E = np.load(N / "emb_native.npy").astype(np.float32)
    assert len(E) == len(Q)
    _, _, q2g, crops_list, _, _ = load_taxonomy()
    lex = json.load(open(D / "crop_lexicon.json", encoding="utf-8"))
    names = {c: [n for n in d["names"] if len(n) >= 3] for c, d in lex.items()}
    ref_text = (idx.refs.doc_title.fillna("") + " " + idx.refs.section.fillna("") + " " + idx.refs.text.fillna("")).str.lower().to_numpy(dtype=object)
    kcrop = idx.kcc.crop.fillna("").to_numpy(dtype=object); kqt = idx.kcc.qtype.fillna("").to_numpy(dtype=object)
    # what the app shows (Index.ranked): plain similarity vs the dev-tuned crop / topic boosts
    configs = {"plain": ("multi", Weights(0, 0)), "tuned": ("multi", idx.weights)}
    res = {}          # (config, qid) -> dict
    for cname, (mode, w) in configs.items():
        for i, r in Q.iterrows():
            kr, rr, info = idx.ranked(E[i], None, 10, 2, w, mode, script_of(r.query))
            top = np.array([k for k, _, _ in kr])
            cards = [{k, *f} for k, _, f in kr]                   # a card covers the questions folded into it
            panel = np.array([c for _, ids in rr for c in ids])
            res[(cname, r.qid)] = dict(top=top, cards=cards, panel=panel, info=info)
    report = {}
    for cname in configs:
        rows = []
        for i, r in Q.iterrows():
            o = res[(cname, r.qid)]; top, panel, info, cards = o["top"], o["panel"], o["info"], o["cards"]
            row = dict(set=r.set, lang=r.lang)
            if isinstance(r.relevant_kids, list) and r.relevant_kids:
                rel = set(r.relevant_kids)
                f = next((j for j, c in enumerate(cards) if c & rel), None)
                row.update({"R@1": f is not None and f < 1, "R@5": f is not None and f < 5, "R@10": f is not None,
                            "MRR": 1 / (f + 1) if f is not None else 0.0})
            if isinstance(r.crop, str) and r.crop not in ("", "Others", "0"):
                row["crop@5"] = float(np.mean([kcrop[k] == r.crop for k in top[:5]]))
                nm = names.get(r.crop, [])
                pat = re.compile("|".join(map(re.escape, nm))) if nm else None
                row["ref_crop@panel"] = float(np.mean([bool(pat and pat.search(ref_text[c])) for c in panel]))
                gc = crop_label(r.crop, crops_list)
                if info["crops"]:
                    row["crop_ok"] = gc in info["crops"]
                row["crop_assigned"] = bool(info["crops"])
            if isinstance(r.qtype, str) and r.qtype:
                row["qtype@5"] = float(np.mean([kqt[k] == r.qtype for k in top[:5]]))
                gg = group_label(r.qtype, q2g)
                if info["groups"]:
                    row["grp_ok"] = gg in info["groups"]
                row["grp_assigned"] = bool(info["groups"])
            if r.set == "stt":
                e = res[(cname, f"{r.qid}:en")]
                row["kcc_overlap@5"] = len(set(top[:5]) & set(e["top"][:5])) / 5
                row["panel_overlap"] = len(set(panel) & set(e["panel"])) / max(len(panel), 1)
                row["crop_agree"] = info["crop"] == e["info"]["crop"]
                row["grp_agree"] = info["group"] == e["info"]["group"]
                row["n_crops"] = len(info["crops"]); row["n_groups"] = len(info["groups"])
            rows.append(row)
        R = pd.DataFrame(rows)
        cols = [c for c in ["R@1", "R@5", "R@10", "MRR", "crop@5", "qtype@5", "ref_crop@panel", "crop_assigned", "crop_ok",
                            "grp_assigned", "grp_ok", "kcc_overlap@5", "panel_overlap", "crop_agree", "grp_agree", "n_crops", "n_groups"] if c in R]
        out = R.groupby(["set", "lang"])[cols].mean().round(3)
        out["n"] = R.groupby(["set", "lang"]).size()
        report[cname] = out
        print(f"\n== {cname}\n{out.to_string()}")
    json.dump({c: {f"{a}/{b}": v for (a, b), v in df.to_dict("index").items()} for c, df in report.items()},
              open(N / f"native_report{SFX}.json", "w"), indent=1, default=float)

    # judging pool: 20 queries per language (real farmer questions where we have them), panel passages of two configs
    rng = np.random.RandomState(11)
    pick = []
    for st, L, n in (("kcc_mt", "en", 20), ("stt", "hi", 20), ("stt", "te", 20), ("kcc_mt", "mr", 20), ("roman", "hi_roman", 10)):
        ids = Q[(Q.set == st) & (Q.lang == L)].qid.tolist()
        pick += list(rng.choice(ids, min(n, len(ids)), replace=False))
    gloss = dict(zip(Q.base[Q.set == "stt_en"], Q["query"][Q.set == "stt_en"]))
    pool, seen = [], set()
    for qid in pick:
        r = Q[Q.qid == qid].iloc[0]
        for cname in configs:
            for c in res[(cname, qid)]["panel"]:
                if (qid, int(c)) in seen:
                    continue
                seen.add((qid, int(c)))
                pool.append(dict(pair_id=f"{qid}|{int(c)}", qid=qid, lang=r.lang, query=r.query,
                                 query_en_gloss=gloss.get(r.base) if r.set == "stt" else None,
                                 passage_lang=idx.ref_lang[c], title=idx.refs.doc_title[c], section=idx.refs.section[c],
                                 text=str(idx.refs.text[c])[:700]))
    pd.DataFrame(pool).to_json(N / f"pool{SFX}.jsonl", orient="records", lines=True, force_ascii=False)
    panels = {f"{c}|{q}": [int(x) for x in res[(c, q)]["panel"]] for q in pick for c in configs}
    json.dump(panels, open(N / f"pool_panels{SFX}.json", "w"))
    print("\njudging pool:", len(pool), "pairs for", len(pick), "queries")


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        prep()
    else:
        evaluate(list(zip(sys.argv[3::2], sys.argv[4::2])))
