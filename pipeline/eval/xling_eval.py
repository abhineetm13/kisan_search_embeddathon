"""Cross-language retrieval test for the reference ("generic information") panel.

Vikaspedia marks some pages as translations of each other (translatedPages, matched by page id).
For a query taken from a page in language A (its title and section headings), the translated page in
language B is a known relevant result. We measure whether it is found:
  mixed@10   in the top 10 of the whole reference pool (all languages ranked together, current panel)
  inB@k      in the top k when only language-B passages are ranked (a per-language slot)
and the language mix of the top 10 for every query (does the panel only show the query's own language?).

Usage:
  python pipeline/eval/xling_eval.py prep DEMO_DIR REFS_RAW_DIR PARQUET...        -> DEMO_DIR/xling_queries.jsonl
  (embed: python pipeline/embed/embed_api.py DEMO_DIR/xling_queries.jsonl query DEMO_DIR/emb_xling.npy --query)
  python pipeline/eval/xling_eval.py eval DEMO_DIR PARQUET EMB [PARQUET EMB ...]  -> DEMO_DIR/xling_report.json
No model calls here; queries are embedded with embed_api.py (one POST per 64 queries, with instruction).
"""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

LANGS = ["en", "hi", "mr", "te"]


def prep(demo, raw, parquets):
    refs = pd.concat([pd.read_parquet(p, columns=["lang", "doc_id", "doc_title", "section"]) for p in parquets])
    have = set(zip(refs.lang, refs.doc_id))
    trans = defaultdict(set)   # (lang, doc_id) -> {(lang, doc_id)}
    for L in LANGS:
        for line in open(Path(raw) / f"vk_{L}.jsonl", encoding="utf-8"):
            c = json.loads(line).get("ssrPageContent") or {}
            a = (L, f"vk-{c.get('id')}")
            for t in c.get("translatedPages") or []:
                b = (t.get("lgn"), f"vk-{t.get('id')}")
                if a in have and b in have and a[0] != b[0]:
                    trans[a].add(b); trans[b].add(a)
    rows = []
    for (L, did), targets in trans.items():
        d = refs[(refs.lang == L) & (refs.doc_id == did)]
        title = str(d.doc_title.iloc[0]).strip()
        heads = [h.strip() for h in d.section.fillna("").unique() if len(h.strip()) >= 10 and h.strip() != title][:2]
        for kind, q in [("title", title)] + [("heading", h) for h in heads]:
            rows.append(dict(query=q, kind=kind, lang=L, doc_id=did, targets=sorted([list(t) for t in targets])))
    pd.DataFrame(rows).to_json(Path(demo) / "xling_queries.jsonl", orient="records", lines=True, force_ascii=False)
    print(len(trans), "pages with a crawled translation;", len(rows), "queries;",
          Counter(r["lang"] for r in rows))


def evaluate(demo, pairs):
    D = Path(demo)
    refs = pd.concat([pd.read_parquet(p, columns=["lang", "doc_id"]) for p, _ in pairs], ignore_index=True)
    E = np.concatenate([np.load(e).astype(np.float32) for _, e in pairs])
    lang = refs.lang.to_numpy(dtype=object); doc = refs.doc_id.to_numpy(dtype=object)
    by_lang = {L: np.flatnonzero(lang == L) for L in LANGS}
    report = {}

    # 1) translated-page retrieval
    xq = pd.read_json(D / "xling_queries.jsonl", lines=True)
    Q = np.load(D / "emb_xling.npy").astype(np.float32)
    rec = defaultdict(lambda: defaultdict(list))
    mix = defaultdict(Counter)
    for i, r in xq.iterrows():
        s = E @ Q[i]
        top10 = np.argsort(-s)[:10]
        mix[r.lang].update(lang[top10])
        for L in [r.lang] + [t[0] for t in r.targets]:
            if L == r.lang:
                want = r.doc_id
            else:
                want = next(t[1] for t in r.targets if t[0] == L)
            ii = by_lang[L]
            order = ii[np.argsort(-s[ii])]
            docs_in_order = doc[order]
            rank = int(np.flatnonzero(docs_in_order == want)[0]) + 1
            key = f"{r.lang}->{L}"
            rec[key]["inB@1"].append(rank <= 1); rec[key]["inB@2"].append(rank <= 2)
            rec[key]["inB@5"].append(rank <= 5)
            rec[key]["mixed@10"].append(bool(np.any((doc[top10] == want) & (lang[top10] == L))))
    report["translated_page"] = {k: {m: round(float(np.mean(v)), 2) for m, v in d.items()} | {"n": len(d["inB@5"])}
                                 for k, d in sorted(rec.items())}
    report["top10_lang_mix_xling_queries"] = {L: {k: round(v / sum(c.values()), 2) for k, v in c.most_common()}
                                              for L, c in mix.items()}

    # 2) language mix of top 10 for the 100 eval queries
    ev = pd.read_json(D / "eval_queries.jsonl", lines=True)
    QE = np.load(D / "emb_eval_instr.npy").astype(np.float32)
    mix2 = defaultdict(Counter)
    for i, r in ev.iterrows():
        mix2[r.kind].update(lang[np.argsort(-(E @ QE[i]))[:10]])
    report["top10_lang_mix_eval_queries"] = {k: {l: round(v / sum(c.values()), 2) for l, v in c.most_common()}
                                             for k, c in mix2.items()}
    json.dump(report, open(D / "xling_report.json", "w"), indent=1, ensure_ascii=False)
    tp = pd.DataFrame(report["translated_page"]).T
    print(tp.to_string())
    for k in ("top10_lang_mix_xling_queries", "top10_lang_mix_eval_queries"):
        print("\n" + k); [print(" ", a, b) for a, b in report[k].items()]


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        prep(sys.argv[2], sys.argv[3], sys.argv[4:])
    else:
        evaluate(sys.argv[2], list(zip(sys.argv[3::2], sys.argv[4::2])))
