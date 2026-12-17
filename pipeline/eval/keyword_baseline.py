"""Keyword-search baseline: BM25 over the same call-centre cards and reference passages, no model at all.

BM25 (k1 = 1.5, b = 0.75) ranks the same texts that Param 2 Embedding embeds (the card's lead question; the passage's
title + heading + text). Tokens: lower-cased words split at spaces, punctuation and symbols, in any script; no
stemming, no stopword list. Its top 300 candidates go through exactly the same display rules as the product
(Index.display: duplicate cards folded, one passage per document, 2 per language), so only the ranker differs.

Measured on the evaluation queries in evaluation/queries/ with the same metrics as eval_native.py / eval_demo.py,
and compared with the product's numbers from evaluation/results/:
  kcc_mt / roman  strict known answer: R@1/5/10, MRR (40 held-out KCC questions in en, hi, mr, te; 13 Roman Hindi)
  stt             real Hindi / Telugu farmer questions vs their English translation: same top-5 cards, same panel
  faq             Vikaspedia FAQ headings (hi, mr, te): another passage of the FAQ's own page in the panel
  no_result       share of queries for which keyword search finds no call-centre card at all

Usage: python pipeline/eval/keyword_baseline.py DEMO_DIR EVAL_DIR      (e.g. data/demo evaluation)
  -> EVAL_DIR/results/keyword_baseline_report.json and keyword_baseline_comparison.md
"""
import json, math, sys, unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from search import Index  # noqa: E402

N_CAND = 300


def tokens(text):
    t = "".join(" " if unicodedata.category(ch)[0] in "PSZC" else ch for ch in str(text).lower())
    return t.split()


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokens(d)) for d in docs]
        self.len = np.array([sum(c.values()) for c in self.tf], np.float32)
        self.avg = float(self.len.mean()) if len(docs) else 1.0
        df = Counter(w for c in self.tf for w in c)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}
        self.post = {}
        for i, c in enumerate(self.tf):
            for w in c:
                self.post.setdefault(w, []).append(i)

    def search(self, query, n=N_CAND):
        s = Counter()
        for w in set(tokens(query)):
            for i in self.post.get(w, ()):
                f = self.tf[i][w]
                s[i] += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        top = s.most_common(n)
        return np.array([i for i, _ in top], int), np.array([x for _, x in top], np.float32)


def main():
    D, E = Path(sys.argv[1]), Path(sys.argv[2])
    idx = Index(D, [(D / "refs_chunks.parquet", D / "emb_refs.npy"), (D / "refs_chunks_mrte.parquet", D / "emb_refs_mrte.npy")])
    kcc_bm = BM25(idx.kcc.text_clean.fillna("").tolist())
    ref_text = idx.refs.text_embed.fillna("").to_numpy(dtype=object)
    ref_bm = {L: BM25(ref_text[ids].tolist()) for L, ids in idx.ref_ids.items()}

    def run(q, exclude=()):
        ki, ks = kcc_bm.search(q)
        cref = {}
        for L, bm in ref_bm.items():
            loc, sc = bm.search(q)
            if len(loc):
                cref[L] = (idx.ref_ids[L][loc], sc)
        kr, rr, _ = idx.display((ki, ks), cref, {}, 10, 2, None, exclude)
        return dict(top=[k for k, _, _ in kr], cards=[{k, *f} for k, _, f in kr],
                    panel=[c for _, ids in rr for c in ids], empty=len(ki) == 0)

    Q = pd.read_json(E / "queries" / "native_590.jsonl", lines=True)
    res = {r.qid: run(r.query) for r in Q.itertuples()}
    rows = []
    for r in Q.itertuples():
        o = res[r.qid]; row = dict(set=r.set, lang=r.lang, no_result=o["empty"])
        if isinstance(r.relevant_kids, list) and r.relevant_kids:
            rel = set(r.relevant_kids)
            f = next((j for j, c in enumerate(o["cards"]) if c & rel), None)
            row.update({"R@1": f is not None and f < 1, "R@5": f is not None and f < 5, "R@10": f is not None,
                        "MRR": 1 / (f + 1) if f is not None else 0.0})
        if r.set == "stt":
            e = res[f"{r.qid}:en"]
            row["kcc_overlap@5"] = len(set(o["top"][:5]) & set(e["top"][:5])) / 5
            row["panel_overlap"] = len(set(o["panel"]) & set(e["panel"])) / max(len(o["panel"]), 1)
        rows.append(row)
    F = pd.read_json(E / "queries" / "eval_100.jsonl", lines=True)
    for r in F[F.kind.str.startswith("faq")].itertuples():
        o = run(r.query, exclude={int(r.source_cid)})
        rows.append(dict(set="faq", lang=r.lang, no_result=o["empty"],
                         **{"ref_samedoc@panel": any(idx.refs.doc_id[c] == r.source_doc for c in o["panel"])}))
    R = pd.DataFrame(rows)
    cols = [c for c in ["R@1", "R@5", "R@10", "MRR", "kcc_overlap@5", "panel_overlap", "ref_samedoc@panel", "no_result"] if c in R]
    out = R.groupby(["set", "lang"])[cols].mean().round(3)
    out["n"] = R.groupby(["set", "lang"]).size()
    print(out.to_string())
    rep = {f"{a}/{b}": {k: (None if pd.isna(v) else float(v)) for k, v in d.items()} for (a, b), d in out.to_dict("index").items()}
    json.dump(rep, open(E / "results" / "keyword_baseline_report.json", "w"), indent=1)

    # comparison with the product (plain similarity and final), from the committed result files
    nat = json.load(open(E / "results" / "native_report.json"))
    e100 = json.load(open(E / "results" / "eval_100_report.json"))
    f2 = lambda x: "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.2f}"
    names = {"en": "English", "hi": "Hindi", "mr": "Marathi", "te": "Telugu", "hi_roman": "Roman Hindi"}
    md = ["| Query language | Keyword (BM25) top 5 / MRR | Param 2, plain top 5 / MRR | **Param 2, final** top 5 / MRR | Keyword: no card found |",
          "|---|---|---|---|---|"]
    for key in ["kcc_mt/en", "kcc_mt/hi", "kcc_mt/mr", "kcc_mt/te", "roman/hi_roman"]:
        b, p, t = rep[key], nat["plain"][key], nat["tuned"][key]
        md.append(f"| {names[key.split('/')[1]]} | {f2(b['R@5'])} / {f2(b['MRR'])} | {f2(p['R@5'])} / {f2(p['MRR'])} | "
                  f"**{f2(t['R@5'])} / {f2(t['MRR'])}** | {f2(b['no_result'])} |")
    md += ["", "| Real farmer questions vs their English translation | Keyword: same top-5 cards / same panel | "
           "**Param 2, final**: same top-5 cards / same panel |", "|---|---|---|"]
    for key in ["stt/hi", "stt/te"]:
        b, t = rep[key], nat["tuned"][key]
        md.append(f"| {names[key.split('/')[1]]} | {f2(b['kcc_overlap@5'])} / {f2(b['panel_overlap'])} | "
                  f"**{f2(t['kcc_overlap@5'])} / {f2(t['panel_overlap'])}** |")
    md += ["", "| Vikaspedia FAQ heading: own page in the panel | Keyword (BM25) | Param 2, plain | **Param 2, final** |",
           "|---|---|---|---|"]
    for L in ["hi", "mr", "te"]:
        b = rep[f"faq/{L}"]["ref_samedoc@panel"]
        p, t = e100["multi/plain"][f"faq_{L}"]["ref_samedoc@panel"], e100["multi/tuned"][f"faq_{L}"]["ref_samedoc@panel"]
        md.append(f"| {names[L]} | {f2(b)} | {f2(p)} | **{f2(t)}** |")
    (E / "results" / "keyword_baseline_comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
