"""Build ~100 evaluation queries from real data (no hand-written queries, no model).

  kcc_en        40  held-out KCC questions in English, with no near-duplicate in the indexed pool
  kcc_roman_hi  30  held-out KCC questions in Roman-script Hindi (>= 2 Hindi function words), same condition
  faq_hi/mr/te  10 each: question headings from Vikaspedia FAQ-style passages that name a crop (native script)

Relevance
  KCC queries: relevant_kids = demo groups that gave the held-out question's own answer (strict);
               crop / qtype = the held-out question's labels (lenient check: same crop and topic in the top 5).
  FAQ queries: source_cid = the passage the heading belongs to (excluded when scoring the reference panel, since the
               heading is part of that passage's embedded text); crop = crop label detected in the heading by the lexicon.

Usage: python build_eval.py INDEX_DIR DEMO_DIR
"""
import re, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from search import CropDetector  # noqa: E402

D, DEMO = Path(sys.argv[1]), Path(sys.argv[2])
rng = np.random.default_rng(11)
kcc = pd.read_parquet(DEMO / "kcc_demo.parquet")
T = pd.read_parquet(DEMO / "test.parquet")
det = CropDetector(DEMO / "crop_lexicon.json")

# ------------------------------------------------ strict relevance: groups that gave the same answer text
need = {int(a) for aids in kcc.aids for a in aids}
ans = pd.read_parquet(D / "answers.parquet", columns=["aid", "text_clean"])
ans = ans[ans.aid.isin(need)].set_index("aid").text_clean
norm = lambda t: re.sub(r"[^\wऀ-෿]+", " ", t.lower()).strip()
key2kids = {}
for k, aids in zip(kcc.kid, kcc.aids):
    for a in aids:
        if a in ans.index:
            key2kids.setdefault(norm(ans[a]), set()).add(int(k))
T["relevant_kids"] = T.answer_keys.map(lambda ks: sorted({k for key in ks for k in key2kids.get(key, ())}))
T = T[~T.near_dup_in_pool & (T.relevant_kids.map(len) <= 20)]          # no easy near-duplicates, no catch-all answers

HI_WORDS = r"\b(?:ki|ke|ka|mein|hai|hain|kya|kaise|kese|kare|karen|karna|kab|kitna|kitni|liye|lie|nahi|nhi|aur|dawa|fasal|kheti|jankari|batao|bataye|upay|rog|keet|kida|khad|beej|kisme|chahiye|raha|rahi|lagi|laga)\b"
n_hi = T.text.str.lower().str.count(HI_WORDS)
T["roman_hi"] = n_hi >= 2
T["has_answer"] = T.relevant_kids.map(len) > 0
labelled = T.crop.ne("") | T.qtype.ne("")


def take(df, n):
    # prefer questions whose answer is in the demo (strict check possible), then fill with labelled ones
    a = df[df.has_answer]
    b = df[~df.has_answer & labelled.reindex(df.index, fill_value=False)]
    a = a.sample(min(n, len(a)), random_state=1)
    return pd.concat([a, b.sample(min(n - len(a), len(b)), random_state=1)])


en = take(T[~T.roman_hi], 40)
rh = take(T[T.roman_hi], 30)
rows = []
for kind, part in (("kcc_en", en), ("kcc_roman_hi", rh)):
    for r in part.itertuples():
        rows.append(dict(qid_eval=f"{kind}-{r.tid}", kind=kind, lang="en" if kind == "kcc_en" else "hi_roman", query=r.text,
                         crop=r.crop, qtype=r.qtype, relevant_kids=[int(x) for x in r.relevant_kids], source_cid=None, source_doc=None))

# ------------------------------------------------ native-script FAQ headings from Vikaspedia
refs = pd.concat([pd.read_parquet(DEMO.parent / "refs_chunks.parquet"), pd.read_parquet(DEMO.parent / "refs_chunks_mrte.parquet")],
                 keys=["a", "b"]).reset_index(level=0).reset_index(drop=True)
refs["gcid"] = range(len(refs))                                       # position in the concatenated reference index
QWORDS = {"hi": r"क्या|कैसे|कब|कौन|कितन", "mr": r"काय|कसे|कशी|केव्हा|कोणत|किती", "te": r"ఏమిటి|ఎలా|ఎప్పుడు|ఏ |ఎంత|ఎందుకు"}
for lang in ("hi", "mr", "te"):
    sec = refs.section.str.strip()
    is_q = sec.str.contains(r"[?？]\s*$") | sec.str.contains(QWORDS[lang])
    r = refs[(refs.lang == lang) & is_q & (sec.str.len() >= 15)]
    r = r[r.groupby("doc_id").doc_id.transform("size") >= 2]          # the document has other passages to find
    r = r.drop_duplicates("section")
    r = r.assign(crops=r.section.map(lambda s: sorted(det.detect(s))))
    one = r[r.crops.map(len) == 1]
    rest = r[r.crops.map(len) == 0]
    pick = one.sample(min(10, len(one)), random_state=2)
    pick = pd.concat([pick, rest.sample(min(10 - len(pick), len(rest)), random_state=2)])
    print(lang, "question headings:", len(r), "| naming one crop:", len(one), "| picked", len(pick))
    for x in pick.itertuples():
        rows.append(dict(qid_eval=f"faq_{lang}-{x.gcid}", kind=f"faq_{lang}", lang=lang, query=x.section.strip(),
                         crop=x.crops[0] if x.crops else "", qtype="", relevant_kids=[], source_cid=int(x.gcid),
                         source_doc=x.doc_id))

E = pd.DataFrame(rows)
E.to_json(DEMO / "eval_queries.jsonl", orient="records", lines=True, force_ascii=False)
print("total", len(E), E.groupby("kind").size().to_dict())
print("KCC queries with a strict answer label:", int((E.relevant_kids.map(len) > 0).sum()))
for k, g in E.groupby("kind"):
    print(f"\n{k}:", g["query"].head(4).str[:90].tolist())
