"""Native-script additions to the classifier bank: Telugu and Marathi KCC answers with the crop / query type of the
calls they answered (majority label). Answers given to held-out test questions are left out.
Hindi vs Marathi (both Devanagari) by Marathi-only / Hindi-only function words, ties broken by the callers' state.
No model calls. Usage: python add_bank_answers.py INDEX_DIR DEMO_DIR [PER_LANG=10000]
Writes DEMO_DIR/cls/bank_native.jsonl (text, lang, crop, qtype, n_calls)
"""
import re, sys
from pathlib import Path

import pandas as pd

I, D = Path(sys.argv[1]), Path(sys.argv[2])
N = int(sys.argv[3]) if len(sys.argv) > 3 else 10000
MR = re.compile(r"(?:^|\s)(?:आहे|आहेत|करावी|करावे|करावा|घ्यावी|द्यावी|फवारणी|मध्ये|साठी|किंवा|प्रति\s?एकर|हेक्टरी|ची|चे|च्या|ला|व|नाही|पाण्यात)(?=\s|$|[.,।])")
HI = re.compile(r"(?:^|\s)(?:है|हैं|करें|करे|का|की|के|में|लिए|और|नहीं|प्रति\s?एकड़|छिड़काव|दें|पानी)(?=\s|$|[.,।])")


def dev_lang(t, state):
    m, h = len(MR.findall(t)), len(HI.findall(t))
    if m != h:
        return "mr" if m > h else "hi"
    return "mr" if state == "MAHARASHTRA" else "hi"


a = pd.read_parquet(I / "answers.parquet", columns=["aid", "text_clean", "script", "n_calls", "is_referral"])
a = a[a.script.isin(["Telugu", "Devanagari"]) & ~a.is_referral & (a.text_clean.str.len() >= 25)]
c = pd.read_parquet(I / "calls.parquet", columns=["qid", "aid", "state", "crop", "qtype"])
c = c[c.aid.isin(a.aid)]
# held-out test questions are not in calls.parquet; leave out any answer text that was also given to a test question
T = pd.read_parquet(I / "test.parquet", columns=["answers"])
test_txt = {(x.get("text_clean") or x.get("text")) if isinstance(x, dict) else str(x) for l in T.answers for x in (l if l is not None else [])}
bad = set(a[a.text_clean.isin(test_txt)].aid)
test_q = T
mode = lambda s: s.value_counts().index[0] if s.notna().any() else None
lab = c.groupby("aid").agg(crop=("crop", mode), qtype=("qtype", mode), state=("state", mode))
a = a[~a.aid.isin(bad)].merge(lab, left_on="aid", right_index=True)
a["lang"] = [("te" if s == "Telugu" else dev_lang(t, st)) for s, t, st in zip(a.script, a.text_clean, a.state)]
out = (a[a.lang.isin(["te", "mr"])].sort_values("n_calls", ascending=False).groupby("lang").head(N)
       .rename(columns={"text_clean": "text"})[["aid", "text", "lang", "crop", "qtype", "n_calls"]])
out.to_json(D / "cls" / "bank_native.jsonl", orient="records", lines=True, force_ascii=False)
print("left out (answers to test questions):", len(bad), "| test qids known:", len(test_q))
print(out.lang.value_counts().to_dict())
print(out.groupby("lang").crop.apply(lambda s: s.value_counts().head(5).to_dict()).to_string()[:800])
