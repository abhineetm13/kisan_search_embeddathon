"""Language census of the cleaned KCC data (2019-21): Hindi vs Marathi Devanagari answers (by caller state and by
Marathi-only words), Telugu answers, native-script questions. No model calls.
Usage: python lang_census.py INDEX_DIR DEMO_DIR
"""
import re, sys
from pathlib import Path

import pandas as pd

I, D = Path(sys.argv[1]), Path(sys.argv[2])
q = pd.read_parquet(I / "questions.parquet")
a = pd.read_parquet(I / "answers.parquet", columns=["aid", "text_clean", "script", "n_calls"])
c = pd.read_parquet(I / "calls.parquet", columns=["qid", "aid", "state"])
print("question columns", list(q.columns))

# Marathi vs Hindi word cues (frequent function words / endings that the other language does not use)
MR = re.compile(r"(?:^|\s)(?:आहे|आहेत|करावी|करावे|करावा|घ्यावी|द्यावी|फवारणी|मध्ये|साठी|किंवा|प्रति\s?एकर|हेक्टरी|ची|चे|च्या|ला|व|नाही|पाण्यात)(?=\s|$|[.,।])")
HI = re.compile(r"(?:^|\s)(?:है|हैं|करें|करे|का|की|के|में|लिए|और|नहीं|प्रति\s?एकड़|छिड़काव|दें|पानी)(?=\s|$|[.,।])")


def dev_lang(t):
    m, h = len(MR.findall(t)), len(HI.findall(t))
    return "mr" if m > h else ("hi" if h > m else "unclear")


dev = a[a.script == "Devanagari"].copy()
dev["lang_words"] = dev.text_clean.map(dev_lang)
st = c.groupby("aid").state.agg(lambda s: s.value_counts().index[0])
dev["state"] = dev.aid.map(st)
dev["maha"] = dev.state.eq("MAHARASHTRA")
print("\n== unique answers by script\n", a.script.value_counts().head(12).to_string())
print("\n== Devanagari answers: word-cue language x caller state Maharashtra")
print(pd.crosstab(dev.lang_words, dev.maha, margins=True).to_string())
print("\n== Devanagari answers, calls-weighted:", dev.groupby("lang_words").n_calls.sum().to_dict())
print("\nexamples word=mr:", dev[dev.lang_words == "mr"].text_clean.head(3).str[:100].tolist())

tel = a[a.script == "Telugu"]
print("\n== Telugu answers", len(tel), "calls", int(tel.n_calls.sum()))
ca = c.merge(a[["aid", "script"]], on="aid")
tq = ca[ca.script == "Telugu"].qid.unique()
print("questions answered in Telugu:", len(tq))

# question scripts (whole cleaned set)
tcol = "text_clean" if "text_clean" in q.columns else "text"


def script(t):
    t = str(t)
    if re.search(r"[ఀ-౿]", t): return "Telugu"
    if re.search(r"[ऀ-ॿ]", t): return "Devanagari"
    return "Latin/other"


q["qscript"] = q[tcol].map(script)
print("\n== unique questions by script\n", q.qscript.value_counts().to_string())
for s in ("Devanagari", "Telugu"):
    print(f"examples {s}:", q[q.qscript == s][tcol].head(5).str[:80].tolist())

# demo answers: Hindi vs Marathi
k = pd.read_parquet(D / "kcc_demo.parquet")
dl = [dev_lang(x["text"]) for l in k.answers for x in l if x["script"] == "Devanagari"]
print("\n== demo answers (Devanagari) by word cue:", pd.Series(dl).value_counts().to_dict())
print("demo groups with a Maharashtra caller:", int(k.states.map(lambda s: "MAHARASHTRA" in list(s or [])).sum()))
