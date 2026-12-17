"""Clean the Kisan Call Centre (KCC) logs (2019-2021) and collapse them into an index-ready form.

Input : raw KCC parquet files (Hugging Face mirror AnmolNimmala0/kcc-farmer-query-transcripts,
        derived from data.gov.in resource cef25fe2-9231-4128-8aec-2c948fedd43f, GODL-India).
Output (in OUT_DIR):
  questions.parquet  one row per unique cleaned question: qid, text_clean (embedded), text (display),
                     n_calls, top crop / query type, answer list
  answers.parquet    one row per unique cleaned answer: aid, text_clean (embedded), text (display),
                     n_calls, n_questions, script, flags (generic, referral)
  calls.parquet      one row per kept call: qid, aid, state, district, block, year, month, crop, qtype, season
  test.parquet       held-out questions (never in the index) with their answers, for evaluation
  clean_stats.json   counts at every step

No model is used here: only rules, regular expressions and counting.
Usage: python pipeline/prepare/clean_kcc.py RAW_DIR OUT_DIR [--sample N_FILES]
"""
import glob, json, re, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # pipeline/: shared modules
from privacy import MOBILE  # mobile-number mask, shared with the one-off pass over released text

RAW, OUT = Path(sys.argv[1]), Path(sys.argv[2])
SAMPLE = int(sys.argv[sys.argv.index("--sample") + 1]) if "--sample" in sys.argv else None
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()
stats = {}


def log(msg, **kw):
    stats.update(kw)
    print(f"[{time.time() - T0:6.0f}s] {msg}", kw if kw else "", flush=True)


# ------------------------------------------------------------------ load
files = sorted(glob.glob(str(RAW / "*.parquet")))[: SAMPLE or None]
cols = ["KCCCallID", "Season", "Sector", "Category", "Crop", "QueryType", "QueryText", "KccAns",
        "StateName", "DistrictName", "BlockName", "CreatedOn", "_Year", "_Month"]
df = ds.dataset(files).to_table(columns=cols, filter=ds.field("_Year") >= 2019).to_pandas()
for c in cols:
    if df[c].dtype != "int64":
        df[c] = df[c].fillna("").astype(str).str.strip()
log("loaded 2019-21", rows_loaded=len(df))

# ------------------------------------------------------------------ metadata tidy
BAD_LABEL = r"\d*|NA|0|null|None"
for c in ["Season", "Sector", "Category", "Crop", "QueryType"]:
    df[c] = df[c].str.replace(r"\s+", " ", regex=True).str.strip()
    df.loc[df[c].str.fullmatch(BAD_LABEL), c] = ""
df["StateName"] = df.StateName.replace({"JHARKAND": "JHARKHAND", "TAMILNADU": "TAMIL NADU"})

# ------------------------------------------------------------------ row filters
q, a = df.QueryText, df.KccAns
f_weather = df.QueryType.str.contains("(?i)weather") | q.str.contains("(?i)weather|mausam|mosam|rain ?fall forecast")
f_price = df.QueryType.str.contains("(?i)market") | q.str.contains("(?i)market (?:rate|price)|mandi (?:rate|bhav|price)|\\bbhav\\b")
f_lost = a.str.contains(r"\?{3,}") | q.str.contains(r"\?{3,}\w|\w\?{3,}")
f_empty = (a.str.len() < 10) | (q.str.len() < 5)
f_long = (a.str.len() > 3000) | (q.str.len() > 400)          # parsing accidents (whole files in one cell)
stats["dropped"] = {k: int(v.sum()) for k, v in dict(weather=f_weather, market_price=f_price, destroyed_text=f_lost,
                                                       empty_or_tiny=f_empty, overlong=f_long).items()}
df = df[~(f_weather | f_price | f_lost | f_empty | f_long)].reset_index(drop=True)
log("after row filters", rows_after_filters=len(df))

# ------------------------------------------------------------------ question cleaning
QPREFIX = re.compile(
    r"^\s*(?:"
    r"farm?n?er(?:'?s)?\s+(?:is\s+)?(?:asked|asking|asks?|wants?|wanted|needs?|need|query|queries|called)\s*(?:to\s+know\s*)?(?:query\s+)?(?:information\s+)?(?:on|about|for|regarding|related\s+to|of)?|"
    r"(?:please\s+)?tell\s+(?:me\s+)?(?:about\s+)?(?:of\s+)?(?:the\s+)?|"
    r"asking\s+(?:about|for|regarding)|asked\s+(?:about|for|regarding)|ask(?:ed)?\s+(?:about|for)|"
    r"information\s+(?:about|regarding|on|of|for)|info\s+(?:about|regarding|on)|"
    r"(?:want|wants)\s+to\s+know\s*(?:about)?|to\s+know\s+(?:about)?|"
    r"query\s+(?:about|regarding|on|for)|"
    r"(?:need|needs|required?)\s+(?:information|info|details)\s*(?:about|regarding|on|of)?|"
    r"(?:give|provide)\s+(?:me\s+)?(?:information|details)\s*(?:about|on|regarding|of)?|"
    r"details?\s+(?:about|of|regarding)|"
    r"regarding|about"
    r")\s*[:\-]?\s*", re.I)
QPREFIX2 = re.compile(r"^\s*(?:information|info|details|query|the|about|of|on|regarding)\b\s*[:\-]?\s*", re.I)
GENERIC_Q = re.compile(r"(?i)^(?:general|gernal|genral)\s+(?:information|query|info)|^(?:test|blank|wrong|missed)\s+call|"
                       r"call\s+(?:disconnect|drop|cut)|^no\s+(?:query|response|voice)|^(?:hello|hi|ok|thanks?|thank you)\W*$")


def clean_q(t: str) -> str:
    t = t.replace("\t", " ").replace("\n", " ")
    for _ in range(2):
        t = QPREFIX.sub("", t, count=1)
    t = QPREFIX2.sub("", t, count=1)
    t = re.sub(r"\s+", " ", t).strip().rstrip(" .?:-!,;").lstrip(" .?:-!,;")
    return t.lower()


def norm_key(t: str) -> str:
    return re.sub(r"[^\wऀ-෿]+", " ", t.lower()).strip()


t = time.time()
uq = pd.Series(df.QueryText.unique())
uq_clean = uq.map(clean_q)
qmap = dict(zip(uq, uq_clean))
df["q_clean"] = df.QueryText.map(qmap)
df["q_key"] = df.q_clean.map(norm_key)
bad_q = df.q_clean.str.contains(GENERIC_Q) | (df.q_key.str.len() < 4)
stats["dropped"]["generic_or_empty_question"] = int(bad_q.sum())
df = df[~bad_q].reset_index(drop=True)
log(f"questions cleaned ({time.time() - t:.0f}s)", unique_raw_questions=len(uq))

# ------------------------------------------------------------------ answer cleaning
SALUTE = re.compile(
    r"^\s*(?:[-–—*.:]+\s*)?(?:"
    r"श्री\s*मान\s*जी|श्रीमान\s*जी|श्रीमान|महोदय|महोदया|मान्यवर|किसान\s*भाई|किसान\s*बंधु|किसान\s*भाइयों|प्रिय\s*किसान|सर\s*जी|सर|जी|नमस्कार|नमस्ते|"
    r"शेतकरी\s*बंधू|शेतकरी\s*मित्र|ખેડૂત\s*મિત્ર|ਕਿਸਾਨ\s*ਵੀਰ|ਸਤਿ\s*ਸ੍ਰੀ\s*ਅਕਾਲ|"
    r"sir\s*ji|sir|madam|dear\s+farmer|respected\s+(?:sir|farmer)|farmer\s+is\s+(?:advised|recommended)"
    r")\s*[,।:;\-]*\s*", re.I)
TAMIL_QA = re.compile(r"^.*?பதில்\s*[:;\-]*\s*", re.S)
EN_QA = re.compile(r"^\s*(?:q(?:uestion|uery)?\s*[:\-].*?)\b(?:a(?:ns(?:wer)?)?)\s*[:\-]\s*", re.I | re.S)
THANKS = re.compile(r"(?i)thank|धन्यवाद|आभार|ધન્યવાદ|આભાર|ਧੰਨਵਾਦ|நன்றி|ధన్యవాదాలు|ಧನ್ಯವಾದ|ধন্যবাদ")
CALLCTX = re.compile(r"(?i)call|कॉल|काल|કોલ|ਕਾਲ|அழைப்")
URL = re.compile(r"(?i)(?:https?://|www\.)\S+|\b[\w.-]+\.(?:gov|nic|org|com)\.in\S*|\b[\w.-]+\.(?:com|org|in)\b\S*")
REFERRAL = re.compile(r"(?i)contact|संपर्क|सम्पर्क|संपर्क|भेट द्या|ಸಂಪರ್ಕ|தொடர்பு|సంప్రదించ|સંપર્ક|ਸੰਪਰਕ|যোগাযোগ|visit\s+(?:your|nearest)|"
                      r"helpline|toll\s*free|टोल\s*फ्री|हेल्पलाइन")


def clean_a(t: str) -> str:
    t = t.replace("\r", "\n").replace("\t", " ")
    if "பதில்" in t:
        t = TAMIL_QA.sub("", t, count=1)
    t = EN_QA.sub("", t, count=1)
    for _ in range(3):
        t2 = SALUTE.sub("", t, count=1)
        if t2 == t:
            break
        t = t2
    t = MOBILE.sub("[mobile number removed]", t)
    t = re.sub(r"[  ]+", " ", t)
    t = re.sub(r"\n\s*\n+", "\n", t).strip(" \n-–—*|/.,:;")
    return t


def is_non_answer(raw: str, cl: str) -> bool:
    body = URL.sub("", cl)
    body_letters = re.sub(r"[\W\d_]+", "", body)
    if len(body_letters) < 6:                           # only a URL, numbers or punctuation
        return True
    if THANKS.search(cl) and CALLCTX.search(cl) and len(cl) < 90:   # "thanks for calling KCC"
        return True
    if re.fullmatch(r"(?i)\W*(?:ok|okay|yes|no|done|answered|given|informed|explained|suggested|told|same as above|as above)\W*", cl):
        return True
    return False


SCRIPTS = {"Devanagari": "ऀ-ॿ", "Bengali": "ঀ-৿", "Gurmukhi": "਀-੿", "Gujarati": "઀-૿",
           "Odia": "଀-୿", "Tamil": "஀-௿", "Telugu": "ఀ-౿", "Kannada": "ಀ-೿",
           "Malayalam": "ഀ-ൿ", "Urdu": "؀-ۿ", "Latin": "A-Za-z"}
SCRIPT_RE = {k: re.compile(f"[{v}]") for k, v in SCRIPTS.items()}


def script_of(t: str) -> str:
    counts = {k: len(r.findall(t)) for k, r in SCRIPT_RE.items()}
    k = max(counts, key=counts.get)
    return k if counts[k] else "Other"


t = time.time()
ua = pd.Series(df.KccAns.unique())
ua_clean = ua.map(clean_a)
nonans = pd.Series([is_non_answer(r, c) for r, c in zip(ua, ua_clean)])
amap = dict(zip(ua, ua_clean))
nmap = dict(zip(ua, nonans))
df["a_clean"] = df.KccAns.map(amap)
bad_a = df.KccAns.map(nmap) | (df.a_clean.str.len() < 12)
stats["dropped"]["non_answer"] = int(bad_a.sum())
df = df[~bad_a].reset_index(drop=True)
df["a_key"] = df.a_clean.map(norm_key)
log(f"answers cleaned ({time.time() - t:.0f}s)", unique_raw_answers=len(ua), rows_after_cleaning=len(df))

# ------------------------------------------------------------------ hold out test questions (by question key)
rng = np.random.default_rng(42)
keys = df.q_key.unique()
test_keys = set(rng.choice(keys, size=min(3000, len(keys) // 100), replace=False))
is_test = df.q_key.isin(test_keys)
test = (df[is_test].groupby("q_key")
        .agg(text=("QueryText", "first"), text_clean=("q_clean", "first"), n_calls=("q_key", "size"),
             crop=("Crop", lambda s: s.mode().iat[0] if len(s.mode()) else ""),
             qtype=("QueryType", lambda s: s.mode().iat[0] if len(s.mode()) else ""),
             state=("StateName", "first"), answer_keys=("a_key", lambda s: sorted(set(s))),
             answers=("a_clean", lambda s: list(dict.fromkeys(s))[:5]))
        .reset_index())
test.to_parquet(OUT / "test.parquet")
df = df[~is_test].reset_index(drop=True)
log("held out test questions", test_questions=len(test), test_calls=int(is_test.sum()))

# ------------------------------------------------------------------ unique answers
t = time.time()
ag = df.groupby("a_key", sort=False)
answers = ag.agg(text_clean=("a_clean", lambda s: s.value_counts().index[0]),
                 text=("KccAns", lambda s: s.value_counts().index[0]),
                 n_calls=("a_key", "size"), n_questions=("q_key", "nunique")).reset_index()
answers["aid"] = np.arange(len(answers), dtype=np.int32)
answers["script"] = answers.text_clean.map(script_of)
answers["is_referral"] = answers.text_clean.str.contains(REFERRAL) & (answers.text_clean.str.len() < 200)
answers["is_generic"] = answers.n_questions >= 50
answers["has_url"] = answers.text_clean.str.contains(URL)
log(f"unique answers ({time.time() - t:.0f}s)", unique_answers=len(answers),
    answers_generic=int(answers.is_generic.sum()), answers_referral=int(answers.is_referral.sum()),
    answer_scripts=answers.script.value_counts().to_dict())

# ------------------------------------------------------------------ unique questions
t = time.time()
df["aid"] = df.a_key.map(dict(zip(answers.a_key, answers.aid))).astype(np.int32)


def mode(s):
    m = s[s != ""].value_counts()
    return m.index[0] if len(m) else ""


qg = df.groupby("q_key", sort=False)
questions = qg.agg(text_clean=("q_clean", lambda s: s.value_counts().index[0]),
                   text=("QueryText", lambda s: s.value_counts().index[0]),
                   n_calls=("q_key", "size"), crop=("Crop", mode), qtype=("QueryType", mode),
                   category=("Category", mode), sector=("Sector", mode),
                   n_states=("StateName", "nunique"), first_year=("_Year", "min"), last_year=("_Year", "max")).reset_index()
questions["qid"] = np.arange(len(questions), dtype=np.int32)
df["qid"] = df.q_key.map(dict(zip(questions.q_key, questions.qid))).astype(np.int32)
# answers per question, most frequent first (aid, calls)
qa = df.groupby(["qid", "aid"]).size().rename("n").reset_index().sort_values(["qid", "n"], ascending=[True, False])
lists = qa.groupby("qid").agg(aids=("aid", list), aid_calls=("n", list))
questions = questions.join(lists, on="qid")
questions["n_answers"] = questions.aids.map(len)
questions["top_aid"] = questions.aids.map(lambda x: x[0]).astype(np.int32)
log(f"unique questions ({time.time() - t:.0f}s)", unique_questions=len(questions), unique_qa_pairs=len(qa))

# ------------------------------------------------------------------ calls table (metadata for ranking)
calls = df[["qid", "aid", "StateName", "DistrictName", "BlockName", "_Year", "_Month", "Crop", "QueryType", "Season", "CreatedOn"]]
calls = calls.rename(columns={"StateName": "state", "DistrictName": "district", "BlockName": "block", "_Year": "year",
                              "_Month": "month", "Crop": "crop", "QueryType": "qtype", "Season": "season", "CreatedOn": "created_on"})
calls.to_parquet(OUT / "calls.parquet")
answers.drop(columns=["a_key"]).to_parquet(OUT / "answers.parquet")
questions.drop(columns=["q_key"]).to_parquet(OUT / "questions.parquet")

# examples for a human check
ex = questions.sample(min(40, len(questions)), random_state=1)
amain = answers.set_index("aid")
stats["examples"] = [{"q_raw": r.text, "q_clean": r.text_clean, "n_calls": int(r.n_calls), "crop": r.crop, "qtype": r.qtype,
                      "a_raw": amain.text[r.top_aid][:300], "a_clean": amain.text_clean[r.top_aid][:300]} for r in ex.itertuples()]
log("saved", calls_rows=len(calls))
json.dump(stats, open(OUT / "clean_stats.json", "w"), ensure_ascii=False, indent=1, default=int)
print("DONE", flush=True)
