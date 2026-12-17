"""Unlabelled calibration queries for per-script confidence floors (no model calls).
  latin      : held-out KCC test questions (test.parquet; the 40+30 eval queries are taken from them but only their
               score distribution is used, no labels)
  devanagari : DigiGreen Agri STT Hindi transcripts NOT in the evaluation sample
  telugu     : DigiGreen Agri STT Telugu transcripts NOT in the evaluation sample
Usage: python calib_prep.py DEMO_DIR STT_DIR [N=600]   -> DEMO_DIR/cls/calib_queries.jsonl (then embed with --query)
"""
import re, sys
from pathlib import Path

import pandas as pd

D, S = Path(sys.argv[1]), Path(sys.argv[2])
N = int(sys.argv[3]) if len(sys.argv) > 3 else 600
used = set(pd.read_json(D / "native" / "stt_queries.jsonl", lines=True)["query"])
WEATHER = re.compile(r"मौसम|बारिश|वर्षा|बरसात|తుఫాను|వర్షం|వర్షాలు|వాతావరణం|ఎండ")
rows = []
for script, f in (("devanagari", "Agri_Benchmark_Hindi.csv"), ("telugu", "Agri_Benchmark_Telugu.csv")):
    t = pd.read_csv(S / f).reference.astype(str).str.strip()
    nw = t.str.split().str.len()
    t = t[(nw >= 4) & (nw <= 25) & ~t.str.contains(WEATHER) & ~t.str.contains(r"[A-Za-z]{4,}") & ~t.isin(used)].drop_duplicates()
    rows += [dict(script=script, text=x) for x in t.sample(N, random_state=21)]
T = pd.read_parquet(D / "test.parquet", columns=["text_clean"])
rows += [dict(script="latin", text=x) for x in T.text_clean.sample(N, random_state=21)]
pd.DataFrame(rows).to_json(D / "cls" / "calib_queries.jsonl", orient="records", lines=True, force_ascii=False)
print(pd.DataFrame(rows).script.value_counts().to_dict())
