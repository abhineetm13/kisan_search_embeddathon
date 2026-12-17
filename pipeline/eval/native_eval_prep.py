"""Select native-script evaluation queries (no model calls).

  Set A  real farmer questions: DigiGreen Agri STT benchmark transcripts (CC-BY 4.0), Hindi and Telugu; weather /
         greetings / very short or long utterances dropped; N per language   -> native/stt_queries.jsonl
  Set B  the 40 held-out English KCC eval queries (known answers), to be machine-translated to hi / mr / te
                                                                               -> native/kcc_en_src.jsonl
Usage: python pipeline/eval/native_eval_prep.py DEMO_DIR STT_DIR [N=100]
"""
import re, sys
from pathlib import Path

import pandas as pd

D, S = Path(sys.argv[1]), Path(sys.argv[2])
N = int(sys.argv[3]) if len(sys.argv) > 3 else 100
O = D / "native"; O.mkdir(exist_ok=True)
WEATHER = re.compile(r"मौसम|बारिश|वर्षा|बरसात|తుఫాను|వర్షం|వర్షాలు|వాతావరణం|ఎండ")
rows = []
for lang, f in (("hi", "Agri_Benchmark_Hindi.csv"), ("te", "Agri_Benchmark_Telugu.csv")):
    d = pd.read_csv(S / f)
    t = d.reference.astype(str).str.strip()
    nw = t.str.split().str.len()
    keep = (nw >= 4) & (nw <= 25) & ~t.str.contains(WEATHER) & ~t.str.contains(r"[A-Za-z]{4,}")
    d = d[keep].assign(query=t[keep]).drop_duplicates("query").sample(N, random_state=7)
    rows += [dict(qid=f"stt_{lang}_{i}", lang=lang, query=q, source=fn) for i, (q, fn) in enumerate(zip(d["query"], d.Filename))]
    print(lang, "kept", int(keep.sum()), "of", len(t))
pd.DataFrame(rows).to_json(O / "stt_queries.jsonl", orient="records", lines=True, force_ascii=False)
ev = pd.read_json(D / "eval_queries.jsonl", lines=True)
ev[ev.kind == "kcc_en"].to_json(O / "kcc_en_src.jsonl", orient="records", lines=True, force_ascii=False)
print("set A", len(rows), "| set B source", int((ev.kind == "kcc_en").sum()))
