"""Reduce the cleaned KCC data to a demo-sized candidate pool, before any embedding.

Keeps questions asked at least twice whose main answer is in Hindi (Devanagari) or Latin script, drops referral-only
answers outside scheme questions, and takes the most-asked N (default 40,000). The pool is then embedded and its
near-duplicates merged (dedup_questions.py).

Usage: python pipeline/prepare/make_pool.py INDEX_DIR OUT_DIR [N]
"""
import sys
from pathlib import Path

import pandas as pd

D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
N = int(sys.argv[3]) if len(sys.argv) > 3 else 40000
OUT.mkdir(parents=True, exist_ok=True)

q = pd.read_parquet(D / "questions.parquet")
a = pd.read_parquet(D / "answers.parquet", columns=["aid", "text_clean", "script", "is_referral", "is_generic"]).set_index("aid")
q["a_text"] = q.top_aid.map(a.text_clean)
q["a_script"] = q.top_aid.map(a.script)
q["a_referral"] = q.top_aid.map(a.is_referral)
q["a_generic"] = q.top_aid.map(a.is_generic)
ok = (q.n_calls >= 2) & q.a_script.isin(["Devanagari", "Latin"]) & (q.a_text.str.len() >= 25)
ok &= ~(q.a_referral & (q.qtype != "Government Schemes"))
pool = q[ok].sort_values("n_calls", ascending=False).head(N).reset_index(drop=True)
pool.insert(0, "pid", range(len(pool)))
pool.to_parquet(OUT / "pool.parquet")

t = pd.read_parquet(D / "test.parquet")
t.insert(0, "tid", range(len(t)))
t.to_parquet(OUT / "test.parquet")

print("eligible", int(ok.sum()), "of", len(q), "| pool", len(pool),
      "| calls covered", int(pool.n_calls.sum()), f"({100 * pool.n_calls.sum() / q.n_calls.sum():.1f}% of all calls)")
print("min calls in pool", int(pool.n_calls.min()), "| answer script", pool.a_script.value_counts().to_dict())
print("query types", pool.qtype.value_counts().head(10).to_dict())
print("crops", pool.crop.value_counts().head(12).to_dict())
