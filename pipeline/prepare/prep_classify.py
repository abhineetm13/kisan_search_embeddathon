"""Write the texts needed to evaluate group / crop classification (no model here).

  cls/protos_group.jsonl  group prototype texts (description + example phrases) from taxonomy.json
  cls/protos_crop.jsonl   crop prototype texts (names in several scripts)
  cls/probe_weather.jsonl 100 real KCC weather questions (outside the 10 groups: should come out unassigned)
  cls/refs_sample.jsonl   60 reference passages (15 per language) for hand labelling

Usage: python pipeline/prepare/prep_classify.py RAW_KCC_DIR DEMO_DIR
"""
import glob, sys
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # pipeline/: shared modules
from classify import load_taxonomy  # noqa: E402

RAW, DEMO = Path(sys.argv[1]), Path(sys.argv[2])
OUT = DEMO / "cls"; OUT.mkdir(exist_ok=True)
tx, groups, q2g, crops, g_texts, c_texts = load_taxonomy()
pd.DataFrame(g_texts, columns=["cls", "text"]).to_json(OUT / "protos_group.jsonl", orient="records", lines=True, force_ascii=False)
pd.DataFrame(c_texts, columns=["cls", "text"]).to_json(OUT / "protos_crop.jsonl", orient="records", lines=True, force_ascii=False)

files = sorted(glob.glob(str(RAW / "*.parquet")))[::10]
w = ds.dataset(files).to_table(columns=["QueryText", "QueryType", "_Year"], filter=ds.field("_Year") >= 2019).to_pandas()
w = w[w.QueryType.str.contains("(?i)weather", na=False)]
w["text"] = w.QueryText.str.strip()
w = w[w.text.str.len().between(12, 200)].drop_duplicates("text").sample(100, random_state=0)
w[["text"]].to_json(OUT / "probe_weather.jsonl", orient="records", lines=True, force_ascii=False)

refs = pd.concat([pd.read_parquet(DEMO / "refs_chunks.parquet"), pd.read_parquet(DEMO / "refs_chunks_mrte.parquet")],
                 ignore_index=True)
refs["gcid"] = range(len(refs))
s = refs.groupby("lang").sample(15, random_state=5)
s[["gcid", "lang", "source", "doc_title", "section", "text"]].to_json(OUT / "refs_sample.jsonl", orient="records", lines=True, force_ascii=False)
print("group protos", len(g_texts), "| crop protos", len(c_texts), "| weather probe", len(w), "| refs sample", len(s))
print(w.text.head(8).tolist())
