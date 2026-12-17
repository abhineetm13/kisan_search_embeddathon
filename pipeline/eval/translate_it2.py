"""EVALUATION DATA ONLY (not part of the product): machine-translate query texts with AI4Bharat IndicTrans2.
The product itself uses no model other than Param 2 Embedding; this script only builds native-script / English
versions of evaluation queries.

Usage (GPU node, offline, venv with transformers 4.x):
  python pipeline/eval/translate_it2.py IN_JSONL TEXT_COL SRC_LANG TGT_LANG[,TGT_LANG...] OUT_JSONL
  languages: en hi mr te   -> adds columns  <TEXT_COL>_<tgt>
"""
import os, sys

import pandas as pd
import torch
from IndicTransToolkit.processor import IndicProcessor
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

os.environ.setdefault("HF_HUB_OFFLINE", "1")
CODE = {"en": "eng_Latn", "hi": "hin_Deva", "mr": "mar_Deva", "te": "tel_Telu"}
src_path, col, src, tgts, out_path = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(","), sys.argv[5]
df = pd.read_json(src_path, lines=True)
name = "ai4bharat/indictrans2-en-indic-1B" if src == "en" else "ai4bharat/indictrans2-indic-en-1B"
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
model = AutoModelForSeq2SeqLM.from_pretrained(name, trust_remote_code=True, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
ip = IndicProcessor(inference=True)


def translate(sents, s, t, bs=32):
    out = []
    for i in range(0, len(sents), bs):
        batch = ip.preprocess_batch(sents[i:i + bs], src_lang=CODE[s], tgt_lang=CODE[t])
        enc = tok(batch, truncation=True, padding="longest", return_tensors="pt", return_attention_mask=True).to(dev)
        with torch.no_grad():
            gen = model.generate(**enc, use_cache=True, min_length=0, max_length=256, num_beams=5, num_return_sequences=1)
        with tok.as_target_tokenizer():
            dec = tok.batch_decode(gen.detach().cpu().tolist(), skip_special_tokens=True, clean_up_tokenization_spaces=True)
        out += ip.postprocess_batch(dec, lang=CODE[t])
        print(f"  {s}->{t} {min(i + bs, len(sents))}/{len(sents)}", flush=True)
    return out


for t in tgts:
    if src != "en" and t != "en":
        raise SystemExit("indic-en model: target must be en")
    df[f"{col}_{t}"] = translate(df[col].astype(str).tolist(), src, t)
df.to_json(out_path, orient="records", lines=True, force_ascii=False)
print("wrote", out_path, len(df))
print(df.head(5).to_string()[:1500])
