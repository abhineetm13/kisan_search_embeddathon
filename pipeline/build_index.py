"""Embed cleaned KCC questions and answers with Param2-Embedding-1.4B (the only model in the product).

Documents are embedded without an instruction, as the model card specifies.
Vectors are truncated to DIM (default 1024) and re-normalised (the card reports almost no loss at 1024), stored as float16.

Usage (one shard of a job array): python build_index.py INDEX_DIR SHARD N_SHARDS [--dim 1024]
Then: python build_index.py INDEX_DIR --merge N_SHARDS
"""
import sys, time
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(sys.argv[1])
DIM = int(sys.argv[sys.argv.index("--dim") + 1]) if "--dim" in sys.argv else 1024
MODEL = "bharatgenai/Param2-Embedding-1.4B"

if sys.argv[2] == "--merge":
    n = int(sys.argv[3])
    for kind in ("q", "a"):
        parts = [np.load(D / f"emb_{kind}.{i}.npy") for i in range(n)]
        idx = np.concatenate([np.load(D / f"emb_{kind}.{i}.ids.npy") for i in range(n)])
        E = np.concatenate(parts)
        out = np.empty_like(E)
        out[idx] = E                       # rows in qid / aid order
        assert len(idx) == len(set(idx.tolist())) == len(E)
        np.save(D / f"emb_{kind}.npy", out)
        print(kind, out.shape, out.dtype)
    sys.exit(0)

import torch
from transformers import AutoModel, AutoTokenizer

shard, nshard = int(sys.argv[2]), int(sys.argv[3])
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
model = AutoModel.from_pretrained(MODEL, trust_remote_code=True, dtype=torch.bfloat16).to("cuda").eval()


def embed(texts, max_length, chunk=20000):
    out = []
    t0 = time.time()
    for s in range(0, len(texts), chunk):
        e = model.encode(texts[s:s + chunk], tok, instruction=None, batch_size=128, max_length=max_length, dimensions=DIM)
        out.append(e.numpy().astype(np.float16))
        done = s + len(texts[s:s + chunk])
        print(f"  {done}/{len(texts)}  {done / (time.time() - t0):.0f}/s", flush=True)
    return np.concatenate(out) if out else np.zeros((0, DIM), np.float16)


for kind, file, idcol, maxlen in (("q", "questions.parquet", "qid", 128), ("a", "answers.parquet", "aid", 512)):
    tab = pd.read_parquet(D / file, columns=[idcol, "text_clean"])
    part = tab.iloc[shard::nshard]
    print(kind, "shard", shard, "rows", len(part), flush=True)
    E = embed(part.text_clean.tolist(), maxlen)
    np.save(D / f"emb_{kind}.{shard}.npy", E)
    np.save(D / f"emb_{kind}.{shard}.ids.npy", part[idcol].to_numpy(np.int64))
print("DONE", flush=True)
