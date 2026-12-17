"""Embed texts with Param 2 Embedding through the competition API (the only model the product uses).

Model calls made here (list these in the README):
  POST {API_URL}  {"model": "param2-embedding", "input": [...]}                                  documents (no instruction)
  POST {API_URL}  {"model": "param2-embedding", "input": [...], "instruction": INSTRUCTION}     queries

Resumable: finished batches are cached in OUT.parts/, so a rerun only sends what is missing.
Usage: python pipeline/embed/embed_api.py IN_PARQUET_OR_JSONL TEXT_COLUMN OUT_NPY [--query] [--instruction TEXT]
Key: $PARAM_API_KEY, or the file named by $PARAM_KEY_FILE (default ./bharatgen_param2_embed); never printed.
"""
import json, os, sys, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # pipeline/: shared modules
from apikey import load_key  # noqa: E402

API_URL = os.environ.get("PARAM_API_URL", "https://api-3cf4b59f.bharatgen.com/v1/embeddings")
MODEL = "param2-embedding"
INSTRUCTION = "Retrieve text based on user query."
BATCH, WORKERS = 64, 8

src, col, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
is_query = "--query" in sys.argv
instruction = sys.argv[sys.argv.index("--instruction") + 1] if "--instruction" in sys.argv else (INSTRUCTION if is_query else None)
KEY = load_key()

df = pd.read_json(src, lines=True) if src.suffix == ".jsonl" else pd.read_parquet(src)
texts = df[col].fillna("").astype(str).tolist()
parts = Path(str(out) + ".parts"); parts.mkdir(parents=True, exist_ok=True)
import hashlib


def bkey(batch):
    """Cache key = hash of the batch's texts (and instruction), so changed inputs are never paired with old vectors."""
    return hashlib.sha1(json.dumps([instruction, batch], ensure_ascii=False).encode()).hexdigest()[:16]


batches = [(i, texts[i:i + BATCH]) for i in range(0, len(texts), BATCH)]
todo = [(i, b) for i, b in batches if not (parts / f"{bkey(b)}.npy").exists()]
print(f"{len(texts)} texts, {len(batches)} batches, {len(todo)} to send, instruction={instruction!r}", flush=True)

usage = {"tokens": 0, "cost": 0.0}


def send(i, batch):
    body = {"model": MODEL, "input": batch}
    if instruction:
        body["instruction"] = instruction
    req = urllib.request.Request(API_URL, data=json.dumps(body).encode(), method="POST",
                                 headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json",
                                          "User-Agent": "kisan-search/0.1"})
    for attempt in range(6):
        try:
            d = json.loads(urllib.request.urlopen(req, timeout=300).read())
            E = np.array([r["embedding"] for r in sorted(d["data"], key=lambda r: r["index"])], dtype=np.float32)
            assert len(E) == len(batch)
            np.save(parts / f"{bkey(batch)}.npy", E.astype(np.float16))
            u = d.get("usage") or {}
            return u.get("total_tokens", 0), u.get("cost") or 0.0
        except urllib.error.HTTPError as e:
            msg = f"HTTP {e.code}"
            wait = 5 * 2 ** attempt if e.code in (408, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524) else None
            if wait is None:
                raise RuntimeError(f"batch {i}: {msg} {e.read()[:200]!r}")
        except Exception as e:
            msg, wait = repr(e)[:120], 5 * 2 ** attempt
        print(f"  batch {i}: {msg}, retry in {wait}s", flush=True)
        time.sleep(wait)
    raise RuntimeError(f"batch {i} failed after retries")


t0, done = time.time(), 0
with ThreadPoolExecutor(WORKERS) as ex:
    futs = {ex.submit(send, i, b): (i, b) for i, b in todo}
    for f in as_completed(futs):
        tok, cost = f.result()
        usage["tokens"] += tok; usage["cost"] += cost
        done += len(futs[f][1])
        if done % (BATCH * 20) < BATCH:
            print(f"  {done}/{sum(len(b) for _, b in todo)}  {done / (time.time() - t0):.0f}/s  tokens {usage['tokens']}  cost {usage['cost']:.2f}", flush=True)

E = np.concatenate([np.load(parts / f"{bkey(b)}.npy") for _, b in batches]).astype(np.float32)
E /= np.linalg.norm(E, axis=1, keepdims=True)
np.save(out, E.astype(np.float16))
print(f"saved {out} {E.shape}; this run: tokens {usage['tokens']}, cost {usage['cost']:.2f}, {time.time() - t0:.0f}s", flush=True)
