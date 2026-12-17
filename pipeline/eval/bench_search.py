"""Exact vs FAISS (HNSW, float16) at full / truncated dimensions: latency, memory, index size and agreement with
exact full-dimension search (top-5 KCC results, reference panel, predicted crop / group). No model calls.
Usage: python bench_search.py DEMO_DIR PARQUET EMB [PARQUET EMB ...]
"""
import resource, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from search import Index, Weights  # noqa: E402

D = Path(sys.argv[1]); pairs = list(zip(sys.argv[2::2], sys.argv[3::2]))
Q = np.load(D / "native" / "emb_native.npy").astype(np.float32)
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
ref, rows = None, []
for backend, dim in (("exact", None), ("faiss", None), ("faiss", 1024), ("faiss", 512)):
    t0 = time.time(); m0 = rss()
    idx = Index(D, pairs, backend=backend, dim=dim)
    t_load = time.time() - t0
    out, lat = [], []
    for q in Q:
        t = time.perf_counter()
        (ki, ks), refs, info = idx.candidates(q, None, Weights(0.05, 0.03), "multi")
        lat.append(time.perf_counter() - t)
        top5 = set(ki[np.argsort(-ks)[:5]].tolist())
        panel = set(int(i) for ids, sc in refs.values() for i in ids[np.argsort(-sc)[:2]])
        out.append((top5, panel, info["crop"], info["group"]))
    if ref is None:
        ref = out
    tag = f"{backend}/{dim or 2048}"
    size = sum(f.stat().st_size for f in (D / "faiss").glob(f"*_{dim or 'full'}*.index")) / 2**20 if backend == "faiss" else np.nan
    rows.append(dict(config=tag, load_s=round(t_load, 1), peak_rss_mb_growth=round(rss() - m0), index_mb=round(size, 1),
                     ms_p50=round(1000 * np.median(lat), 2), ms_p95=round(1000 * np.quantile(lat, 0.95), 2),
                     kcc_top5_overlap=round(np.mean([len(a[0] & b[0]) / 5 for a, b in zip(out, ref)]), 3),
                     panel_overlap=round(np.mean([len(a[1] & b[1]) / max(len(b[1]), 1) for a, b in zip(out, ref)]), 3),
                     crop_same=round(np.mean([a[2] == b[2] for a, b in zip(out, ref)]), 3),
                     group_same=round(np.mean([a[3] == b[3] for a, b in zip(out, ref)]), 3)))
    print(rows[-1], flush=True)
    del idx
print(pd.DataFrame(rows).to_string(index=False))
