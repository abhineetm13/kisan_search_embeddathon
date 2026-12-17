"""Kisan Search demo server (standard library only).

Model calls (the only AI model used by the product):
  one POST per new query to the competition Param 2 Embedding API:
    {"model": "param2-embedding", "input": [query], "instruction": "Retrieve text based on user query."}
  The same query vector is used for retrieval and for topic-group / crop classification. Repeated queries are served
  from an in-memory cache. Everything else (ranking, classification, language panels) is vector arithmetic in
  pipeline/search.py over vectors computed offline with the same API.

Usage: python app/server.py [--data data/demo] [--port 8000]
Key: $PARAM_API_KEY, or the file named by $PARAM_KEY_FILE (default ./bharatgen_param2_embed); see pipeline/apikey.py.
     Never printed or sent anywhere but the API.
"""
import argparse, json, os, sys, time, urllib.error, urllib.request
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
from search import Index  # noqa: E402
from apikey import load_key  # noqa: E402

API_URL = os.environ.get("PARAM_API_URL", "https://api-3cf4b59f.bharatgen.com/v1/embeddings")
INSTRUCTION = "Retrieve text based on user query."
STATIC = Path(__file__).resolve().parent / "static"

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(ROOT / "data" / "demo"))
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--host", default="127.0.0.1")
args = ap.parse_args()
KEY = load_key()

D = Path(args.data)
t0 = time.time()
idx = Index(D, [(D / "refs_chunks.parquet", D / "emb_refs.npy"), (D / "refs_chunks_mrte.parquet", D / "emb_refs_mrte.npy")])
TAX = json.load(open(ROOT / "pipeline" / "taxonomy.json", encoding="utf-8"))
GROUP_NAMES = {g["id"]: dict(en=g["name"], hi=g.get("name_hi", g["name"])) for g in TAX["groups"]}
# options for the topic / crop selectors: id + English name + one Indic name (from taxonomy.json)
TAXONOMY = dict(topics=[dict(id=g["id"], en=g["name"], hi=g.get("name_hi", "")) for g in TAX["groups"]],
                crops=[dict(id=c["label"], names=[c["names"][j] for j in (1, 3, 4) if j < len(c["names"])]) for c in TAX["crops"]])
print(f"index loaded in {time.time() - t0:.1f}s: {len(idx.kcc)} KCC groups, {len(idx.refs)} reference passages", flush=True)


@lru_cache(maxsize=2048)
def embed_query(text: str) -> tuple:
    body = {"model": "param2-embedding", "input": [text], "instruction": INSTRUCTION}
    req = urllib.request.Request(API_URL, data=json.dumps(body).encode(), method="POST",
                                 headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json",
                                          "User-Agent": "kisan-search/0.1"})
    last = None
    for attempt in range(4):
        try:
            d = json.loads(urllib.request.urlopen(req, timeout=60).read())
            return tuple(d["data"][0]["embedding"])
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}"
            if e.code not in (408, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524):
                break
        except Exception as e:  # network errors
            last = type(e).__name__
        time.sleep(1.5 * 2 ** attempt)
    raise RuntimeError(f"embedding API unavailable ({last})")


def do_search(q, k=5, per_lang=2, selected=None):
    t = time.time()
    v = np.asarray(embed_query(q), dtype=np.float32)
    t_embed = time.time() - t
    v /= np.linalg.norm(v)
    # dev-tuned boost weights (cls/boosts.json); user-selected topics / crops replace the predicted ones
    res = idx.search(v, k=k, per_lang=per_lang, query_text=q, selected=selected)
    res["group_name"] = GROUP_NAMES.get(res["group"]) if res["group"] else None
    res["group_names"] = [GROUP_NAMES[g] for g in res["groups"] if g in GROUP_NAMES]
    res["timing_ms"] = dict(embed=round(t_embed * 1000), total=round((time.time() - t) * 1000))
    res["query"] = q
    return res


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype):
        b = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/api/search":
            p = parse_qs(u.query, keep_blank_values=True)
            q = (p.get("q") or [""])[0].strip()[:500]
            if not q:
                return self._send(400, json.dumps({"error": "empty query"}), "application/json")
            try:
                k = min(int((p.get("k") or ["5"])[0]), 20)
                per = min(int((p.get("per_lang") or ["2"])[0]), 5)
                selected = None
                if "topics" in p or "crops" in p:      # user refinement ("" = none selected)
                    split = lambda x: [t for t in (p.get(x) or [""])[0].split("|") if t]
                    selected = dict(groups=split("topics"), crops=split("crops"))
                res = do_search(q, k, per, selected)
                return self._send(200, json.dumps(res, ensure_ascii=False, default=str), "application/json; charset=utf-8")
            except Exception as e:
                return self._send(503, json.dumps({"error": str(e)}), "application/json")
        if u.path == "/api/taxonomy":
            return self._send(200, json.dumps(TAXONOMY, ensure_ascii=False), "application/json; charset=utf-8")
        if u.path == "/api/health":
            return self._send(200, json.dumps({"ok": True, "kcc": len(idx.kcc), "refs": len(idx.refs)}), "application/json")
        f = STATIC / ("index.html" if u.path in ("/", "") else u.path.lstrip("/"))
        if f.resolve().is_relative_to(STATIC) and f.is_file():
            ctype = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css"}.get(f.suffix, "application/octet-stream")
            return self._send(200, f.read_bytes(), ctype)
        self._send(404, "not found", "text/plain")

    def log_message(self, fmt, *a):
        sys.stderr.write("%s %s\n" % (self.log_date_time_string(), fmt % a))


if __name__ == "__main__":
    print(f"http://{args.host}:{args.port}", flush=True)
    ThreadingHTTPServer((args.host, args.port), H).serve_forever()
