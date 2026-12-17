"""Polite crawler for Vikaspedia's agriculture section, one language per process.
Walks folders via the page's embedded __NEXT_DATA__ (ssrContentList) and saves each document's page data as JSONL.
Usage: python pipeline/prepare/vk_crawl.py <lang> [root_path]
"""
import json, re, sys, time, urllib.parse, urllib.request, urllib.robotparser
from collections import deque

LANG = sys.argv[1]
ROOT = "/agriculture"
SECTIONS = set(sys.argv[sys.argv.index("--sections") + 1].split(",")) if "--sections" in sys.argv else None


def decode_slug(s):
    if re.fullmatch(r"[0-9a-f-]+", s) and len(s) > 6:
        try:
            return "-".join("".join(chr(int(w[i:i + 3], 16)) for i in range(0, len(w), 3)) for w in s.split("-"))
        except ValueError:
            return s
    return s
HOST = "https://agriculture.vikaspedia.in"
UA = "Mozilla/5.0 (KisanSearch research crawler; non-commercial hackathon)"
DELAY = 1.0
rp = urllib.robotparser.RobotFileParser(HOST + "/robots.txt"); rp.read()

def fetch(path):
    url = f"{HOST}/viewcontent{urllib.parse.quote(path)}?lgn={LANG}"
    if not rp.can_fetch(UA, url):
        return None
    for i in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            h = urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "ignore")
            m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', h, re.S)
            time.sleep(DELAY)
            return json.loads(m.group(1))["props"]["pageProps"] if m else None
        except Exception:
            time.sleep(5 * (i + 1))
    print("FAIL", path, flush=True)
    return None

import os
done = set()
if os.path.exists(f"vk_{LANG}.jsonl"):
    for line in open(f"vk_{LANG}.jsonl", encoding="utf-8"):
        try: done.add(json.loads(line)["path"])
        except Exception: pass
print(LANG, "resuming with", len(done), "saved docs", flush=True)
seen, q = set(), deque([ROOT])
out = open(f"vk_{LANG}.jsonl", "a", encoding="utf-8")
nd = nf = 0
while q:
    path = q.popleft()
    if path in seen:
        continue
    seen.add(path)
    p = fetch(path)
    if not p:
        continue
    if p.get("ssrPageContent"):
        rec = {k: p.get(k) for k in ("ssrPageData", "ssrPageContent", "ssrBreadcrumbs", "ssrTranslatedPages", "ssrCanonicalUrl", "ssrLang")}
        rec["path"] = path
        out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
        nd += 1
    for c in p.get("ssrContentList") or []:
        cp = c.get("context_path")
        if path == ROOT and SECTIONS is not None and c.get("context_type") != "document" \
                and decode_slug(cp.split("/")[2]) not in SECTIONS:
            continue                                   # only the chosen top-level sections (+ top-level articles)
        if cp and cp.startswith(ROOT) and cp not in seen and not (c.get("context_type") == "document" and cp in done):
            q.append(cp)
    nf += 1
    if nf % 50 == 0:
        print(LANG, "pages", nf, "docs", nd, "queue", len(q), flush=True)
print(LANG, "DONE pages", nf, "docs", nd, flush=True)
