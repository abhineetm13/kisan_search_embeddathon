"""Split authoritative reference documents into passages for the "Generic information" panel.

Sources:
  Vikaspedia (MeitY / C-DAC), agriculture section, English and Hindi: pages saved by vk_crawl.py as JSONL.
  TNAU & Directorate of Agriculture, Tamil Nadu: Crop Production Guide - Agriculture (2020), PDF.
Passages follow the documents' own headings and are kept to about MAX_CHARS characters.
No model is used here.

Usage: python pipeline/prepare/chunk_refs.py REFS_RAW_DIR OUT_PARQUET
"""
import html, json, re, sys
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

RAW, OUT = Path(sys.argv[1]), Path(sys.argv[2])
LANGS = sys.argv[sys.argv.index("--langs") + 1].split(",") if "--langs" in sys.argv else ["en", "hi"]
WITH_TNAU = "--no-tnau" not in sys.argv
MAX_CHARS, MIN_CHARS = 1100, 200

# Sections relevant to crop farmers. Left out: livestock, fisheries, poultry, forestry, directories, ICT, enterprises.
KEEP = {
    "en": {"crop-production", "best-practices", "agri-inputs", "agri-insurance", "agri-credit", "national-schemes-for-farmers",
           "state-specific-schemes-for-farmers", "policies-and-schemes", "post-harvest-technologies"},
    "hi": {"crop-production", "best-practices", "किसानों-के-लिए-राज्य-विशेष-योजनाएं", "कृषि-आगत", "फसलोपरांत-तकनीकियां",
           "किसानों-के-लिए-राष्ट्रीय-योजनाएं", "credit-and-insurance", "policies-and-schemes"},
    # Marathi and Telugu were crawled with only the crop-related sections (vk_crawl.py --sections), so keep all of them
    "mr": None,
    "te": None,
}


def decode_slug(s):
    """Some Hindi slugs are stored as hex code points (e.g. '915943937' -> 'कृष')."""
    if re.fullmatch(r"[0-9a-f-]+", s) and len(s) > 6:
        try:
            return "-".join("".join(chr(int(w[i:i + 3], 16)) for i in range(0, len(w), 3)) for w in s.split("-"))
        except ValueError:
            return s
    return s


def split_long(text, limit=MAX_CHARS):
    """Split on paragraph, then sentence boundaries (English '.', Hindi '।'), never mid-sentence unless unavoidable."""
    if len(text) <= limit:
        return [text]
    parts, buf = [], ""
    for unit in re.split(r"(?<=[.।!?])\s+|\n+", text):
        unit = unit.strip()
        if not unit:
            continue
        if len(buf) + len(unit) + 1 > limit and buf:
            parts.append(buf)
            buf = ""
        while len(unit) > limit:                      # one enormous sentence / table row run
            parts.append(unit[:limit]); unit = unit[limit:]
        buf = f"{buf} {unit}".strip()
    if buf:
        parts.append(buf)
    return parts


def pack(sections):
    """sections: list of (heading, body). Merge small neighbours under the same heading path, split big ones."""
    out, cur_h, cur = [], None, ""
    for h, body in sections:
        body = re.sub(r"[ \t ]+", " ", body).strip()
        if not body:
            continue
        if cur and (len(cur) + len(body) + 1 <= MAX_CHARS) and (h == cur_h or len(cur) < MIN_CHARS):
            cur = f"{cur}\n{body}"
            cur_h = cur_h or h
            continue
        if cur:
            out.extend((cur_h, p) for p in split_long(cur))
        cur_h, cur = h, body
    if cur:
        out.extend((cur_h, p) for p in split_long(cur))
    return out


rows = []


def fmt_date(v):
    """Vikaspedia gives ISO strings or epoch milliseconds."""
    if isinstance(v, (int, float)):
        return pd.to_datetime(v, unit="ms" if v > 1e11 else "s").strftime("%Y-%m-%d")
    return (v or "")[:10]

# ---------------------------------------------------------------- Vikaspedia
for lang in LANGS:
    f = RAW / f"vk_{lang}.jsonl"
    seen_ids = set()
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        pc = r["ssrPageContent"]
        parts = r["path"].split("/")
        section = decode_slug(parts[2]) if len(parts) > 3 else ""
        if (KEEP[lang] is not None and section not in KEEP[lang]) or pc.get("id") in seen_ids:
            continue
        seen_ids.add(pc.get("id"))
        soup = BeautifulSoup(pc.get("content") or "", "html.parser")
        for t in soup(["script", "style", "img", "iframe"]):
            t.decompose()
        secs, head = [], ""
        for el in soup.find_all(["h1", "h2", "h3", "h4", "h5", "p", "li", "tr"]):
            if el.find_parent(["li", "tr"]) and el.name in ("p", "li"):
                continue                                  # avoid double counting nested blocks
            txt = el.get_text(" ", strip=True)
            if not txt:
                continue
            if el.name in ("h1", "h2", "h3", "h4", "h5"):
                head = txt
            elif el.name == "tr":
                secs.append((head, " | ".join(c.get_text(" ", strip=True) for c in el.find_all(["td", "th"]))))
            else:
                secs.append((head, ("• " if el.name == "li" else "") + txt))
        title = html.unescape(pc.get("title") or "")
        crumbs = " > ".join(b["title"] for b in (r.get("ssrBreadcrumbs") or [])[1:-1])
        for i, (h, body) in enumerate(pack(secs)):
            rows.append(dict(source="Vikaspedia", lang=lang, doc_title=title, section=h or "", breadcrumb=crumbs, text=body,
                             url=r.get("ssrCanonicalUrl") or f"https://agriculture.vikaspedia.in/viewcontent{r['path']}?lgn={lang}",
                             updated=fmt_date(pc.get("updated_at") or pc.get("created_at")),
                             auto_translated=bool(pc.get("isAutoGenerated")), page=None, doc_id=f"vk-{pc.get('id')}", part=i))
print("vikaspedia passages", len(rows), flush=True)

if WITH_TNAU:
    # ---------------------------------------------------------------- TNAU Crop Production Guide (agriculture, 2020)
    import pymupdf

    pdf = RAW / "tnau_agriculture.pdf"
    doc = pymupdf.open(pdf)
    toc = [(lvl, re.sub(r"\s+", " ", t).strip(), p - 1) for lvl, t, p in doc.get_toc() if p >= 13]
    # heading path per TOC entry: level 3 is the crop chapter, level 4+ the topic
    def page_text(i):
        t = doc[i].get_text()
        t = re.sub(r"(?m)^\s*\d{1,3}\s*$", "", t)               # page numbers
        t = re.sub(r"(?m)^\s*•\s*\n", "• ", t)                   # bullets on their own line
        t = re.sub(r"[ \t]+", " ", t)
        return t

    pages = {i: page_text(i) for i in range(12, len(doc))}
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # pipeline/tnau.py
    from tnau import chapter_by_page
    crop_ctx = chapter_by_page(doc)                             # crop / chapter title (large type) in force per page
    entries_by_page = {}
    for lvl, t, p in toc:
        entries_by_page.setdefault(p, []).append((lvl, t))
    chapter, topic = "", ""
    tn_secs = []
    for i in sorted(pages):
        text = pages[i]
        cuts = []
        for lvl, t in entries_by_page.get(i, []):
            m = re.search(re.escape(t[:40]).replace(r"\ ", r"\s+"), text, re.I)
            if m:
                cuts.append((m.start(), lvl, t))
        cuts.sort()
        pos = 0
        for start, lvl, t in cuts + [(len(text), None, None)]:
            body = text[pos:start].strip()
            if body:
                tn_secs.append((f"{chapter} — {topic}".strip(" —"), body, i + 1))
            if lvl is not None:
                if lvl <= 3:
                    chapter, topic = t.title() if t.isupper() else t, ""
                else:
                    topic = t
                pos = start + len(t)
            else:
                pos = start
    # pack per heading, remembering the first page of each passage
    packed, cur = [], None
    for h, body, pg in tn_secs:
        body = re.sub(r"\s*\n\s*", " ", body).strip()
        if cur and cur[0] == h and len(cur[1]) + len(body) < MAX_CHARS:
            cur[1] += " " + body
        else:
            if cur:
                packed.append(cur)
            cur = [h, body, pg]
    if cur:
        packed.append(cur)
    n0 = len(rows)
    for h, body, pg in packed:
        for j, part in enumerate(split_long(body)):
            if len(re.sub(r"\W", "", part)) < 60:
                continue
            chapter_name = crop_ctx.get(pg) or h.split(" — ")[0]   # e.g. "Sorghum" instead of "Crop Management"
            rows.append(dict(source="TNAU Crop Production Guide 2020", lang="en", doc_title=chapter_name, section=h, breadcrumb="",
                             text=part, url=f"https://agritech.tnau.ac.in/pdf/AGRICULTURE.pdf#page={pg}", updated="2020",
                             auto_translated=False, page=pg, doc_id=f"tnau-agri-p{pg}", part=j))
    print("tnau passages", len(rows) - n0, flush=True)


df = pd.DataFrame(rows)
df = df[df.text.str.len() >= 80].drop_duplicates(["lang", "text"]).reset_index(drop=True)
# text that gets embedded: document title and heading give the passage its context
df["text_embed"] = (df.doc_title + ". " + df.section.where(df.section != df.doc_title, "") + "\n" + df.text).str.replace(r"\.\s*\.\s*\n", ".\n", regex=True)
df.insert(0, "cid", range(len(df)))
df.to_parquet(OUT)
print(df.groupby(["source", "lang"]).size().to_string())
print("chars per passage", df.text.str.len().describe().round(0).to_dict())
for r in df.sample(6, random_state=0).itertuples():
    print("\n---", r.source, r.lang, "|", r.doc_title[:60], "|", r.section[:60], "\n", r.text[:300])
