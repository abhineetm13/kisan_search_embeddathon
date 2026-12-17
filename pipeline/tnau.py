"""Crop context for the TNAU Crop Production Guide PDF (no model, no word list).

The PDF's table of contents does not name every crop chapter, but each chapter starts with its title in large type
(font size >= 14, e.g. "(i) SORGHUM (Sorghum bicolor)"). chapter_by_page() carries the latest such title forward,
so every passage can be titled with its crop ("Sorghum") instead of a generic heading ("Crop Management").
fix_titles.py-style use: python tnau.py PDF REFS_PARQUET   (re-titles TNAU rows in place, same rows / order)
"""
import re
import sys


def chapter_title(page, min_size=14):
    spans = [s["text"].strip() for bl in page.get_text("dict")["blocks"] for line in bl.get("lines", [])
             for s in line["spans"] if s["size"] >= min_size and s["text"].strip() and not s["text"].strip().isdigit()]
    t = " ".join(spans).replace("•", " ")
    t = re.sub(r"\([^)]*\)?", " ", t)                      # numbering like (i) and scientific names
    t = re.sub(r"^[\dIVXivx.\s]+", "", t)                  # leading chapter numbers
    t = re.sub(r"\s+", " ", t).strip(" ():;-")
    return t.title() if len(t) >= 3 else None


def chapter_by_page(doc, first=12):
    """{1-based page number: crop / chapter title in force on that page}."""
    out, cur = {}, ""
    for i in range(first, len(doc)):
        cur = chapter_title(doc[i]) or cur
        out[i + 1] = cur
    return out


if __name__ == "__main__":
    import pandas as pd
    import pymupdf
    pdf, path = sys.argv[1], sys.argv[2]
    ch = chapter_by_page(pymupdf.open(pdf))
    df = pd.read_parquet(path)
    m = df.source.str.startswith("TNAU").to_numpy()
    df.loc[m, "doc_title"] = [ch.get(int(p), t) or t for p, t in zip(df.page[m], df.doc_title[m])]
    df.loc[m, "text_embed"] = (df.doc_title[m] + ". " + df.section[m].where(df.section[m] != df.doc_title[m], "") + "\n" + df.text[m])
    df.to_parquet(path)
    print(df[m].doc_title.value_counts().head(15).to_string())
    print(df[m].text_embed.head(3).str[:160].tolist())
