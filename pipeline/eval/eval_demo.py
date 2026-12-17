"""Evaluate retrieval on the demo corpus with the search core (search.py). No model is called here.

Query sets (from build_eval.py, all taken from real data):
  kcc_en, kcc_roman_hi : held-out call-centre questions (no near-duplicate in the index)
      strict   R@1/5/10, MRR of the known answer (a group that gave the same answer text)
      lenient  crop@5 / qtype@5 = share of the top 5 call-centre results with the question's own crop / query type labels
  faq_hi, faq_mr, faq_te : Vikaspedia FAQ question headings in native script
      crop@5     share of the top 5 call-centre results whose crop label matches the crop named in the heading
      ref_crop@5 share of the top 5 reference passages mentioning that crop (any script), source passage excluded
      ref_samedoc@5 another passage of the FAQ's own document is in the top 5 reference passages
      ref_lang@5 share of the top 5 reference passages in the query's own language
  reference panel as shown (2 best passages per language, 8 in all): ref_crop@panel, ref_samedoc@panel;
  ref_nlang@5 = number of languages among the plain top 5 (what a mixed list would show)
  grp_ok / crop_ok: the query's predicted group / crop equals its KCC label (kcc sets), when assigned
Settings: classification mode single (one crop / group) / multi (top 2-3, weighted) x boosts.
(The crop-name lexicon is used here only as a judge of whether a passage mentions a crop; search does not use it.)

Usage: python eval_demo.py DEMO_DIR REFS_PARQUET REFS_NPY [REFS_PARQUET REFS_NPY ...]
"""
import json, re, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from classify import crop_label, group_label, load_taxonomy  # noqa: E402
from search import Index, Weights  # noqa: E402
from textlang import script_of  # noqa: E402

D = Path(sys.argv[1])
idx = Index(D, list(zip(sys.argv[2::2], sys.argv[3::2])))
ev = pd.read_json(D / "eval_queries.jsonl", lines=True)
kcc = idx.kcc
qt = kcc.qtype.fillna("").to_numpy(dtype=object)
GENERIC_CROPS = {"", "Others", "0"}
lex = json.load(open(D / "crop_lexicon.json", encoding="utf-8"))
crop_names = {c: [n for n in d["names"] if len(n) >= 3] for c, d in lex.items()}
ref_text = (idx.refs.doc_title.fillna("") + " " + idx.refs.section.fillna("") + " " + idx.refs.text.fillna("")).str.lower().to_numpy(dtype=object)
_, _, q2g, crops_list, _, _ = load_taxonomy()


def s(x):
    return x if isinstance(x, str) and x else None


settings = {"plain": Weights(0, 0), "tuned": idx.weights}
Qi = np.load(D / "emb_eval_instr.npy").astype(np.float32)
report, examples = {}, []
for variant in ("multi",):
    for sname, w in settings.items():
        rows = []
        for i, r in ev.iterrows():
            ex = {int(r.source_cid)} if pd.notna(r.source_cid) else set()       # leave out the FAQ's own passage
            kr, rr, info = idx.ranked(Qi[i], None, 10, 2, w, "multi", script_of(r.query), ex)
            top = np.array([k for k, _, _ in kr]); cards = [{k, *f} for k, _, f in kr]
            panel = [c for _, ids in rr for c in ids]
            rtop = np.array(panel)
            row = dict(kind=r.kind, grp_assigned=info["group"] is not None, crop_assigned=info["crop"] is not None)
            if r.kind.startswith("kcc"):
                gg, gc = group_label(r.qtype, q2g), crop_label(r.crop, crops_list)
                if info["groups"]:
                    row["grp_ok"] = gg in info["groups"] if variant == "multi" else info["group"] == gg
                if info["crops"]:
                    row["crop_ok"] = gc in info["crops"] if variant == "multi" else info["crop"] == gc
            if r.relevant_kids:
                rel = set(r.relevant_kids)
                f = next((j for j, c in enumerate(cards) if c & rel), None)
                row.update({"R@1": f is not None and f < 1, "R@5": f is not None and f < 5, "R@10": f is not None,
                            "MRR": 1 / (f + 1) if f is not None else 0.0})
            if s(r.crop) and r.crop not in GENERIC_CROPS:
                row["crop@5"] = float(np.mean([kcc.crop[k] == r.crop for k in top[:5]]))
                if r.kind.startswith("faq"):
                    names = crop_names.get(r.crop, [])
                    pat = re.compile("|".join(map(re.escape, names))) if names else None
                    row["ref_crop@panel"] = float(np.mean([bool(pat and pat.search(ref_text[c])) for c in panel]))
            if s(r.qtype):
                row["qtype@5"] = float(np.mean([qt[k] == r.qtype for k in top[:5]]))
            row["ref_nlang@5"] = len(set(idx.ref_lang[rtop]))
            if r.kind.startswith("faq"):
                row["ref_lang@5"] = float(np.mean([idx.refs.lang[c] == r.lang for c in rtop]))
                row["ref_samedoc@5"] = float(any(idx.refs.doc_id[c] == r.source_doc for c in rtop))
                row["ref_samedoc@panel"] = float(any(idx.refs.doc_id[c] == r.source_doc for c in panel))
            rows.append(row)
            if sname == "tuned":
                examples.append((r, info, kr[:3], panel))
        R = pd.DataFrame(rows)
        cols = [c for c in ["R@1", "R@5", "R@10", "MRR", "crop@5", "qtype@5", "ref_crop@panel", "ref_samedoc@5",
                            "ref_samedoc@panel", "ref_lang@5", "ref_nlang@5", "grp_assigned", "grp_ok", "crop_assigned", "crop_ok"] if c in R]
        out = R.groupby("kind")[cols].mean().round(3)
        out["n"] = R.groupby("kind").size()
        out["n_strict"] = R.groupby("kind")["MRR"].count() if "MRR" in R else 0
        report[f"{variant}/{sname}"] = {g: {k: (None if pd.isna(v) else v) for k, v in d.items()} for g, d in out.to_dict("index").items()}

json.dump(report, open(D / "eval_report.json", "w"), indent=1, default=float)
with open(D / "eval_examples.txt", "w") as f:
    for r, info, kr, panel in examples:
        f.write(f"\n### [{r.kind}] {r.query}   labels: crop={r.crop or '-'} qtype={r.qtype or '-'}   predicted: groups={info['groups'] or '-'} crops={info['crops'] or '-'}\n")
        for k, sc, fold in kr:
            mark = "*" if ({k, *fold} & set(r.relevant_kids or [])) else " "
            f.write(f"  {mark}KCC {sc:.3f} [{kcc.crop[k]} | {kcc.qtype[k]} | {kcc.n_calls[k]} calls | +{len(fold)} folded] {kcc.text_clean[k][:80]}\n"
                    f"        A: {kcc.a_text[k][:130]}\n")
        for c in panel:
            f.write(f"   REF {info['ref_scores'][c]:.3f} [{idx.refs.source[c]} {idx.refs.lang[c]}] {idx.refs.doc_title[c][:50]} | {idx.refs.section[c][:40]} | {idx.ref_group[c] or '-'} {idx.ref_crop[c] or '-'}\n"
                    f"        {idx.refs.text[c][:130]}\n")
for k, v in report.items():
    print(f"\n== {k}")
    print(pd.DataFrame(v).T.to_string())
