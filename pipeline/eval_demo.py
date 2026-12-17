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

sys.path.insert(0, str(Path(__file__).parent))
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


settings = {"no_boost": Weights(0, 0), "crop_only": Weights(0.05, 0), "group_only": Weights(0, 0.03),
            "both_mid": Weights(0.05, 0.03), "both_big": Weights(0.08, 0.05)}
Qi = np.load(D / "emb_eval_instr.npy").astype(np.float32)
Qn = np.load(D / "emb_eval_noinstr.npy").astype(np.float32)
report, examples = {}, []
for variant in ("single", "multi"):
    for sname, w in settings.items():
        rows = []
        for i, r in ev.iterrows():
            sk, sr, info = idx.score(Qi[i], None, w, variant, script_of(r.query))
            if pd.notna(r.source_cid):
                sr = sr.copy(); sr[int(r.source_cid)] = -9               # leave out the FAQ's own passage
            top, rtop = np.argsort(-sk)[:10], np.argsort(-sr)[:5]
            panel = np.concatenate([ii for _, ii in idx.refs_by_language(sr, 2)])
            row = dict(kind=r.kind, grp_assigned=info["group"] is not None, crop_assigned=info["crop"] is not None)
            if r.kind.startswith("kcc"):
                gg, gc = group_label(r.qtype, q2g), crop_label(r.crop, crops_list)
                if info["groups"]:
                    row["grp_ok"] = gg in info["groups"] if variant == "multi" else info["group"] == gg
                if info["crops"]:
                    row["crop_ok"] = gc in info["crops"] if variant == "multi" else info["crop"] == gc
            if r.relevant_kids:
                rel = set(r.relevant_kids)
                f = next((j for j, k in enumerate(top) if k in rel), None)
                row.update({"R@1": f is not None and f < 1, "R@5": f is not None and f < 5, "R@10": f is not None,
                            "MRR": 1 / (f + 1) if f is not None else 0.0})
            if s(r.crop) and r.crop not in GENERIC_CROPS:
                row["crop@5"] = float(np.mean([kcc.crop[k] == r.crop for k in top[:5]]))
                if r.kind.startswith("faq"):
                    names = crop_names.get(r.crop, [])
                    pat = re.compile("|".join(map(re.escape, names))) if names else None
                    row["ref_crop@5"] = float(np.mean([bool(pat and pat.search(ref_text[c])) for c in rtop]))
                    row["ref_crop@panel"] = float(np.mean([bool(pat and pat.search(ref_text[c])) for c in panel]))
            if s(r.qtype):
                row["qtype@5"] = float(np.mean([qt[k] == r.qtype for k in top[:5]]))
            row["ref_nlang@5"] = len(set(idx.ref_lang[rtop]))
            if r.kind.startswith("faq"):
                row["ref_lang@5"] = float(np.mean([idx.refs.lang[c] == r.lang for c in rtop]))
                row["ref_samedoc@5"] = float(any(idx.refs.doc_id[c] == r.source_doc for c in rtop))
                row["ref_samedoc@panel"] = float(any(idx.refs.doc_id[c] == r.source_doc for c in panel))
            rows.append(row)
            if variant == "multi" and sname == "both_mid":
                examples.append((r, info, top[:3], panel, sk, sr))
        R = pd.DataFrame(rows)
        cols = [c for c in ["R@1", "R@5", "R@10", "MRR", "crop@5", "qtype@5", "ref_crop@5", "ref_crop@panel", "ref_samedoc@5",
                            "ref_samedoc@panel", "ref_lang@5", "ref_nlang@5", "grp_assigned", "grp_ok", "crop_assigned", "crop_ok"] if c in R]
        out = R.groupby("kind")[cols].mean().round(3)
        out["n"] = R.groupby("kind").size()
        out["n_strict"] = R.groupby("kind")["MRR"].count() if "MRR" in R else 0
        report[f"{variant}/{sname}"] = {g: {k: (None if pd.isna(v) else v) for k, v in d.items()} for g, d in out.to_dict("index").items()}

json.dump(report, open(D / "eval_report.json", "w"), indent=1, default=float)
with open(D / "eval_examples.txt", "w") as f:
    for r, info, top, rtop, sk, sr in examples:
        f.write(f"\n### [{r.kind}] {r.query}   labels: crop={r.crop or '-'} qtype={r.qtype or '-'}   predicted: group={info['group'] or '-'} crop={info['crop'] or '-'}\n")
        for k in top:
            mark = "*" if k in set(r.relevant_kids or []) else " "
            f.write(f"  {mark}KCC {sk[k]:.3f} [{kcc.crop[k]} | {kcc.qtype[k]} | {kcc.n_calls[k]} calls] {kcc.text_clean[k][:80]}\n"
                    f"        A: {kcc.a_text[k][:130]}\n")
        for c in rtop:
            f.write(f"   REF {sr[c]:.3f} [{idx.refs.source[c]} {idx.refs.lang[c]}] {idx.refs.doc_title[c][:50]} | {idx.refs.section[c][:40]} | {idx.ref_group[c] or '-'} {idx.ref_crop[c] or '-'}\n"
                    f"        {idx.refs.text[c][:130]}\n")
for k, v in report.items():
    print(f"\n== {k}")
    print(pd.DataFrame(v).T.to_string())
