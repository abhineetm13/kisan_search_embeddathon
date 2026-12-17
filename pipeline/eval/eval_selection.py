"""What does a user's topic / crop selection do? Dev-split KCC questions with a known answer; the "user" selects the
question's own KCC crop and/or topic (true labels). MRR / R@5 of the known answer, as shown by the app (Index.ranked).
No model calls. Usage: python eval/eval_selection.py DEMO_DIR PARQUET EMB [PARQUET EMB ...]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from classify import crop_label, group_label, load_taxonomy  # noqa: E402
from search import Index  # noqa: E402
from textlang import script_of  # noqa: E402
D = Path(sys.argv[1]); idx = Index(D, list(zip(sys.argv[2::2], sys.argv[3::2])))
dev = pd.read_json(D / "dev_queries.jsonl", lines=True); Q = np.load(D / "emb_dev.npy").astype(np.float32)
_, _, q2g, crops, _, _ = load_taxonomy()
rows = []
for i, r in dev.iterrows():
    c, g = crop_label(r.crop, crops), group_label(r.qtype, q2g)
    c = [c] if c in idx.clf.crops and c not in ("other_crop", "no_crop") else []
    g = [g] if g in idx.clf.groups and g != "other" else []
    for name, sel in (("detected (no selection)", None), ("user selects crop", dict(crops=c, groups=[])),
                      ("user selects topic", dict(crops=[], groups=g)), ("user selects crop + topic", dict(crops=c, groups=g))):
        if sel is not None and not (sel["crops"] or sel["groups"]):
            continue
        kr, _, _ = idx.ranked(Q[i], None, 10, 2, None, "multi", script_of(r.text), selected=sel)
        rel = set(r.relevant_kids)
        f = next((j for j, (k, _, fold) in enumerate(kr) if {k, *fold} & rel), None)
        rows.append(dict(setting=name, qid=r.tid, MRR=1 / (f + 1) if f is not None else 0.0, R5=f is not None and f < 5))
R = pd.DataFrame(rows)
base = R[R.setting == "detected (no selection)"].set_index("qid")
for name in R.setting.unique()[1:]:
    x = R[R.setting == name].set_index("qid")
    b = base.loc[x.index]
    print(f"{name:28s} n={len(x):3d}  MRR {b.MRR.mean():.3f} -> {x.MRR.mean():.3f}   R@5 {b.R5.mean():.3f} -> {x.R5.mean():.3f}"
          f"   better {int((x.MRR > b.MRR).sum())} / worse {int((x.MRR < b.MRR).sum())}")
