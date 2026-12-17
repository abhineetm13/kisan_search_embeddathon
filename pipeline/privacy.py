"""Mask mobile numbers in call-centre text (no model).

Rule: every number in Indian mobile format (10 digits starting with 6-9, optional +91 prefix or 0 before a 9, written
whole, as 5+5 with a space or hyphen, or right after a hyphen such as "Dr X-98480 66708") is replaced. Toll-free
numbers (1800...), short codes (1551) and landlines with an area code (0141-2227..., 07232 248235) are not in mobile
format and are kept: they are the helplines. A rare 10-digit figure that only looks like a mobile (two 5-digit
amounts) is masked too. We cannot tell an officer's work mobile from a private one, so all mobiles are masked.

Run once over the released text (KCC fields only; Vikaspedia / TNAU passages are published pages and are left as is):
  python pipeline/privacy.py
"""
import json, re
from pathlib import Path

MOBILE = re.compile(r"(?<!\d)(?:\+?91[\s-]?|0(?=9))?[6-9]\d{4}[\s-]?\d{5}(?!\d)")
MASK = "[mobile number removed]"


def mask(t):
    return MOBILE.sub(MASK, t) if isinstance(t, str) else t


def mask_any(v):
    """Mask strings inside nested lists / dicts / arrays; returns (value, changed)."""
    if isinstance(v, str):
        m = mask(v)
        return m, m != v
    if isinstance(v, dict):
        out, ch = {}, False
        for k, x in v.items():
            out[k], c = mask_any(x); ch |= c
        return out, ch
    if isinstance(v, (list, tuple)) or type(v).__name__ == "ndarray":
        if type(v).__name__ == "ndarray" and v.dtype.kind not in "OUS":
            return v, False
        res = [mask_any(x) for x in v]
        return [r for r, _ in res], any(c for _, c in res)
    return v, False


def mask_parquet(path):
    import pandas as pd
    df, n = pd.read_parquet(path), 0
    for col in df.columns:
        if not (df[col].dtype == object or pd.api.types.is_string_dtype(df[col])):
            continue
        vals, changed = df[col].tolist(), 0
        for i, v in enumerate(vals):
            m, ch = mask_any(v)
            if ch:
                vals[i] = m; changed += 1
        if changed:
            df[col] = pd.Series(vals, index=df.index, dtype=df[col].dtype); n += changed
    df.to_parquet(path)
    return n


def mask_jsonl(path, skip=()):
    """Mask every string except top-level keys in skip (e.g. reference passages)."""
    lines, n = [], 0
    for line in open(path, encoding="utf-8"):
        r, changed = json.loads(line), False
        for k in r:
            if k not in skip:
                r[k], ch = mask_any(r[k]); changed |= ch
        n += changed                                    # unchanged lines are kept byte for byte
        lines.append(json.dumps(r, ensure_ascii=False) + "\n" if changed else line)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    return n


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    D, E = root / "data" / "demo", root / "evaluation"
    for p in ["kcc_demo.parquet", "pool.parquet", "test.parquet", "groups.parquet"]:
        print(p, mask_parquet(D / p))
    print("cls/bank_native.jsonl", mask_jsonl(D / "cls" / "bank_native.jsonl"))
    for p in ["queries/eval_100.jsonl", "queries/native_590.jsonl", "queries/topic_check_200_cards.jsonl",
              "results/topic_check_labels.jsonl"]:
        print(p, mask_jsonl(E / p))
    for p in ["outputs/outputs_eval_100.jsonl", "outputs/outputs_native_590.jsonl"]:
        print(p, mask_jsonl(E / p, skip=("reference_panel",)))
    ex = E / "results" / "eval_100_examples.txt"
    t = ex.read_text(encoding="utf-8"); ex.write_text(mask(t), encoding="utf-8")
    print("results/eval_100_examples.txt", len(MOBILE.findall(t)))
    print("judgments/pool_pairs.jsonl", mask_jsonl(E / "judgments" / "pool_pairs.jsonl",
                                                   skip=("title", "section", "text")))
