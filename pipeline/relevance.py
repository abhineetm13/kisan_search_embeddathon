"""Strict relevance for held-out KCC questions (no model): the demo question groups that gave the held-out question's
own answer text (normalised), used by build_eval.py (evaluation queries) and tune_boosts.py (dev split)."""
import re
from pathlib import Path

import pandas as pd


def norm_answer(t: str) -> str:
    return re.sub(r"[^\wऀ-෿]+", " ", (t or "").lower()).strip()


def relevant_kids(index_dir, kcc: pd.DataFrame, test: pd.DataFrame, max_rel=20):
    """test with a 'relevant_kids' column; rows whose answer is generic (given by > max_rel groups) or which have a
    near-duplicate question in the indexed pool are dropped, as for the evaluation queries."""
    need = {int(a) for aids in kcc.aids for a in aids}
    ans = pd.read_parquet(Path(index_dir) / "answers.parquet", columns=["aid", "text_clean"])
    ans = ans[ans.aid.isin(need)].set_index("aid").text_clean
    key2kids = {}
    for k, aids in zip(kcc.kid, kcc.aids):
        for a in aids:
            if a in ans.index:
                key2kids.setdefault(norm_answer(ans[a]), set()).add(int(k))
    T = test.copy()
    T["relevant_kids"] = T.answer_keys.map(lambda ks: sorted({k for key in ks for k in key2kids.get(key, ())}))
    return T[~T.near_dup_in_pool & (T.relevant_kids.map(len) <= max_rel)]
