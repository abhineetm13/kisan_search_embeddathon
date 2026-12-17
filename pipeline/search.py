"""Search core: ranks stored KCC question groups and reference passages for a query vector.

The only model is Param 2 Embedding, which produces the query vector (embed_api.py / the app).
Everything here is vector arithmetic and rules:
  - similarity = dot product of L2-normalised vectors
  - the query is classified into a topic group and a crop with the same vector (Classifier below:
    kNN vote over labelled KCC questions/answers + similarity to group descriptions / crop names in 5 scripts);
    either may be left unassigned when unsure or when it fits none of the fixed classes
  - KCC score       = sim(query, question group) + crop_boost  if the group's KCC crop = the query's crop
                                                 + group_boost if its KCC query type maps to the query's group
  - reference score = sim(query, passage)        + the same boosts against the passage's precomputed labels
  - reference panel: the best passages of each language (per_lang slots), so a query in one language also
    shows relevant Hindi / Marathi / Telugu / English material; languages ordered by their best score
No word lists: crop and topic recognition work across scripts, transliteration and typos as far as the embeddings do.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from classify import UNASSIGNED, crop_label, group_label, load_taxonomy, softmax
from textlang import lang_of


@dataclass
class Weights:
    crop_boost: float = 0.05
    group_boost: float = 0.03


def display_question(text_clean: str) -> str:
    t = (text_clean or "").strip()
    return t[:1].upper() + t[1:] if t else t


class Classifier:
    """Topic group and crop for any vectors: kNN vote + prototype softmax for each; files from build_classifier.py."""

    def __init__(self, cls_dir):
        C = Path(cls_dir)
        m = json.load(open(C / "clf_meta.json"))
        self.groups, self.crops, self.k = m["groups"], m["crops"], m["k"]
        self.temp, self.w_knn, self.thr_g, self.thr_c = m["temp"], m["w_knn"], m["thr_group"], m["thr_crop"]
        self.B = np.load(C / "clf_bank.npy").astype(np.float32)   # stored float16, normalised
        lab = pd.read_parquet(C / "clf_bank_labels.parquet")
        self.yg = np.array([self.groups.index(x) for x in lab.group])
        self.yc = np.array([self.crops.index(x) for x in lab.crop])
        self.Pg = np.load(C / "clf_group_means.npy")
        self.Pc = np.load(C / "clf_crop_protos.npy")
        self.pc_owner = np.array(m["crop_proto_owner"])

    def scores(self, X, chunk=1024):
        X = np.atleast_2d(np.asarray(X, dtype=np.float32))
        X = X / np.linalg.norm(X, axis=1, keepdims=True)
        Sg = np.zeros((len(X), len(self.groups)), np.float32)
        Sc = np.zeros((len(X), len(self.crops)), np.float32)
        for s in range(0, len(X), chunk):
            S = X[s:s + chunk] @ self.B.T
            nn = np.argpartition(-S, self.k, axis=1)[:, :self.k]
            w = np.maximum(np.take_along_axis(S, nn, axis=1), 0)
            w = w / np.maximum(w.sum(1, keepdims=True), 1e-9)
            for r in range(len(nn)):
                np.add.at(Sg[s + r], self.yg[nn[r]], w[r])
                np.add.at(Sc[s + r], self.yc[nn[r]], w[r])
        Sg = self.w_knn * Sg + (1 - self.w_knn) * softmax(X @ self.Pg.T, self.temp)
        # crop prototypes: max similarity over each crop's name texts; "other"/"no crop" only come from the kNN vote
        Sp = np.full((len(X), len(self.crops)), -1.0, np.float32)
        Pall = X @ self.Pc.T
        for j in np.unique(self.pc_owner):
            Sp[:, j] = Pall[:, self.pc_owner == j].max(1)
        Sc = self.w_knn * Sc + (1 - self.w_knn) * softmax(Sp, self.temp)
        return Sg, Sc

    @staticmethod
    def _decide(S, classes, thr):
        o = np.argsort(-S, 1)
        margin = S[np.arange(len(S)), o[:, 0]] - S[np.arange(len(S)), o[:, 1]]
        return [classes[i] if (m >= thr and classes[i] not in UNASSIGNED) else None for i, m in zip(o[:, 0], margin)]

    @staticmethod
    def _multi(S, classes, rel=0.5, floor=0.2, max_k=3):
        """Up to max_k listed classes scoring >= max(floor, rel * best score), weighted by score / best listed score.
        For queries about two or three crops / topics; empty when the 'other' classes dominate."""
        out = []
        for row in S:
            top = row.max()
            o = [i for i in np.argsort(-row) if classes[i] not in UNASSIGNED][:max_k]
            keep = [i for i in o if row[i] >= max(floor, rel * top)]
            m = row[keep[0]] if keep else 1.0
            out.append({classes[i]: round(float(row[i] / m), 3) for i in keep})
        return out

    def labels(self, X):
        """One group / crop label (or None) per row, margin rule; used to label documents."""
        Sg, Sc = self.scores(X)
        return self._decide(Sg, self.groups, self.thr_g), self._decide(Sc, self.crops, self.thr_c)

    def classify(self, X, mode="single"):
        """single: one class or None per row (margin rule). multi: {class: weight} per row (see _multi)."""
        Sg, Sc = self.scores(X)
        if mode == "multi":
            return self._multi(Sg, self.groups), self._multi(Sc, self.crops)
        g, c = self._decide(Sg, self.groups, self.thr_g), self._decide(Sc, self.crops, self.thr_c)
        return [{x: 1.0} if x else {} for x in g], [{x: 1.0} if x else {} for x in c]


class Index:
    def __init__(self, demo_dir, ref_files):
        D = Path(demo_dir)
        self.kcc = pd.read_parquet(D / "kcc_demo.parquet")
        self.Eq = np.load(D / "emb_kcc_q.npy").astype(np.float32)
        self.refs = pd.concat([pd.read_parquet(p) for p, _ in ref_files], ignore_index=True)
        self.Er = np.concatenate([np.load(e).astype(np.float32) for _, e in ref_files])
        assert len(self.refs) == len(self.Er) and len(self.kcc) == len(self.Eq)
        self.clf = Classifier(D / "cls")
        _, _, q2g, crops, _, _ = load_taxonomy()
        # KCC items carry their own call-centre labels, mapped onto the fixed groups / crop list
        self.kcc_crop = np.array([crop_label(c, crops) for c in self.kcc.crop], dtype=object)
        self.kcc_group = np.array([group_label(q, q2g) for q in self.kcc.qtype], dtype=object)
        rl = pd.read_parquet(D / "cls" / "ref_labels.parquet")
        assert len(rl) == len(self.refs), "rerun build_classifier.py with the same reference files"
        self.ref_crop = rl.crop.to_numpy(dtype=object)
        self.ref_group = rl.group.to_numpy(dtype=object)
        self.ref_lang = self.refs.lang.to_numpy(dtype=object)
        self.langs = sorted(set(self.ref_lang))
        ci = {c: i for i, c in enumerate(self.clf.crops)}; gi = {g: i for i, g in enumerate(self.clf.groups)}
        self._idx = dict(kc=np.array([ci.get(x, -1) for x in self.kcc_crop]), kg=np.array([gi.get(x, -1) for x in self.kcc_group]),
                         rc=np.array([ci.get(x, -1) for x in self.ref_crop]), rg=np.array([gi.get(x, -1) for x in self.ref_group]))

    def classify(self, cvec, mode="single"):
        g, c = self.clf.classify(cvec, mode)
        return g[0], c[0]

    def _boost(self, weights, classes, idx):
        wv = np.zeros(len(classes) + 1, np.float32)      # last slot: documents without a listed class
        for c, x in weights.items():
            wv[classes.index(c)] = x
        return wv[idx]

    def score(self, qvec, cvec=None, w: Weights = Weights(), mode="multi"):
        """qvec: query vector (with the retrieval instruction); cvec: vector used for classification (default qvec).
        mode single: boost documents of the one predicted crop / group. multi: boost the top 2-3 crops / groups,
        each in proportion to its classifier score (queries that touch several crops or topics)."""
        gw, cw = self.classify(qvec if cvec is None else cvec, mode)
        sk = self.Eq @ qvec
        sr = self.Er @ qvec
        C, G, I = self.clf.crops, self.clf.groups, self._idx
        if cw:
            sk = sk + w.crop_boost * self._boost(cw, C, I["kc"])
            sr = sr + w.crop_boost * self._boost(cw, C, I["rc"])
        if gw:
            sk = sk + w.group_boost * self._boost(gw, G, I["kg"])
            sr = sr + w.group_boost * self._boost(gw, G, I["rg"])
        top = lambda d: max(d, key=d.get) if d else None
        return sk, sr, dict(group=top(gw), crop=top(cw), groups=gw, crops=cw)

    def refs_by_language(self, sr, per_lang=2):
        """[(lang, [passage indices])], best passages of every language, languages ordered by their best score."""
        out = []
        for L in self.langs:
            ii = np.flatnonzero(self.ref_lang == L)
            top = ii[np.argsort(-sr[ii])[:per_lang]]
            out.append((L, top))
        return sorted(out, key=lambda t: -sr[t[1][0]])

    def search(self, qvec, cvec=None, k=5, per_lang=2, w: Weights = Weights(), query_text="", mode="multi"):
        """query_text is used only to put answers in the query's language first (rule-based label, no model)."""
        sk, sr, info = self.score(qvec, cvec, w, mode)
        ki = np.argsort(-sk)[:k]
        qlang = lang_of(query_text)
        qlang = "hi" if qlang == "hi_roman" else qlang

        def answers(i):
            st = (list(self.kcc.states[i]) or [None])[0] if self.kcc.states[i] is not None else None
            out = [dict(text=a["text"], calls=int(a["calls"]), script=a["script"], lang=lang_of(a["text"], st))
                   for a in self.kcc.answers[i]]
            return sorted(out, key=lambda a: (a["lang"] != qlang, -a["calls"]))
        kcc = [dict(kid=int(i), score=round(float(sk[i]), 3), question=display_question(self.kcc.text_clean[i]),
                    crop=self.kcc.crop[i], qtype=self.kcc.qtype[i], calls=int(self.kcc.n_calls[i]),
                    variants=int(self.kcc.n_variants[i]), states=list(self.kcc.states[i] if self.kcc.states[i] is not None else []),
                    years=f"{self.kcc.first_year[i]}-{self.kcc.last_year[i]}", answers=answers(i))
               for i in ki]

        def ref(i):
            return dict(cid=int(i), score=round(float(sr[i]), 3), source=self.refs.source[i], lang=self.refs.lang[i],
                        title=self.refs.doc_title[i], section=self.refs.section[i], text=self.refs.text[i],
                        url=self.refs.url[i], updated=self.refs.updated[i], auto_translated=bool(self.refs.auto_translated[i]))
        refs = [dict(lang=L, passages=[ref(i) for i in ii]) for L, ii in self.refs_by_language(sr, per_lang)]
        return dict(group=info["group"], crop=info["crop"], groups=info["groups"], crops=info["crops"],
                    query_lang=qlang, kcc=kcc, refs=refs)
