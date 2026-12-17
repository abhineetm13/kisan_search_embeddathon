"""Search core: ranks stored KCC question groups and reference passages for a query vector.

The only model is Param 2 Embedding, which produces the query vector (embed_api.py / the app).
Everything here is vector arithmetic and rules:
  - similarity = dot product of L2-normalised vectors, optionally truncated to `dim` dimensions (Param 2 vectors are
    Matryoshka-style: 2048 -> 1024 / 512 keep most of the quality)
  - nearest-neighbour search: backend "faiss" (HNSW graph, vectors stored as float16; index files cached in
    DEMO_DIR/faiss/) or "exact" (brute force). With faiss only the top candidates are scored and boosted
  - the query is classified into topic groups and crops with the same vector (Classifier below:
    kNN vote over labelled KCC questions/answers + similarity to group descriptions / crop names in 5 scripts);
    either may be left unassigned when unsure or when it fits none of the fixed classes
  - KCC score       = sim(query, question group) + crop_boost  x weight of the group's KCC crop among the query's crops
                                                 + group_boost x weight of its query type's group among the query's groups
  - reference score = sim(query, passage)        + the same boosts against the passage's precomputed labels
  - reference panel: the best passages of each language (per_lang slots), so a query in one language also
    shows relevant Hindi / Marathi / Telugu / English material; languages ordered by their best score
No word lists: crop and topic recognition work across scripts, transliteration and typos as far as the embeddings do.
Defaults for backend / dim can be set with $SEARCH_BACKEND (faiss|exact) and $SEARCH_DIM.
"""
import json, os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from classify import UNASSIGNED, crop_label, group_label, load_taxonomy, softmax
from textlang import lang_of, script_of
from answer_quality import informative
from relevance import norm_answer


def trunc(X, dim=None):
    """Truncate to the first `dim` dimensions and re-normalise (no-op for dim None / full size)."""
    X = np.atleast_2d(np.asarray(X, dtype=np.float32))
    if dim and dim < X.shape[1]:
        X = X[:, :dim]
    return np.ascontiguousarray(X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9))


class ANN:
    """Nearest-neighbour search over one set of vectors. faiss: HNSW (M=32) with float16 storage, built once and
    cached on disk (load() is only called when the cache is missing); exact: brute-force dot products."""

    def __init__(self, load, path, backend="faiss", ef_search=256):
        self.backend = backend
        if backend == "exact":
            self.X = load()
            self.n = len(self.X)
            return
        import faiss
        path = Path(path)
        if path.exists():
            self.ix = faiss.read_index(str(path))
        else:
            X = load()
            ix = faiss.IndexHNSWSQ(X.shape[1], faiss.ScalarQuantizer.QT_fp16, 32, faiss.METRIC_INNER_PRODUCT)
            ix.hnsw.efConstruction = 200
            ix.train(X)
            ix.add(X)
            path.parent.mkdir(parents=True, exist_ok=True)
            faiss.write_index(ix, str(path))
            self.ix = ix
        self.ix.hnsw.efSearch = ef_search
        self.n = self.ix.ntotal

    def vectors(self, ids):
        """Stored vectors of the given ids (float16-decoded for faiss), for near-duplicate checks."""
        if self.backend == "exact":
            return self.X[np.asarray(ids)]
        return np.vstack([self.ix.reconstruct(int(i)) for i in ids]) if len(ids) else np.zeros((0, self.ix.d), np.float32)

    def search(self, Q, k):
        Q = np.ascontiguousarray(np.atleast_2d(Q), dtype=np.float32)
        k = min(k, self.n)
        if self.backend == "exact":
            S = Q @ self.X.T
            I = np.argpartition(-S, k - 1, axis=1)[:, :k] if k < self.n else np.tile(np.arange(self.n), (len(Q), 1))
            V = np.take_along_axis(S, I, axis=1)
            o = np.argsort(-V, axis=1)
            return np.take_along_axis(V, o, 1), np.take_along_axis(I, o, 1)
        return self.ix.search(Q, k)


@dataclass
class Weights:
    crop_boost: float = 0.05
    group_boost: float = 0.03


def display_question(text_clean: str) -> str:
    t = (text_clean or "").strip()
    return t[:1].upper() + t[1:] if t else t


class Classifier:
    """Topic group and crop for any vectors: kNN vote + prototype softmax for each; files from build_classifier.py."""

    def __init__(self, cls_dir, backend=None, dim=None):
        C = Path(cls_dir)
        backend = backend or os.environ.get("SEARCH_BACKEND", "faiss")
        dim = dim or (int(os.environ["SEARCH_DIM"]) if os.environ.get("SEARCH_DIM") else None)
        self.dim = dim
        m = json.load(open(C / "clf_meta.json"))
        self.groups, self.crops, self.k = m["groups"], m["crops"], m["k"]
        self.temp, self.w_knn, self.thr_g, self.thr_c = m["temp"], m["w_knn"], m["thr_group"], m["thr_crop"]
        self.floor_g, self.floor_c = m.get("floor_group", 0.2), m.get("floor_crop", 0.2)
        self.floor_g_s, self.floor_c_s = m.get("floor_group_by_script", {}), m.get("floor_crop_by_script", {})
        lab = pd.read_parquet(C / "clf_bank_labels.parquet")
        tag = f"{dim or 'full'}_{len(lab)}"
        self.bank = ANN(lambda: trunc(np.load(C / "clf_bank.npy"), dim), C.parent / "faiss" / f"clf_bank_{tag}.index", backend)
        assert len(lab) == self.bank.n
        self.yg = np.array([self.groups.index(x) for x in lab.group])
        self.yc = np.array([self.crops.index(x) for x in lab.crop])
        self.Pg = trunc(np.load(C / "clf_group_means.npy"), dim)
        self.Pc = trunc(np.load(C / "clf_crop_protos.npy"), dim)
        self.pc_owner = np.array(m["crop_proto_owner"])

    def scores(self, X, chunk=1024, exclude=None):
        """exclude: optional per-row bank id, or set of bank ids, to leave out of that row's kNN vote (labelling or
        calibrating items that are themselves in the bank)."""
        X = trunc(X, self.dim)
        Sg = np.zeros((len(X), len(self.groups)), np.float32)
        Sc = np.zeros((len(X), len(self.crops)), np.float32)
        if exclude is not None:
            exclude = [e if isinstance(e, (set, frozenset)) else {int(e)} for e in exclude]
        extra = max((len(e) for e in exclude), default=0) if exclude is not None else 0
        for s in range(0, len(X), chunk):
            V, nn = self.bank.search(X[s:s + chunk], self.k + extra)
            for r in range(len(nn)):
                ok = nn[r] >= 0
                if extra:
                    ok &= ~np.isin(nn[r], list(exclude[s + r]))
                ids, w = nn[r][ok][:self.k], np.maximum(V[r][ok][:self.k], 0)
                w = w / max(w.sum(), 1e-9)
                np.add.at(Sg[s + r], self.yg[ids], w)
                np.add.at(Sc[s + r], self.yc[ids], w)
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
    def _multi(S, classes, floor=None, rel=0.5, max_k=3):
        """Up to max_k listed classes for queries about several crops / topics, weighted by score / best listed score.
        floor None ("most likely class" rule, used for crops): assign only if a listed class is the single most likely
          class, i.e. it beats the 'no crop' / 'other crop' classes of the kNN vote; add further listed classes
          scoring >= rel x the first. No threshold to calibrate.
        floor given (used for topic groups): listed classes scoring >= max(floor, rel x best class)."""
        out = []
        for row in S:
            o = [i for i in np.argsort(-row) if classes[i] not in UNASSIGNED][:max_k]
            if floor is None:
                keep = o[:1] if o and classes[int(row.argmax())] not in UNASSIGNED else []
                keep += [i for i in o[1:] if keep and row[i] >= rel * row[keep[0]]]
            else:
                keep = [i for i in o if row[i] >= max(floor, rel * row.max())]
            m = row[keep[0]] if keep else 1.0
            out.append({classes[i]: round(float(row[i] / m), 3) for i in keep})
        return out

    def labels(self, X):
        """One group / crop label (or None) per row, margin rule; used to label documents."""
        Sg, Sc = self.scores(X)
        return self._decide(Sg, self.groups, self.thr_g), self._decide(Sc, self.crops, self.thr_c)

    def classify(self, X, mode="single", scripts=None):
        """single: one class or None per row (margin rule). multi: {class: weight} per row (see _multi), with the
        confidence floor of each row's script (latin / devanagari / telugu) when `scripts` is given."""
        Sg, Sc = self.scores(X)
        if mode == "multi":
            scripts = scripts or [None] * len(Sg)
            g = [self._multi(Sg[i:i + 1], self.groups, self.floor_g_s.get(sc, self.floor_g))[0] for i, sc in enumerate(scripts)]
            c = self._multi(Sc, self.crops)                 # crops: "most likely class" rule, no floor
            return g, c
        g, c = self._decide(Sg, self.groups, self.thr_g), self._decide(Sc, self.crops, self.thr_c)
        return [{x: 1.0} if x else {} for x in g], [{x: 1.0} if x else {} for x in c]


class Index:
    def __init__(self, demo_dir, ref_files, backend=None, dim=None, n_cand=300):
        D = Path(demo_dir)
        self.backend = backend or os.environ.get("SEARCH_BACKEND", "faiss")
        self.dim = dim or (int(os.environ["SEARCH_DIM"]) if os.environ.get("SEARCH_DIM") else None)
        self.n_cand = n_cand
        tag = f"{self.dim or 'full'}"
        F = D / "faiss"
        self.kcc = pd.read_parquet(D / "kcc_demo.parquet")
        self.refs = pd.concat([pd.read_parquet(p) for p, _ in ref_files], ignore_index=True)
        self.kcc_ann = ANN(lambda: trunc(np.load(D / "emb_kcc_q.npy"), self.dim), F / f"kcc_q_{tag}.index", self.backend)
        assert self.kcc_ann.n == len(self.kcc)
        self.ref_lang = self.refs.lang.to_numpy(dtype=object)
        self.langs = sorted(set(self.ref_lang))

        @lru_cache(maxsize=1)
        def all_refs():
            E = np.concatenate([np.load(e) for _, e in ref_files])
            assert len(E) == len(self.refs)
            return trunc(E, self.dim)
        self.ref_ids = {L: np.flatnonzero(self.ref_lang == L) for L in self.langs}
        self.ref_ann = {L: ANN(lambda L=L: all_refs()[self.ref_ids[L]], F / f"refs_{L}_{tag}.index", self.backend)
                        for L in self.langs}
        all_refs.cache_clear()
        self.clf = Classifier(D / "cls", self.backend, self.dim)
        _, _, q2g, crops, _, _ = load_taxonomy()
        # KCC items carry their own call-centre labels, mapped onto the fixed groups / crop list
        self.kcc_crop = np.array([crop_label(c, crops) for c in self.kcc.crop], dtype=object)
        self.kcc_crop_kcc = self.kcc_crop                     # the call centre's own crop field (kept for evaluation)
        # card topics: from the embedding classifier (question + answer, own entries left out; build_classifier.py),
        # which agrees better with independent judgments than the KCC query type (eval/topic_label_check.py)
        # document labels from embeddings (doc_labels="embedding", default): card topics AND crops come from the
        # classifier on question + answer (build_classifier.py), as for reference passages, so new documents need no
        # metadata. doc_labels="kcc" uses the call centre's own fields instead (for comparison).
        kl = D / "cls" / "kcc_labels.parquet"
        self.doc_labels = os.environ.get("DOC_LABELS", "embedding")
        if kl.exists() and self.doc_labels == "embedding":
            L_ = pd.read_parquet(kl)
            self.kcc_group = L_.group.fillna("").to_numpy(dtype=object)
            self.kcc_crop = L_.crop.fillna("").to_numpy(dtype=object)
        else:
            self.kcc_group = np.array([group_label(q, q2g) for q in self.kcc.qtype], dtype=object)
        rl = pd.read_parquet(D / "cls" / "ref_labels.parquet")
        assert len(rl) == len(self.refs), "rerun build_classifier.py with the same reference files"
        self.ref_crop = rl.crop.to_numpy(dtype=object)
        self.ref_group = rl.group.to_numpy(dtype=object)
        # boost weights chosen on the dev split (tune_boosts.py); chance floors (chance_floor.py) only tag weak matches
        bj = D / "cls" / "boosts.json"
        b = json.load(open(bj)) if bj.exists() else {}
        self.weights = Weights(b.get("crop_boost", 0.05), b.get("group_boost", 0.03))
        cf = D / "cls" / "chance_floor.json"
        self.chance = json.load(open(cf))["floors"] if cf.exists() else {}
        # usable-answer flags (answer_quality.py) per KCC group
        self.kcc_informative = np.array([any(informative(a["text"]) for a in ans) for ans in self.kcc.answers])
        self.kcc_main_answer = np.array([norm_answer(ans[0]["text"]) if len(ans) else "" for ans in self.kcc.answers], dtype=object)
        self.ref_ann_lookup = {}
        for L, ids in self.ref_ids.items():
            for j, g in enumerate(ids):
                self.ref_ann_lookup[int(g)] = (L, j)
        ci = {c: i for i, c in enumerate(self.clf.crops)}; gi = {g: i for i, g in enumerate(self.clf.groups)}
        self._idx = dict(kc=np.array([ci.get(x, -1) for x in self.kcc_crop]), kg=np.array([gi.get(x, -1) for x in self.kcc_group]),
                         rc=np.array([ci.get(x, -1) for x in self.ref_crop]), rg=np.array([gi.get(x, -1) for x in self.ref_group]))

    def classify(self, cvec, mode="single", script=None):
        g, c = self.clf.classify(cvec, mode, [script])
        return g[0], c[0]

    def _boost(self, weights, classes, idx):
        wv = np.zeros(len(classes) + 1, np.float32)      # last slot: documents without a listed class
        for c, x in weights.items():
            wv[classes.index(c)] = x
        return wv[idx]

    def candidates(self, qvec, cvec=None, w: Weights = Weights(), mode="multi", script=None, selected=None):
        """Top candidates with boosted scores: (kcc_ids, kcc_scores, {lang: (ref_ids, ref_scores)}, info).
        Boosts are at most crop_boost + group_boost, so re-ranking the top n_cand by similarity is safe.
        selected: optional {"groups": [...], "crops": [...]} chosen by the user; replaces the classifier's guesses
        (each selected class gets weight 1; an empty list means "none")."""
        if selected is not None:
            gw = {g: 1.0 for g in selected.get("groups", []) if g in self.clf.groups}
            cw = {c: 1.0 for c in selected.get("crops", []) if c in self.clf.crops}
        else:
            gw, cw = self.classify(qvec if cvec is None else cvec, mode, script)
        q = trunc(qvec, self.dim)
        C, G, I = self.clf.crops, self.clf.groups, self._idx

        def boosted(ids, s, kc, kg):
            if cw:
                s = s + w.crop_boost * self._boost(cw, C, I[kc][ids])
            if gw:
                s = s + w.group_boost * self._boost(gw, G, I[kg][ids])
            return s
        V, ids = self.kcc_ann.search(q, self.n_cand)
        kcc = (ids[0], boosted(ids[0], V[0], "kc", "kg"))
        refs = {}
        for L, ann in self.ref_ann.items():
            V, loc = ann.search(q, self.n_cand)
            gid = self.ref_ids[L][loc[0]]
            refs[L] = (gid, boosted(gid, V[0], "rc", "rg"))
        top = lambda d: max(d, key=d.get) if d else None
        return kcc, refs, dict(group=top(gw), crop=top(cw), groups=gw, crops=cw, user_selected=selected is not None)

    def score(self, qvec, cvec=None, w: Weights = Weights(), mode="multi", script=None):
        """Full-length score arrays for evaluation (-inf outside the candidates). The app uses candidates()."""
        (ki, ks), refs, info = self.candidates(qvec, cvec, w, mode, script)
        sk = np.full(len(self.kcc), -np.inf, np.float32); sk[ki] = ks
        sr = np.full(len(self.refs), -np.inf, np.float32)
        for ids, sc in refs.values():
            sr[ids] = sc
        return sk, sr, info

    def refs_by_language(self, sr, per_lang=2):
        """[(lang, [passage indices])], best passages of every language, languages ordered by their best score."""
        out = []
        for L in self.langs:
            ii = self.ref_ids[L]
            top = ii[np.argsort(-sr[ii])[:per_lang]]
            out.append((L, top))
        return sorted(out, key=lambda t: -sr[t[1][0]])

    DUP_SIM = 0.93          # call-centre cards / passages this similar to one already shown are folded into it

    def ranked(self, qvec, cvec=None, k=5, per_lang=2, w: Weights = None, mode="multi", script=None, exclude_refs=(),
               selected=None):
        """What is shown, in order (used by the app and by the evaluations):
          kcc   [(group id, score, [folded duplicate ids])]: by boosted score; a card whose question is near-identical
                (cosine >= DUP_SIM) to one already shown, or that gave the same main answer, is folded into it;
                cards with no usable answer (answer_quality.py) go after all cards that have one
          refs  [(lang, [passage ids])]: per language the best passages, at most one per document and none
                near-identical to one already shown; languages ordered by their best score
        """
        w = w or self.weights
        (cki, cks), cref, info = self.candidates(qvec, cvec, w, mode, script, selected)
        o = self._order(cki, cks, selected, self.kcc_crop, self.kcc_group)
        cki, cks = cki[o], cks[o]
        pool = cki[:max(4 * k, 40)]
        vec = dict(zip(pool.tolist(), self.kcc_ann.vectors(pool)))
        shown, folded, seen_ans = [], {}, {}
        for i, sc in zip(cki[:len(pool)], cks[:len(pool)]):
            i = int(i)
            dup = next((j for j, _ in shown if float(vec[i] @ vec[j]) >= self.DUP_SIM), None)
            if dup is None and self.kcc_main_answer[i] and self.kcc_main_answer[i] in seen_ans:
                dup = seen_ans[self.kcc_main_answer[i]]
            if dup is not None:
                folded.setdefault(dup, []).append(i)
                continue
            shown.append((i, float(sc)))
            seen_ans.setdefault(self.kcc_main_answer[i], i)
        good = [x for x in shown if self.kcc_informative[x[0]]]
        rest = [x for x in shown if not self.kcc_informative[x[0]]]
        kcc = [(i, sc, folded.get(i, [])) for i, sc in (good + rest)[:k]]
        refs = []
        for L, (ids, sc) in cref.items():
            o = self._order(ids, sc, selected, self.ref_crop, self.ref_group)
            cand = ids[o][:max(10 * per_lang, 20)]
            V = self.ref_ann[L].vectors([self.ref_ann_lookup[int(g)][1] for g in cand])
            pick, docs = [], set()
            for j, g in enumerate(cand):
                d = self.refs.doc_id[int(g)]
                if int(g) in exclude_refs or d in docs or any(float(V[j] @ V[m]) >= self.DUP_SIM for m in pick):
                    continue
                pick.append(j); docs.add(d)
                if len(pick) == per_lang:
                    break
            hit = bool(selected and selected.get("crops") and pick and self.ref_crop[int(cand[pick[0]])] in selected["crops"])
            refs.append((L, [int(cand[j]) for j in pick], float(sc[o][0]) + (1.0 if hit else 0.0)))
        refs.sort(key=lambda t: -t[2])
        info["ref_scores"] = {int(i): float(x) for ids, sc in cref.values() for i, x in zip(ids, sc)}
        return kcc, [(L, ids) for L, ids, _ in refs], info

    def _order(self, ids, sc, selected, crop_of, group_of):
        """Ranking order of candidates. Without a user-selected crop: by score. With one: documents labelled with the
        selected crop(s) first (KCC: the call centre's own crop label; passages: confident classifier labels), then
        the rest; by score within each tier. A selected topic is not a tier (topic labels are broad and noisy,
        eval/eval_selection.py); it only gets the normal topic boost, with weight 1."""
        if not selected or not selected.get("crops"):
            return np.argsort(-sc)
        tier = np.array([crop_of[i] in selected["crops"] for i in ids]).astype(int)
        return np.lexsort((-sc, -tier))

    def weak(self, raw_sim, script, target):
        """True when a result is no more similar than random documents typically are (chance_floor.py)."""
        f = self.chance.get(script if script in self.chance else "latin", {}).get(target)
        return f is not None and raw_sim < f

    def search(self, qvec, cvec=None, k=5, per_lang=2, w: Weights = None, query_text="", mode="multi", selected=None):
        """query_text is used only for its script (confidence floors) and to put answers in the query's language
        first (rule-based labels, no model)."""
        script = script_of(query_text) if query_text else None
        kranked, rranked, info = self.ranked(qvec, cvec, k, per_lang, w, mode, script, selected=selected)
        ki, kscore = [i for i, _, _ in kranked], {i: sc for i, sc, _ in kranked}
        q = trunc(qvec, self.dim)[0]
        kv = dict(zip(ki, self.kcc_ann.vectors(ki))) if ki else {}
        qlang = lang_of(query_text)
        qlang = "hi" if qlang == "hi_roman" else qlang

        def answers(i):
            st = (list(self.kcc.states[i]) or [None])[0] if self.kcc.states[i] is not None else None
            out = [dict(text=a["text"], calls=int(a["calls"]), script=a["script"], lang=lang_of(a["text"], st),
                        informative=informative(a["text"])) for a in self.kcc.answers[i]]
            return sorted(out, key=lambda a: (not a["informative"], a["lang"] != qlang, -a["calls"]))
        fold = {i: f for i, _, f in kranked}
        kcc = [dict(kid=int(i), score=round(float(kscore[int(i)]), 3), question=display_question(self.kcc.text_clean[i]),
                    crop=self.kcc.crop[i], qtype=self.kcc.qtype[i], calls=int(self.kcc.n_calls[i]),
                    variants=int(self.kcc.n_variants[i]), states=list(self.kcc.states[i] if self.kcc.states[i] is not None else []),
                    years=f"{self.kcc.first_year[i]}-{self.kcc.last_year[i]}", answers=answers(i),
                    similar_questions=[display_question(self.kcc.text_clean[j]) for j in fold[i][:3]],
                    weak=self.weak(float(kv[i] @ q), script, "kcc"))
               for i in ki]

        rscore = info["ref_scores"]

        def ref(i, raw):
            return dict(cid=int(i), score=round(rscore[int(i)], 3), weak=self.weak(raw, script, self.refs.lang[i]),
                        source=self.refs.source[i], lang=self.refs.lang[i],
                        title=self.refs.doc_title[i], section=self.refs.section[i], text=self.refs.text[i],
                        url=self.refs.url[i], updated=self.refs.updated[i], auto_translated=bool(self.refs.auto_translated[i]))
        refs = []
        for L, ii in rranked:
            V = self.ref_ann[L].vectors([self.ref_ann_lookup[i][1] for i in ii])
            refs.append(dict(lang=L, passages=[ref(i, float(v @ q)) for i, v in zip(ii, V)]))
        return dict(group=info["group"], crop=info["crop"], groups=info["groups"], crops=info["crops"],
                    user_selected=info["user_selected"], query_lang=qlang, kcc=kcc, refs=refs)
