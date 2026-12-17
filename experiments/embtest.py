"""First look at Param2-Embedding on KCC data.
Index: 50k distinct questions (2019-21) with one answer each.
Tests: (1) paraphrase Q->Q, (2) held-out label match Q->Q, (3) cross-lingual Q->A, (4) hand-written multilingual queries.
"""
import glob, json, re, time
import numpy as np, pandas as pd, pyarrow.dataset as ds, torch
from transformers import AutoModel, AutoTokenizer

RNG = np.random.default_rng(0)
INS = "Retrieve text based on user query."
NATIVE = "[ऀ-ൿ؀-ۿ]"
out = {}

def save():
    json.dump(out, open("emb_results.json", "w"), ensure_ascii=False, indent=1)

# ---------- data
t0 = time.time()
cols = ["QueryText", "KccAns", "StateName", "DistrictName", "Crop", "QueryType", "_Year"]
df = ds.dataset(sorted(glob.glob("raw/*.parquet"))).to_table(columns=cols, filter=ds.field("_Year") >= 2019).to_pandas()
for c in cols[:-1]:
    df[c] = df[c].fillna("").str.strip()
norm = lambda s: s.str.lower().str.replace(r"[\s\.\,\:\;\-\?\!\(\)\"'|/]+", " ", regex=True).str.strip()
df["nq"], df["na"] = norm(df.QueryText), norm(df.KccAns)
weather = df.QueryType.str.contains("(?i)weather") | df.QueryText.str.contains("(?i)weather|mausam")
price = df.QueryType.str.contains("(?i)market") | df.QueryText.str.contains("(?i)market (?:rate|price)|mandi")
lost = df.KccAns.str.contains(r"\?{3,}")
ok = ~weather & ~price & ~lost & (df.KccAns.str.len() >= 30) & (df.QueryText.str.len() >= 8) & (df.QueryText.str.len() <= 300) & (df.KccAns.str.len() <= 2000)
df = df[ok].reset_index(drop=True)
df["native"] = df.KccAns.str.contains(NATIVE)
out["pool_rows"] = len(df)

# one row per (nq, na): keep first; count calls behind each
pairs = df.groupby(["nq", "na"], sort=False).agg(n=("nq", "size"), QueryText=("QueryText", "first"), KccAns=("KccAns", "first"),
        StateName=("StateName", "first"), DistrictName=("DistrictName", "first"), Crop=("Crop", "first"),
        QueryType=("QueryType", "first"), year=("_Year", "first"), native=("native", "first")).reset_index()
# per question keep its most frequent answer
qrows = pairs.sort_values("n", ascending=False).drop_duplicates("nq").reset_index(drop=True)
out["pool_unique_pairs"], out["pool_unique_questions"] = len(pairs), len(qrows)
print("data", out, round(time.time() - t0), "s", flush=True)

# paraphrase groups: distinct questions sharing one specific answer
g = pairs[pairs.na.str.len() >= 60].groupby("na").nq.agg(lambda s: list(dict.fromkeys(s)))
g = g[g.map(len).between(2, 20)]
grp = g.sample(min(600, len(g)), random_state=0)
para_q = [qs[RNG.integers(len(qs))] for qs in grp]
para_rel = [set(qs) - {q} for q, qs in zip(para_q, grp)]
para_needed = set().union(*para_rel)
hold = set(para_q)

# held-out label queries and Q->A queries
rest = qrows[~qrows.nq.isin(hold | para_needed)]
lab = rest[~rest.Crop.isin(["", "Others", "0"]) & ~rest.QueryType.str.fullmatch(r"\d*")].sample(600, random_state=1)
qa = rest[rest.native & ~rest.nq.isin(lab.nq)].sample(600, random_state=2)
hold |= set(lab.nq) | set(qa.nq)

corpus = rest[~rest.nq.isin(hold)].sample(50000 - len(para_needed), random_state=3)
corpus = pd.concat([corpus, qrows[qrows.nq.isin(para_needed)]]).drop_duplicates("nq").reset_index(drop=True)
out["corpus_questions"] = len(corpus)
out["corpus_answer_native_pct"] = round(100 * float(corpus.native.mean()), 1)
corpus.to_parquet("emb_corpus.parquet")
save()

# ---------- model
tok = AutoTokenizer.from_pretrained("bharatgenai/Param2-Embedding-1.4B", trust_remote_code=True)
model = AutoModel.from_pretrained("bharatgenai/Param2-Embedding-1.4B", trust_remote_code=True, dtype=torch.bfloat16).to("cuda").eval()

def enc(texts, ins=None, ml=512):
    return model.encode(list(texts), tok, instruction=ins, batch_size=128, max_length=ml).numpy()

import os
if os.path.exists("emb_a.npy"):
    Eq, Ea = np.load("emb_q.npy").astype(np.float32), np.load("emb_a.npy").astype(np.float32)
    Eq /= np.linalg.norm(Eq, axis=1, keepdims=True); Ea /= np.linalg.norm(Ea, axis=1, keepdims=True)
    out["docs_per_s_questions"], out["docs_per_s_answers"] = 1268, 699
else:
    t = time.time(); Eq = enc(corpus.QueryText, ml=128); dt = time.time() - t
    out["docs_per_s_questions"] = round(len(corpus) / dt)
    t = time.time(); Ea = enc(corpus.KccAns); dt = time.time() - t
    out["docs_per_s_answers"] = round(len(corpus) / dt)
    np.save("emb_q.npy", Eq.astype(np.float16)); np.save("emb_a.npy", Ea.astype(np.float16))
print("encoded", out, flush=True); save()

def trunc(E, d):
    E = E[:, :d]; return E / np.linalg.norm(E, axis=1, keepdims=True)

def topk(Q, D, k=10):
    S = torch.from_numpy(Q).cuda() @ torch.from_numpy(D).cuda().T
    v, i = S.topk(k, dim=1); return i.cpu().numpy(), v.cpu().numpy()

def rank_metrics(I, rel):
    r1 = r5 = r10 = mrr = 0
    for row, R in zip(I, rel):
        hits = [j for j, x in enumerate(row) if x in R]
        if hits:
            f = hits[0]; mrr += 1 / (f + 1); r1 += f < 1; r5 += f < 5; r10 += f < 10
    n = len(rel); return {"R@1": round(r1 / n, 3), "R@5": round(r5 / n, 3), "R@10": round(r10 / n, 3), "MRR": round(mrr / n, 3)}

nq2i = {q: i for i, q in enumerate(corpus.nq)}
qtext = dict(zip(qrows.nq, qrows.QueryText))
para_rel_i = [{nq2i[x] for x in R if x in nq2i} for R in para_rel]

# (1) paraphrase Q->Q, with and without instruction, two sizes
for ins_name, ins in [("instr", INS), ("noinstr", None)]:
    P = enc([qtext[q] for q in para_q], ins, 128)
    for d in (2048, 512):
        I, _ = topk(trunc(P, d), trunc(Eq, d))
        out[f"paraphrase_{ins_name}_{d}"] = rank_metrics(I, para_rel_i)
print("paraphrase", {k: v for k, v in out.items() if k.startswith("para")}, flush=True); save()

# (2) held-out label match
L = enc(lab.QueryText, INS, 128)
I, _ = topk(L, Eq, 5)
cropm = corpus.Crop.to_numpy(dtype=object); qtm = corpus.QueryType.to_numpy(dtype=object)
out["label_crop@1"] = round(float(np.mean(cropm[I[:, 0]] == lab.Crop.to_numpy(dtype=object))), 3)
out["label_crop@5_frac"] = round(float(np.mean(cropm[I] == lab.Crop.to_numpy(dtype=object)[:, None])), 3)
out["label_qtype@1"] = round(float(np.mean(qtm[I[:, 0]] == lab.QueryType.to_numpy(dtype=object))), 3)
out["label_qtype@5_frac"] = round(float(np.mean(qtm[I] == lab.QueryType.to_numpy(dtype=object)[:, None])), 3)
save()

# (3) cross-lingual Q->A: English question -> its own native-script answer among 50,600 answers
Aext = np.vstack([Ea, enc(qa.KccAns)])
ans_norm = list(corpus.na) + list(qa.na)
na2i = {}
for i, a in enumerate(ans_norm): na2i.setdefault(a, set()).add(i)
Q = enc(qa.QueryText, INS, 128)
for d in (2048, 512):
    I, _ = topk(trunc(Q, d), trunc(Aext, d))
    out[f"q2a_{d}"] = rank_metrics(I, [na2i[a] for a in qa.na])
print("q2a", out["q2a_2048"], out["q2a_512"], flush=True); save()

# (4) hand-written multilingual queries
H = json.load(open("queries.json"))
rows = [(h["id"], lang, txt, h["crop"], h["qtype"]) for h in H for lang, txt in h["q"].items()]
E = enc([r[2] for r in rows], INS, 128)
Iq, Sq = topk(E, Eq, 10)
Ia, Sa = topk(E, Ea, 10)
crop_hay = (corpus.Crop + " " + corpus.QueryText).str.lower().to_numpy(dtype=object)
res, by_id = [], {}
for (cid, lang, txt, crop, qt), iq, sq, ia, sa in zip(rows, Iq, Sq, Ia, Sa):
    cm = float(np.mean([bool(re.search(crop, crop_hay[j])) for j in iq[:5]])) if crop else None
    tm = float(np.mean([bool(re.fullmatch(qt, qtm[j])) for j in iq[:5]])) if qt else None
    am = float(np.mean([bool(re.search(crop, crop_hay[j])) for j in ia[:5]])) if crop else None
    by_id.setdefault(cid, {})[lang] = set(iq)
    res.append(dict(id=cid, lang=lang, query=txt, crop5=cm, qtype5=tm, ans_crop5=am, top1_sim=round(float(sq[0]), 3),
                    top3=[(round(float(s), 3), corpus.QueryText.iat[j], corpus.KccAns.iat[j][:150], corpus.StateName.iat[j]) for j, s in zip(iq[:3], sq[:3])],
                    top_ans=[(round(float(s), 3), corpus.KccAns.iat[j][:150]) for j, s in zip(ia[:2], sa[:2])]))
for r in res:
    r["overlap_en@10"] = len(by_id[r["id"]][r["lang"]] & by_id[r["id"]]["en"]) / 10
hw = pd.DataFrame(res)
grp_lang = hw.assign(lang=hw.lang.where(hw.lang.isin(["en", "hi", "hi_roman"]), "other_indic")).groupby("lang")
out["handwritten_by_lang"] = grp_lang[["crop5", "qtype5", "ans_crop5", "overlap_en@10", "top1_sim"]].mean().round(3).to_dict("index")
out["handwritten_by_lang_n"] = grp_lang.size().to_dict()
out["handwritten_by_specific_lang"] = hw.groupby("lang")[["crop5", "overlap_en@10"]].mean().round(2).to_dict("index")
save()
with open("emb_examples.txt", "w") as f:
    for r in res:
        f.write(f"\n### {r['id']} [{r['lang']}] {r['query']}   crop@5={r['crop5']} qtype@5={r['qtype5']} overlap_en={r['overlap_en@10']}\n")
        for s, q, a, st in r["top3"]: f.write(f"  {s}  Q: {q[:90]}  | A: {a[:110]}  ({st})\n")
        for s, a in r["top_ans"]: f.write(f"  ans {s}  {a[:140]}\n")
print("DONE", round(time.time() - t0), "s", flush=True)
