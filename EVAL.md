# Evaluation

Every number below measures **what the app shows**, using `Index.ranked()` in `pipeline/search.py`. That means
duplicate cards are already folded and the reference panel already has at most one passage per document per
language. Everything can be re-run with `pipeline/eval/run_eval.sh`; no model calls are made, because all vectors are
precomputed with Param 2 Embedding.

Two configurations are compared:

* **plain**: cosine similarity only;
* **tuned**: similarity plus the crop and topic boosts. These weights were chosen on a **dev split** of 305
  held-out KCC questions with known answers, which overlaps none of the evaluation queries (`tune_boosts.py`,
  picking the smallest total weight within 0.002 MRR of the best): crop 0.02 and topic 0.02, with document labels
  from the embedding classifier (§4).

All tables are for the final product configuration. The test queries, the product's output for each query and the
result files are in [evaluation/](evaluation/).

## 1. Evaluation sets

| Set | Queries | Language | Where from | Ground truth |
|---|---:|---|---|---|
| `kcc_mt` | 40 × 4 | en, hi, mr, te | 40 held-out English KCC questions; the hi/mr/te versions are machine-translated with AI4Bharat IndicTrans2 (evaluation data only) | **known answer**: the demo question groups that gave the held-out question's own answer text (strict) |
| `roman` | 30 (13 with a known answer) | Roman-script Hindi | held-out KCC questions | known answer, as above |
| `faq` | 10 × 3 | hi, mr, te | question-like headings of Vikaspedia passages | their own document in the reference panel (the heading's own passage is excluded) |
| `stt` | 100 × 2 | hi, te | **real farmer questions**: DigiGreen Agri STT benchmark transcripts (CC-BY 4.0) | no answer label; compared with their English translation |
| judged pool | 90 | en 20, hi 20, te 20, mr 20, Roman Hindi 10 | sampled from the sets above (hi and te are the real farmer questions) | LLM relevance grades for the reference panel (§3) |

Held-out KCC questions have no near-duplicate in the index, and the index never contained them. "Known answer"
means the identical answer text. A group that gave an equally good but differently worded answer counts as a miss,
so the call-centre numbers are lower bounds.

## 2. Call-centre panel (known answer present)

The same 40 questions are used in every language. "Right crop in top 5" is the share of the top-5 cards whose KCC
crop label matches the question's.

| Language | Known answer at rank 1, plain / tuned | In top 5 | In top 10 | MRR | Right crop in top 5 |
|---|---|---|---|---|---|
| English | 0.25 / 0.25 | 0.43 / 0.43 | 0.50 / 0.50 | 0.32 / 0.32 | 0.55 → **0.60** |
| Hindi (machine-translated) | 0.20 / 0.20 | 0.30 / 0.30 | 0.38 / 0.43 | 0.24 / 0.25 | 0.25 → **0.30** |
| Marathi (machine-translated) | 0.15 / 0.15 | 0.30 / 0.30 | 0.30 / 0.30 | 0.20 / 0.21 | 0.28 → 0.27 |
| Telugu (machine-translated) | 0.13 / 0.15 | 0.28 / 0.25 | 0.38 / 0.40 | 0.20 / 0.21 | 0.24 → **0.28** |
| Roman Hindi (13 with a known answer) | 0.00 / 0.00 | 0.15 / 0.15 | 0.15 / 0.15 | 0.06 / 0.06 | 0.30 → **0.36** |

* Native-script queries find the known answer about 60–70% as often as English ones. All KCC questions are Latin
  script, so these matches are purely cross-lingual.
* The boosts mainly raise *same-crop* results (up to 6 points). Strict recall changes little, by design: the
  boosts are small (0.02 each), so similarity decides the ranking.
* Folding duplicate cards raised English top-5 recall from 0.35 to 0.43 against the earlier unfolded ranking,
  because five near-identical cards no longer crowd out the answer.

**Real farmer questions against their English translation** (no labels needed):

| | Same top-5 cards (plain / tuned) | Same reference panel | Same crop predicted | Same topic predicted |
|---|---|---|---|---|
| Hindi (100) | 0.37 / 0.42 | 0.39 / 0.40 | 0.73 | 0.81 |
| Telugu (100) | 0.20 / 0.25 | 0.24 / 0.27 | 0.60 | 0.84 |

**Keyword search baseline.** BM25 over the same texts, with the same display rules
(`eval/keyword_baseline.py`; table in [evaluation/README.md](evaluation/README.md#comparison-with-keyword-search-bm25)):
known answer in the top 5 for 33% of English questions (Param 2: 43%) and 3% of Hindi, Marathi and Telugu ones
(Param 2: 25–30%). For 90% of native-script questions it finds no card at all.

## 3. Reference panel (graded relevance)

The panel shows the 2 best passages in each of the 4 languages. Each (query, passage) pair the panel showed under
either configuration was graded by an LLM judge (Claude Sonnet, evaluation only; the product uses no LLM). Grades:
2 = relevant, 1 = partly relevant, 0 = not relevant. The judge was told that a correct passage in another language
counts as relevant. Judges read most passages in full; for some of the last pairs they judged on the first 300–450
characters. A skim-read pass and a full-read pass agreed on 96% of the relevant/not-relevant calls.

**Is the answer in our corpus?** For queries with no relevant passage in the panel, passages ranked 3–6 in every
language were also judged. A query counts as **answerable** if any judged passage is relevant. **67% of queries are
answerable** (Hindi 85%, Telugu 75%, English 70%, Marathi 50%, Roman Hindi 40%). The rest are coverage gaps, e.g.
state schemes, pesticide licences, minor crops and livestock. 2,087 pairs were judged in total.

| Answerable queries | plain | tuned |
|---|---|---|
| At least one relevant passage in the panel | 0.68 | **0.78** |
| A relevant passage in the query's own language | 0.47 | 0.47 |
| First passage shown is relevant | 0.42 | 0.48 |
| Share of shown passages that are relevant | 0.18 | 0.20 |

By query language, answerable queries only (at least one relevant passage in the panel, plain → tuned):

| | English (14) | Hindi (17) | Marathi (10) | Telugu (15) | Roman Hindi (4) |
|---|---:|---:|---:|---:|---:|
| plain | 0.43 | 0.82 | 0.70 | 0.73 | 0.75 |
| **tuned** | **0.79** | 0.82 | **0.80** | 0.73 | 0.75 |

For Hindi and Telugu the relevant passage is in the query's own language more than half the time (0.59 and 0.67).
English and Marathi queries rely more on passages in other languages: the boosts mostly help there, by bringing
same-crop passages from other languages into the panel. Over all 90 queries (answerable or not), the panel has a
relevant passage for 52% (plain 46%).

**Cross-language check** (`eval/xling_eval.py`). 46 titles and headings of Vikaspedia pages that exist in several
languages were used as queries. Ranking only the target language's passages, the translated page comes first for
60–100% of language pairs, about as well as same-language matching. Showing every language's best passages, rather
than one mixed list, is what makes this visible to the user.

## 4. Topic and crop recognition

Crop recognition on translated KCC queries whose crop is on our list: crop assigned in 80–90% of queries, correct
when assigned (true crop among those predicted) en 0.73, hi 0.67, mr 0.48, te 0.48. On the 3,000 held-out KCC
questions: 84% get the right crop, 11% a wrong one, and 62% of questions about no crop are left without one.
Topic groups on KCC queries: assigned 75–80%, correct 0.90–0.97 when assigned.

What we tried for native-script crops (`experiments/`), kept as **negative results**:

| Attempt | Outcome |
|---|---|
| Crop centroids from labelled KCC items (overall, per script) | worse than kNN + crop names in every language |
| Per-script confidence floors from unlabelled real queries | lower coverage: real Hindi questions name crops more often, so their floor rose |
| Per-script floors at 85% target precision on labelled KCC answers | answers score differently from queries; did not transfer |
| Lower floors (30% → 10% quantile) | more right crops, but many more wrong ones |
| **Adopted:** "most likely class" (a crop only if it beats "no crop" / "other crop" in the vote; no threshold) | as many right crops as the lowest floor, far fewer wrong ones for Hindi and Roman Hindi |
| Hide results below a chance-level similarity floor | hid 30% of relevant passages (65–88% for English and Roman Hindi), so it only *tags* weak matches |

The remaining gap is in ranking: the right crop is the classifier's first choice for 86% of English queries but
only 50–64% of Marathi and Telugu ones. That is a property of the embeddings. Because a crop only adds +0.02 × its
weight to a score, a wrong crop nudges the ranking but cannot dominate it.

### User refinement (`eval/eval_selection.py`)

The farmer is simulated as selecting each dev-split question's true KCC crop or topic. Results compare the same
questions with and without a selection.

| Selection | MRR | Known answer in top 5 | Questions better / worse |
|---|---|---|---|
| Topic, applied as a boost only | 0.262 → 0.260 | 0.328 → **0.334** | 18 / 10 |
| Crop, applied as "list matching crop first" | 0.294 → 0.261 | 0.374 → 0.333 | 11 / 24 |
| Crop + topic | 0.261 → 0.237 | 0.328 → 0.298 | 16 / 27 |

The dev questions already name their crop, so selecting it adds little information here. The hard crop tier can
push an identical answer below same-crop cards when that answer's group carries another or no crop label. We keep
the crop tier because it does what a farmer asks for ("show me tomato"). It helps most on vague questions ("leaves
are turning yellow"), which these strict, crop-naming dev questions cannot measure.

### Document labels from embeddings (`eval/topic_label_check.py`, `experiments/compare_doc_labels.sh`)

Call-centre cards come with the call centre's own topic (query type) and crop fields. We now label cards the same
way as reference passages: with the embedding classifier on the card's question and answer, leaving the card's own
entries out of the kNN vote. New documents then need no metadata.

* **Topics.** On 200 random cards labelled blind by an independent LLM judge, embedding topics agree **85%**,
  against 79% for the call centre's query type. The call-centre field is noisy mainly because "Cultural Practices"
  is a catch-all type.
* **Crops.** The embedding crop equals the call centre's crop field for 90% of cards when assigned. It is assigned
  for 94% of cards whose crop is on our list, and 59% of cards with no listed crop stay without one.
* **Retrieval** (boosts re-tuned on the dev split for each label source; known-answer MRR, tuned):

| Document labels | Dev MRR (no boost 0.212) | English | Hindi | Marathi | Telugu | Roman Hindi (13) |
|---|---|---|---|---|---|---|
| Call centre's fields | 0.222 | 0.30 | 0.25 | 0.21 | 0.23 | 0.16 |
| **Embedding classifier (used)** | 0.217 | **0.32** | 0.25 | 0.21 | 0.21 | 0.06 |

The differences are small and go both ways, within noise at these sample sizes. The strict metric is also defined
by the call centre's own data (the identical answer text), which slightly favours its fields. We use embedding
labels: about the same retrieval quality, more accurate topics, and no dependence on metadata. Boosts with
embedding labels are crop 0.02 and topic 0.02 (`cls/boosts.json`).

## 5. Scalability

`eval/bench_search.py`: 590 queries against 10k KCC question groups, 19.8k passages and a 71k-item classifier bank,
single thread.

| Backend | Median ms per query | Index size | Same top 5 as exact | Same reference panel |
|---|---:|---:|---:|---:|
| exact, 2048 dims | 43.0 | — (1.5 GB of float32 in RAM) | 1.00 | 1.00 |
| **FAISS HNSW, float16, 2048 dims (used)** | **4.3** | 421 MB | 0.988 | 0.988 |
| FAISS, truncated to 1024 dims | 2.6 | 224 MB | 0.80 | 0.71 |
| FAISS, truncated to 512 dims | 1.8 | 125 MB | 0.69 | 0.58 |

HNSW keeps all vectors in RAM, about 4 KB per vector at 2048 dimensions in float16. Beyond a few million passages,
IVF-PQ or memory-mapped IVF indexes trade a little accuracy for about 30× less memory. Boosts are applied only to
the top 300 candidates: a document gains at most 0.04 from boosts, so only a document within 0.04
of the 300th candidate's similarity could be missed.

## 6. Disclosures

* **IndicTrans2 machine translation** was used only to create the Hindi, Marathi and Telugu versions of evaluation
  queries and English glosses for the judge. It is not part of the product.
* **The relevance grades come from an LLM** (Claude Sonnet) and are evaluation data only. The grades, the texts that were
  judged and the panels each configuration showed are in `evaluation/judgments/`.
* **Hand labels** for 60 reference passages and 30 FAQ queries (`pipeline/eval/cls_hand_labels.json`) were written
  by the assistant that built the pipeline and still need checking by the team.
* **Mobile numbers in KCC text are masked in the released files** (`pipeline/privacy.py`), including one
  evaluation question ("contact Dr. … -[mobile number removed]") and its translations. The results were computed
  before this final mask, which changes only those digits.
* **The 40 English KCC queries were also used during development** (they were inspected while iterating). The boost
  weights and thresholds were chosen on the dev split and the held-out test questions, not on these queries.
