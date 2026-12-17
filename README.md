# Kisan Search: multilingual farmer Q&A search with Param 2 Embedding

BharatGen Embeddathon 2026 (Techfest, IIT Bombay), problem statement 1.

A farmer asks a question in English, Hindi, Marathi, Telugu or Roman-script Hindi. Two panels appear side by side:

* **Call centre results**: the closest questions farmers asked the Kisan Call Centre (KCC, 2019–21), each with
  the answers the call centre gave.
* **Generic information**: passages from authoritative sources (Vikaspedia in en/hi/mr/te, and the TNAU Crop
  Production Guide). The panel shows the best passages *in every language*, so a Telugu question also surfaces
  relevant Hindi, Marathi and English material.

**The only AI model is BharatGen Param 2 Embedding** (`param2-embedding`, called through the competition API).
There are no LLMs, no other embedding models and no re-rankers. Everything after embedding is vector arithmetic
and simple, documented rules.

---

## 1. How it works

```
                    offline (once)                                    online (per query)
 KCC logs 2019-21 ─ clean ─ exact dedup ─ pool ─ embed ─ near-dup merge ─┐
                                                                         ├─ FAISS indexes ─┐
 Vikaspedia (en/hi/mr/te) + TNAU PDF ─ chunk (title+heading+text) ─ embed┘                 │
                                                                                           ▼
 taxonomy.json (10 topic groups, 60 crops) ─┐                 query ─ Param 2 (1 call) ─ query vector
 labelled KCC questions / answers ──────────┴─ classifier ─────────────────────────────────┤
                                                                                           ▼
                        similarity  +  small crop / topic boost  →  fold duplicates  →  two panels
```

1. **Data cleaning** (`clean_kcc.py`). Drop weather, market-price and destroyed (`????`) rows and very short or
   very long rows. Strip agent boilerplate and greetings, mask personal mobile numbers, collapse exact duplicates
   by a normalised key, and hold out 3,000 questions for testing.
2. **Deduplication.** First exact, by normalised text. Then near-duplicates are merged with Param 2 vectors
   (`dedup_questions.py`): leader clustering at cosine ≥ 0.96, only between questions with compatible crop labels.
   A *question group* keeps all its variants, answers, states and call counts. At display time, cards whose
   questions are near-identical (≥ 0.93) or that gave the same main answer are folded into one card ("also asked
   as …").
3. **Reference corpus** (`vk_crawl.py`, `chunk_refs.py`, `tnau.py`). Pages are split along their headings into
   passages of at most 1,100 characters. Each passage is embedded as *document title + heading + text*, so it keeps
   its context. TNAU passages are titled with their crop chapter, which is taken from the PDF's large-type chapter
   titles.
4. **Retrieval** (`search.py`). Every document vector is L2-normalised and searched with FAISS HNSW (vectors stored
   as float16). The top 300 candidates are re-scored:
   `score = similarity + crop_boost × [document's crop is among the query's crops] + group_boost × [same for topic]`.
   Documents carry topic and crop labels from the same embedding classifier: call-centre cards from their question
   and answer, passages from their text. So new documents need no metadata. The boost weights (crop 0.02,
   topic 0.02) were chosen on a *dev split* of held-out KCC questions, never on the evaluation queries
   (`tune_boosts.py`). Reference panel: at most 2 passages per language, at most one per
   document.
5. **Topic and crop recognition** (`classify.py`, `build_classifier.py`). There are no word lists, so this works
   across scripts, transliteration and typos as far as the embeddings do. Each class gets two scores:
   * a **kNN vote**: the class shares among the 30 nearest labelled items (40k KCC questions, 30k KCC answers
     including Telugu and Marathi ones, and real weather questions labelled "other");
   * a **prototype score**: a softmax over the similarity to each class's description or names in 5 scripts.

   A crop is assigned only if it beats the "no crop" and "other crop" classes as the most likely class. A topic
   group needs a minimum score calibrated on held-out questions. Up to 3 crops or topics are allowed, which handles
   questions that touch several crops ("fertilizer dose for wheat and mustard").
6. **Display rules.** Answers in the query's language come first. Answers with no usable advice (only a masked
   number, a referral or a few words) are dimmed and come last. Results no more similar than a random document are
   tagged "weak match"; that floor is the 99th percentile of query-to-random-document similarity, computed without
   labels (`chance_floor.py`).

7. **User refinement.** The detected topics and crops appear as editable chips. A farmer can remove them or add
   any of the 10 topics and 60 crops, and the results update with no new model call (the query vector is cached).
   * A selected **crop** lists documents labelled with that crop first: the call centre's own crop labels for the
     KCC panel, and the classifier's confident labels for passages.
   * A selected **topic** only gets the normal topic boost, because topic labels are broad and noisy
     (`eval/eval_selection.py`).

## 2. Every model call

All calls go to `POST https://api-3cf4b59f.bharatgen.com/v1/embeddings` with `{"model": "param2-embedding", ...}`,
in batches of 64 (`pipeline/embed_api.py`). *Documents* are sent without an instruction. *Queries* are sent with
`"instruction": "Retrieve text based on user query."`.

| What | Texts | Instruction | Used for |
|---|---:|---|---|
| KCC pool questions (one per merged question group's variants) | 40,000 | none | index, dedup, classifier bank |
| KCC demo answers | 10,000 | none | classifier bank |
| KCC Telugu + Marathi answers | 20,000 | none | classifier bank (native script) |
| Real KCC weather questions | 1,318 | none | classifier bank ("other" class) |
| Topic-group and crop prototypes (descriptions, examples, names in 5 scripts) | 452 | none | classifier |
| Reference passages: Vikaspedia en/hi + TNAU | 9,812 | none | reference panel |
| Reference passages: Vikaspedia mr/te | 10,000 | none | reference panel |
| **Live query** | **1 per new query** | query instruction | both panels and classification |
| Held-out KCC test questions | 3,000 | none | calibration of thresholds |
| Dev-split questions | 305 | query | choosing boost weights |
| Calibration queries (KCC + DigiGreen hi/te, not eval) | 1,800 | query | chance floors, experiments |
| Evaluation queries (100 + 46 cross-language + 590 native-script) | 736 | query (the 100 also without) | evaluation |
| Classification-instruction experiment (eval, test, weather probe) | ~3,200 | "classify" instruction | experiment, not used |

The 10,000 demo question-group vectors reuse the pool vectors of each group's lead question, so they need no
extra calls. Live queries are cached in memory, so a repeated query costs no call.

## 3. Languages tested and results

**Languages tested:**
* queries in English, Hindi (Devanagari and Roman script), Marathi and Telugu;
* documents in English, Hindi, Marathi and Telugu.

Test queries, the product's output for every query, and all accuracy results are in [evaluation/](evaluation/);
methods are in [EVAL.md](EVAL.md). Results for the final configuration:

* **Call-centre panel** (40 held-out KCC questions with a known answer, plus Hindi, Marathi and Telugu machine
  translations of the same questions). Known answer in the top 5: English 0.43, Hindi 0.30, Marathi 0.30,
  Telugu 0.25.
* **Reference panel** (90 queries including real Hindi and Telugu farmer questions; 2,087 passages graded by an
  LLM judge). 67% of queries have a relevant passage somewhere in our corpus. For those, the panel shows at least
  one relevant passage for 78% of queries, against 68% with plain similarity: English 0.79, Hindi 0.82,
  Marathi 0.80, Telugu 0.73.
* **Topic labels:** the embedding classifier agrees with an independent judge on 85% of call-centre cards,
  against 79% for the call centre's own labels.
* **Scalability:** FAISS HNSW returns 98.8% the same top 5 as exact search, about 10× faster (4.3 ms per query
  against 43 ms on 30k vectors). Index size is about 421 MB at 2048 dimensions.

## 4. Running it

```bash
# demo app (needs data/demo/ built by the pipeline, and the API key file ./bharatgen_param2_embed)
python3 app/server.py --port 8000          # open http://127.0.0.1:8000
```

The pipeline, in order (paths relative to the work directory; heavy steps ran as batch jobs on a compute cluster):

| Stage | Script |
|---|---|
| crawl reference sources | `pipeline/vk_crawl.py`, TNAU PDF download |
| chunk reference passages | `pipeline/chunk_refs.py` (uses `tnau.py`) |
| clean KCC, hold out test | `pipeline/clean_kcc.py` |
| demo-sized candidate pool | `pipeline/make_pool.py` |
| embed (only model use) | `pipeline/embed_api.py` |
| near-duplicate merge | `pipeline/dedup_questions.py` |
| pick demo corpus | `pipeline/select_demo.py` |
| classifier inputs / bank | `pipeline/prep_classify.py`, `pipeline/add_bank_answers.py` |
| classifier + passage labels | `pipeline/build_classifier.py` |
| boost weights (dev split) | `pipeline/tune_boosts.py` |
| chance floors | `pipeline/chance_floor.py` |
| all evaluations | `pipeline/run_eval.sh` (scripts in `pipeline/eval/`) |

`experiments/` holds one-off analyses, including negative results reported in EVAL.md (see its README).
The KCC data profile is in `docs/data_profile.md`; the original plan in `experiments/original_outline.md`.

## 5. Data and licences

* **KCC call logs**: Government of India, Open Government Data (data.gov.in) and its Hugging Face mirror.
  Personal mobile numbers are masked.
* **Vikaspedia**: content from vikaspedia.in, crawled politely (robots.txt respected, 1 request/s), cited per
  passage.
* **TNAU Crop Production Guide 2020**: TNAU Agritech Portal, cited per page.
* **Evaluation-only data** (not part of the product):
  * DigiGreen Agri STT benchmark transcripts (CC-BY 4.0) as real Hindi and Telugu farmer questions;
  * AI4Bharat IndicTrans2 translations of evaluation queries;
  * relevance grades by an LLM judge (Claude Sonnet).

  See EVAL.md for how each was used.

## 6. Limitations

* All KCC questions are in Latin script, so native-script queries reach the call-centre panel only through
  cross-lingual similarity. Strict scores are lower for Hindi, Marathi and Telugu.
* Crop recognition in Marathi and Telugu is weaker: the right crop is ranked first for 50–64% of such queries.
  This is a model limitation, and calibrating thresholds did not fix it (EVAL.md). Wrong crops only nudge the
  ranking (+0.06 × weight).
* About a third of judged queries have no relevant passage in our reference corpus (coverage, not retrieval).
* Relevance in the call-centre panel is strict (the identical answer text), so equally good answers count as misses.
