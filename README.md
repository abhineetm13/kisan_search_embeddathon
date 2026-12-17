# Kisan Search

**Multilingual farmer question search built only on BharatGen Param 2 Embedding.**
BharatGen Embeddathon 2026 (Techfest, IIT Bombay), problem statement 1.

| | |
|---|---|
| **Problem statement** | Farmers ask the same practical questions again and again (pests, fertiliser doses, sowing, schemes), in their own language and script. Good answers already exist, in Kisan Call Centre (KCC) logs and in authoritative sources such as Vikaspedia, but they sit in different languages and are hard to search. |
| **What we built** | A search page: a farmer types a question in English, Hindi, Marathi, Telugu or Roman-script Hindi and sees (1) the closest questions farmers already asked the Kisan Call Centre, with the answers they got, and (2) the most relevant passages from Vikaspedia and the TNAU Crop Production Guide **in every language**, so a Telugu question also surfaces Hindi, Marathi and English material. |
| **Intended users** | Farmers; Kisan Call Centre agents and agricultural extension workers who answer farmers' questions. |
| **Languages tested** | Queries: English, Hindi (Devanagari and Roman script), Marathi, Telugu. Documents: English, Hindi, Marathi, Telugu. |
| **AI models in the product** | **Only Param 2 Embedding** (`param2-embedding`, through the event API). No LLMs, no other embedding models, no re-rankers. Everything after embedding is vector arithmetic and simple, documented rules. |

Contents: [1. How it works](#1-how-it-works) · [2. Every model call](#2-every-model-call) ·
[3. Results](#3-results-and-languages-tested) · [4. Setup and running](#4-setup-and-running) ·
[5. Repository layout](#5-repository-layout) · [6. Data and licences](#6-data-and-licences) ·
[7. Limitations](#7-limitations)

---

## 1. How it works

The work is split in two. **Offline**, once before serving, the pipeline cleans the data, embeds every document
with Param 2 and builds the indexes and the classifier. Its results are files in `data/demo/`. **Online**, for
each query, the server makes **one** Param 2 call to embed the query. Everything else is a lookup in the prepared
files.

### Topics and crops

Every query and every document gets up to 3 **topics** and up to 3 **crops** from a fixed list in
[`pipeline/taxonomy.json`](pipeline/taxonomy.json). The list is short and broad on purpose: it is used to nudge the
ranking and to let the user filter, not as a fine-grained ontology. Adding a topic or crop means adding one entry
(a description, or names in 5 scripts) and rebuilding the classifier; no documents need relabelling by hand.

**10 topics.** Each has a description that is embedded as its prototype, and a mapping from the call centre's own
query types, which gives the labelled training items:

| id | Topic | Covers |
|---|---|---|
| `pests_diseases` | Pests and diseases | insects, caterpillars, borers, sucking pests, termites, fungal, bacterial and viral diseases, leaf spots, wilting and rotting, and how to control them with sprays or bio-pesticides. |
| `weeds` | Weeds | controlling grasses and broad-leaf weeds, herbicides and weedicides, pre-emergence and post-emergence sprays, hand weeding. |
| `nutrients_growth` | Nutrients, fertilisers and crop growth | fertiliser doses such as urea, DAP and potash, micronutrients like zinc and boron, nutrient deficiency, yellowing, poor growth, flowering and fruit setting, growth promoters, soil testing, manure, compost and organic farming. |
| `seeds_sowing` | Seeds, varieties and sowing | improved and high-yielding varieties, where to get seed, seed rate, seed treatment, sowing and planting time, spacing, nursery raising, field preparation and planting material. |
| `irrigation_care` | Irrigation and crop care | when and how much to water, drip and sprinkler irrigation, pruning and training of trees, intercultural operations, general crop management practices, mulching and farm machinery. |
| `harvest_storage` | Harvest, storage and processing | when and how to harvest, drying, grading, storing grain safely, storage pests, cold storage, packaging, processing and value addition. |
| `schemes` | Government schemes and subsidies | PM-Kisan instalments, registration and eKYC, subsidies on equipment, seeds and solar pumps, farmer registration portals, training programmes and how to apply. |
| `credit_insurance` | Credit and insurance | crop insurance and claims (PMFBY), Kisan Credit Card, farm loans, loan waiver, bank interest and repayment. |
| `market` | Market and prices | mandi rates, selling produce, minimum support price (MSP), government procurement centres, e-NAM and marketing. |
| `livestock_allied` | Livestock, fisheries and allied activities | cows, buffaloes, goats, sheep and poultry, dairy, animal diseases, feed and breeding, fish farming and ponds, beekeeping and mushroom cultivation. |

A query that fits none of these (for example about the weather) gets no topic.

**60 crops**, common crops in the KCC logs, each named in English, Hindi, Roman Hindi, Marathi and Telugu:
Paddy (Dhan), Wheat, Cotton (Kapas), Chillies, Bengal Gram (Gram/Chick Pea/Kabuli/Chana), Onion, Mustard, Tomato, Groundnut (pea nut/mung phalli), Brinjal, Mango, Sugarcane (Noble Cane), Potato, Maize (Makka), Cumin, Green Gram (Moong Bean/ Moong), Apple, Bhindi(Okra/Ladysfinger), Soybean (bhat), Garlic, Black Gram (urd bean), Pea (Vegetable), Pigeon pea (red gram/arhar/tur), Citrus, Coconut, Banana, Cucumber, Bottle Gourd, Sesame (Gingelly/Til)/Sesamum, Papaya, Bitter Gourd, Pearl Millet (Bajra/Bulrush Millet/Spiked Millet), Guava, Cauliflower, Watermelon, Coriander, Pomegranate, Lemon, Mentha, Guar, Castor (Rehri, Rendi, Arandi), Sorghum (Jowar/Great Millet), Pumpkin, Lentil (Masur), Turmeric, Barseem, Pointed Gourd, Ginger, Marigold, Cowpea (Vegetable), Mushroom, Ridge Gourd, Drum Stick, Radish, Orange, Cabbage, Jack Fruit, Beans, Capsicum, Jasmine. Questions about any other crop get "other crop", and general questions get "no crop".

### 1.1 Offline: build once (`pipeline/`)

```
 KCC call logs 2019-21 ─ clean ─ exact dedup ─ 40k pool ─ embed ─ near-duplicate merge ─ 10k question groups ─┐
 Vikaspedia en/hi/mr/te + TNAU PDF ─ chunk into passages ─ embed ──────────────────────────── 19.8k passages ─┤
 taxonomy.json (10 topics, 60 crops) + labelled KCC texts ─ embed ─ classifier ─ topic/crop label per document ┤
                                                                                                              ▼
                     data/demo/: texts, vectors, FAISS indexes, classifier, document labels, boost weights, floors
```

1. **Clean the KCC logs** (`clean_kcc.py`). Drop weather, market-price, garbled (`????`), very short and very long
   rows. Strip agent boilerplate and greetings and mask mobile numbers (`privacy.py`). Collapse exact duplicates
   by a normalised key, and hold out 3,000 questions for testing.
2. **Merge near-duplicate questions** (`dedup_questions.py`). Questions are clustered on their Param 2 vectors
   (leader clustering at cosine ≥ 0.96, only between questions with compatible crops). A *question group* keeps
   all its variants, answers, states and call counts. 10,000 groups form the demo corpus (`select_demo.py`).
3. **Build the reference corpus** (`vk_crawl.py`, `chunk_refs.py`, `tnau.py`). Pages are split along their
   headings into passages of at most 1,100 characters. Each passage is embedded as *document title + heading +
   text*, so it keeps its context. TNAU passages are titled with their crop chapter, taken from the PDF's
   large-type chapter titles.
4. **Build the topic and crop classifier** (`classify.py`, `build_classifier.py`). It uses no word lists, so it
   works across scripts, transliteration and spelling variants as far as the embeddings do. It stores:
   * a bank of 71k labelled vectors: 40k KCC questions, 30k KCC answers including Telugu and Marathi ones, and
     real weather questions labelled "other";
   * one prototype per class: the topic's description, or the crop's names in 5 scripts.

   **Every document is labelled with this classifier** (cards from question + answer, passages from their text),
   so new documents need no metadata.
5. **Tune and calibrate** (`tune_boosts.py`, `chance_floor.py`). The two boost weights (crop 0.02, topic 0.02)
   were chosen on a *dev split* of held-out KCC questions, never on the evaluation queries. The "weak match" floor
   is the 99th percentile of query-to-random-document similarity, computed without labels.
6. **Index.** All vectors are L2-normalised and put in FAISS HNSW indexes (float16, CPU), one for the
   call-centre cards and one per passage language. They are built on the server's first start.

### 1.2 Online: per query (`app/server.py`, `pipeline/search.py`)

```
 query ─ Param 2 (1 call, cached) ─ query vector ─┬─ classifier ─ query topics / crops ───────┐
                                                  └─ FAISS: top 300 cards, top passages ──────┤
                                                                                              ▼
                  score = similarity + crop / topic boost ─ fold duplicates ─ call-centre panel + reference panel
```

1. **Embed the query.** One API call, with the query instruction. A repeated query is served from a cache.
2. **Recognise topics and crops.** The same vector goes to the classifier. Each class gets two scores, averaged: a
   **kNN vote** (class shares among the 30 nearest bank items) and a **prototype score** (a softmax over
   similarity to each class prototype). A crop is assigned only if it beats "no crop" and "other crop" as the
   most likely class. A topic needs a minimum score calibrated on held-out questions. Up to 3 of each are kept
   ("fertilizer dose for wheat and mustard").
3. **Retrieve and re-score.** FAISS returns the 300 most similar cards (and passages per language). Each gets a
   small bonus when its topic or crop matches the query's:

   ```
   score(document) = cosine similarity(query, document)
                   + 0.02 × w_crop(crop of the document)        # crop boost
                   + 0.02 × w_topic(topic of the document)      # topic boost
   ```

   * Each document has one crop and one topic label (step 4 of 1.1), or none.
   * `w_crop(c)` is the query's weight for crop `c`: **1** for the query's most likely crop; for a second or third
     crop, its score divided by the first crop's score (between 0.5 and 1); **0** if `c` is not among the query's
     crops or the document has no crop. `w_topic` is the same for topics.
   * So a document can gain at most 0.04: the boost only reorders documents whose similarities are within 0.04 of
     each other, favouring the right crop and topic among near-equal matches. It cannot lift a document above one
     that is more than 0.04 more similar.
   * 0.02 and 0.02 are the smallest weights within 0.002 MRR of the best on the dev split (`tune_boosts.py`).
   * If the user picks topics or crops themselves (step 5), those replace the detected ones with weight 1.
4. **Build the two panels.**
   * Call-centre panel: cards whose questions are near-identical (≥ 0.93), or that gave the same main answer, are
     folded into one card ("also asked as …").
   * Reference panel: at most 2 passages per language and one per document.

   Answers in the query's language come first. Answers with no usable advice (only a masked number, a referral or
   a few words) are dimmed and listed last. Results below the chance floor are tagged "weak match".
5. **Let the user refine.** The detected topics and crops appear as editable chips. The user can remove them or
   add any of the 10 topics and 60 crops, and the results update with no new model call. A selected crop lists
   documents with that crop first; a selected topic gets the normal topic boost.

## 2. Every model call

All calls go to `POST https://api-3cf4b59f.bharatgen.com/v1/embeddings` with `{"model": "param2-embedding", ...}`,
in batches of 64 (`pipeline/embed/embed_api.py`). *Documents* are sent without an instruction. *Queries* are sent with
`"instruction": "Retrieve text based on user query."`.

| What | Texts | Instruction | Used for |
|---|---:|---|---|
| **Live query** (`app/server.py`) | **1 per new query** | query | both panels and classification (cached: a repeated query costs no call) |
| KCC question pool (the 10k demo cards reuse their lead question's vector) | 40,000 | none | index, near-duplicate merge, classifier bank |
| KCC demo answers | 10,000 | none | classifier bank |
| KCC Telugu + Marathi answers | 20,000 | none | classifier bank (native script) |
| Real KCC weather questions | 1,318 | none | classifier bank ("other" class) |
| Topic and crop prototypes (descriptions; names in 5 scripts) | 452 | none | classifier |
| Reference passages: Vikaspedia en/hi + TNAU | 9,812 | none | reference panel |
| Reference passages: Vikaspedia mr/te | 10,000 | none | reference panel |
| Held-out KCC test questions | 3,000 | none | classifier thresholds, near-duplicate check |
| Dev-split questions | 305 | query | choosing the boost weights |
| Calibration queries (KCC + real hi/te farmer questions, not evaluation) | 1,800 | query | chance floors |
| Evaluation queries (100 + 46 cross-language + 590 native-script) | 736 | query (the 100 also without) | evaluation only |
| Classification-instruction experiment | ~3,200 | "classify" instruction | experiment, not used in the product |

## 3. Results and languages tested

Full methods and tables: [EVAL.md](EVAL.md). Test queries, the product's output for every query and all result
files: [evaluation/](evaluation/). All numbers are for the final configuration.

**Languages tested:** queries in English, Hindi (Devanagari and Roman script), Marathi and Telugu; documents in
English, Hindi, Marathi and Telugu. Queries come from held-out KCC questions, their IndicTrans2 machine
translations (evaluation only), Vikaspedia FAQ headings, and **real Hindi and Telugu farmer questions** (DigiGreen
Agri STT transcripts).

**Call-centre panel**: is the call centre's own answer to a held-out question shown? (40 questions per language;
strict: only the identical answer text counts, so these are lower bounds.)

| Query language | Known answer at rank 1 | in top 5 | in top 10 | MRR |
|---|---:|---:|---:|---:|
| English | 0.25 | 0.43 | 0.50 | 0.32 |
| Hindi | 0.20 | 0.30 | 0.43 | 0.25 |
| Marathi | 0.15 | 0.30 | 0.30 | 0.21 |
| Telugu | 0.15 | 0.25 | 0.40 | 0.21 |
| Roman Hindi (13) | 0.00 | 0.15 | 0.15 | 0.06 |

**Against simple keyword search** (BM25 over the same cards and passages, same display rules;
`pipeline/eval/keyword_baseline.py`). Known answer in the top 5: English 0.33 for keywords against **0.43**;
Hindi, Marathi and Telugu 0.03 against **0.25–0.30**, because keyword search finds no card at all for 90% of
native-script questions (all KCC questions are in Latin script). Keyword search does better on Hindi and Marathi
FAQ headings, which use the exact words of their own page (1.00 against 0.90 / 0.80). Full table:
[evaluation/README.md](evaluation/README.md#comparison-with-keyword-search-bm25).

**Reference panel**: 90 queries (20 each in English, Hindi, Marathi, Telugu, 10 Roman Hindi; the Hindi and Telugu
ones are real farmer questions), 2,087 (query, passage) pairs graded by an LLM judge (evaluation only). A correct
passage in another language counts as relevant. 67% of queries have a relevant passage somewhere in our corpus;
for those:

| | plain similarity | **final** |
|---|---:|---:|
| At least one relevant passage in the panel | 0.68 | **0.78** |
| First passage shown is relevant | 0.42 | **0.48** |

At least one relevant passage, by query language (final): English 0.79, Hindi 0.82, Marathi 0.80, Telugu 0.73,
Roman Hindi 0.75.

**Other checks**
* **Same results across languages:** real Hindi farmer questions and their English translations share 42% of the
  top-5 call-centre cards (Telugu 25%), and the same topic is detected for 81–84%.
* **Topic labels:** on 200 random call-centre cards, the embedding classifier agrees with an independent judge 85%
  of the time, against 79% for the call centre's own query-type field.
* **Cross-language matching:** a Vikaspedia page's translation is ranked first for 60–100% of language pairs.
* **Speed:** FAISS HNSW returns the same top 5 as exact search for 98.8% of queries, 10× faster (4.3 ms against
  43 ms per query, one CPU thread). Index size is 421 MB.

## 4. Setup and running

Everything runs on a CPU; no GPU and no local model are needed. Tested with Python 3.12 on Linux.

### 4.1 Install

```bash
git clone https://github.com/abhineetm13/kisan_search_embeddathon.git
cd kisan_search_embeddathon
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

### 4.2 API key

The key is never stored in the repository. Give it in any of these ways (checked in this order,
`pipeline/apikey.py`):

```bash
export PARAM_API_KEY='<your key>'                  # 1. the key itself, in an environment variable
export PARAM_KEY_FILE=/path/to/key_file            # 2. a file that holds the key
# 3. or save the key as ./bharatgen_param2_embed in the repository root (git-ignored)
```

`PARAM_API_URL` overrides the endpoint if needed.

### 4.3 Data

The repository includes all **text** data (`data/demo/`, ~63 MB): the 10,000 call-centre cards, 19,812 reference
passages, the classifier's labelled texts and prototypes, the document labels and the tuned settings. Vectors
(~430 MB) are not in the repository. Compute them once with the API (~95k texts, CPU only, resumable):

```bash
bash pipeline/embed/embed_all.sh     # embeds the texts, then builds the classifier (data/demo/*.npy, data/demo/cls/*.npy)
```

### 4.4 Run the demo

```bash
python3 app/server.py --port 8000          # open http://127.0.0.1:8000   (--host 0.0.0.0 to serve on a network)
```

The first start builds the FAISS indexes once, in `data/demo/faiss/`; later starts load them in seconds. Each new
query makes one API call. `SEARCH_BACKEND=exact` uses brute-force search instead of FAISS.

HTTP API: `GET /api/search?q=<query>&k=5&per_lang=2[&topics=a|b][&crops=c]`, `GET /api/taxonomy`,
`GET /api/health`.

### 4.5 Rebuild from raw data (optional)

The text in `data/demo/` was produced by these steps, in order. KCC raw data: Hugging Face mirror
`AnmolNimmala0/kcc-farmer-query-transcripts` (from data.gov.in), as parquet files in `data/raw_kcc/`. Only
`dedup_questions.py` uses a GPU (PyTorch, for the 40k × 40k similarity).

| Stage | Command |
|---|---|
| crawl Vikaspedia, one language per process | `cd data/refs_raw && python ../../pipeline/prepare/vk_crawl.py en` (also `hi`, `mr`, `te`); TNAU PDF saved as `data/refs_raw/tnau_agriculture.pdf` |
| chunk reference passages | `python pipeline/prepare/chunk_refs.py data/refs_raw data/demo/refs_chunks.parquet`; `python pipeline/prepare/chunk_refs.py data/refs_raw data/demo/refs_chunks_mrte.parquet --langs mr,te --no-tnau` |
| clean KCC, hold out test questions | `python pipeline/prepare/clean_kcc.py data/raw_kcc data/index` |
| demo-sized candidate pool | `python pipeline/prepare/make_pool.py data/index data/demo 40000` |
| embed pool and test questions | `python pipeline/embed/embed_api.py data/demo/pool.parquet text_clean data/demo/emb_pool.npy` (same for `test.parquet` → `emb_test.npy`) |
| near-duplicate merge | `python pipeline/prepare/dedup_questions.py data/demo --thr 0.96` |
| pick the demo corpus | `python pipeline/prepare/select_demo.py data/index data/demo experiments/handwritten_queries.json 10000` |
| classifier texts | `python pipeline/prepare/prep_classify.py data/raw_kcc data/demo`; `python pipeline/prepare/add_bank_answers.py data/index data/demo` |
| embed the rest, build the classifier | `bash pipeline/embed/embed_all.sh` |
| boost weights (dev split), chance floors | `python pipeline/build/tune_boosts.py prep data/index data/demo`, then `RETUNE=1 bash pipeline/embed/embed_all.sh` |
| all evaluations | `bash pipeline/eval/run_eval.sh` (needs the evaluation query vectors; scripts in `pipeline/eval/`) |

## 5. Repository layout

| Path | What |
|---|---|
| `app/server.py`, `app/static/index.html` | demo server (Python standard library + the search core) and the search page |
| `pipeline/` | shared modules used by the app and the steps below: `search.py` (search core: FAISS indexes, classifier, boosts, folding duplicates, panels), `classify.py`, `taxonomy.json` (10 topics, 60 crops), `textlang.py`, `answer_quality.py`, `relevance.py`, `privacy.py` (mobile-number mask), `tnau.py`, `apikey.py` |
| `pipeline/prepare/` | offline data steps: crawl, chunk, clean, candidate pool, near-duplicate merge, demo corpus, classifier texts |
| `pipeline/embed/` | the only model use: Param 2 Embedding calls (`embed_api.py`), and `embed_all.sh` for all demo vectors |
| `pipeline/build/` | classifier and document labels, boost weights (dev split), chance floors |
| `pipeline/eval/` | evaluation scripts and `run_eval.sh` |
| `data/demo/` | text data for the demo (vectors are computed locally) |
| `evaluation/` | test queries, product outputs, accuracy results, relevance judgments |
| `EVAL.md` | evaluation methods, full tables, negative results, disclosures |
| `experiments/` | one-off analyses and negative results (see its README) |

## 6. Data and licences

* **KCC call logs**: Government of India, Open Government Data (data.gov.in), via its Hugging Face mirror.
  Every number in mobile format is masked ("[mobile number removed]"), including officers' numbers given in
  answers, since a work mobile cannot be told from a private one (`pipeline/privacy.py`). Toll-free numbers, short
  codes and landlines with an area code are not in mobile format, so helplines are kept. The vectors were computed
  before the stricter mask was applied, so 54 of the embedded texts (31 answers, 22 Telugu / Marathi answers, 1 held-out question)
  differ from the released text only by a masked number.
* **Vikaspedia** (vikaspedia.in): crawled politely (robots.txt respected, 1 request/s); every passage keeps its
  source URL.
* **TNAU Crop Production Guide 2020** (TNAU Agritech Portal): every passage keeps its page number.
* **Evaluation-only data** (not part of the product): DigiGreen Agri STT benchmark transcripts (CC-BY 4.0) as real
  Hindi and Telugu farmer questions; AI4Bharat IndicTrans2 translations of evaluation queries; relevance grades and
  topic labels from an LLM judge (Claude Sonnet). See EVAL.md §6.

## 7. Limitations

* All KCC questions are in Latin script, so native-script queries reach the call-centre panel only through
  cross-lingual similarity; scores for Hindi, Marathi and Telugu are lower than for English.
* Crop recognition is weaker in Marathi and Telugu: the right crop is ranked first for 50–64% of such queries
  (86% in English). This is a property of the embeddings; calibration did not fix it (EVAL.md §4). A wrong crop
  only adds 0.02 to a score, so it nudges the ranking but cannot dominate it, and the user can correct it.
* About a third of judged queries have no relevant passage in our reference corpus (coverage, not retrieval).
* The call-centre relevance metric is strict (identical answer text), so equally good answers count as misses.
* The demo corpus is a 10,000-card sample of KCC 2019–21.
