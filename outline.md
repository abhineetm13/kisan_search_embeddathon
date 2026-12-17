# Multilingual farmer Q&A search: project outline

Dec 16, 2026 · @abhi

> **Status, 17 Dec:** the plan below is the original outline. The built system is described in
> [README.md](README.md) and evaluated in [EVAL.md](EVAL.md). Main changes from this plan:
> * no crop word list: topic groups and crops are recognised by Param 2 Embedding (kNN over labelled KCC items plus
>   class prototypes);
> * four languages (en, hi, mr, te) plus Roman Hindi;
> * the reference panel shows the best passages in every language;
> * duplicate call-centre cards are folded at display time;
> * FAISS HNSW search;
> * boosts chosen on a dev split;
> * the deadline moved to 8 pm.

## Problem statement fit

BharatGen Embeddathon 2026: a working product for users in India, with **Param 2 Embedding** ([`bharatgenai/Param2-Embedding-1.4B`](https://huggingface.co/bharatgenai/Param2-Embedding-1.4B)) as the only AI model inside it. This is the "Farmer questions" sample statement.

| Rule or criterion | How we meet it |
|---|---|
| Only Param 2 Embedding runs in the product | No LLM, translator, other embedding model, re-ranker or model-based language detector. Script is detected from Unicode ranges. |
| Finds and shows content, writes no new text | Every result is original KCC or reference text. |
| At least two languages | Target: English and Hindi first, then Marathi, Gujarati, Punjabi, Tamil, Telugu. |
| Useful, serves India | Farmers get earlier expert answers in their own language. |
| Works end to end | A small complete path comes before any extra feature. |
| Quality of results | Evaluation below, reported per language. |
| Clearly explained | README and a short evaluation. |

**Deadline:** 17 Dec, 6 pm. API access ends at the same time.

**Submit (one link):** code, README listing every model call, short evaluation, and optionally a live demo.

**To confirm through the Techfest Doubt section:** whether we may self-host the released weights instead of using the emailed API.

## Goal and users

A farmer types a crop problem in their own language and sees, side by side, what Kisan Call Centre (KCC) experts told farmers with similar problems and what authoritative agricultural sources say.

- Farmers: ask in their own language and script, get past expert advice.
- Extension staff and KVK advisers: find precedent answers for a district and season.
- Call-centre agents: speed up repeat questions.

Param 2 covers English and 22 Indian languages. We claim only the languages we test. The model card says Manipuri is weak and reports nothing on Roman-script Indian text.

## Data

KCC query and answer logs from data.gov.in (GODL-India). Full profile: [data_profile.md](data_profile.md).

- Official set: 48.4 M records. Working copy: 17.5 M records, 2017 to 2021, from a Hugging Face mirror (credit both).
- **Questions are almost all Latin script** (99.8%): English plus much romanised Hindi. **Answers are mostly in native scripts.** A farmer's Hindi question therefore matches English stored questions and Hindi answers, which is what a cross-lingual model is for.
- **2017 and 2018 native-script answers are destroyed** (`????`) in the copy. Drop those rows. Take 2022 onwards from the official API when it is up.
- Weather is 46% of calls and goes stale at once. Exclude it, and market prices.
- After filtering: 3.3 M unique question-answer pairs, 1.3 M unique questions.
- Coverage is thin for Assam, Odisha and Kerala answers in native script, and for Malayalam, Odia and Urdu.

**Cleaning:** drop destroyed, empty and very short answers; normalise and deduplicate; strip boilerplate; redact mobile numbers but keep official helplines; fix numeric codes in `QueryType` and `Category`; cap text length.

**Index for the build:** start with about 200,000 to 500,000 deduplicated pairs from 2019 to 2021, sampled across states, crops and query types. Scale up only once the product works.

## Approach

Embeddings, vector arithmetic and counting only.

| Component | Method |
|---|---|
| Embedding | Documents without an instruction; queries with `Retrieve text based on user query.` |
| Retrieval | Dense only (the model gives one dense vector). Separate vectors for question and answer, fused by weighted score. Truncate to 512 dimensions to save memory. |
| Metadata ranking | Reorder by district, state, then national, and by time. Seasonal for pests, newest for schemes. |
| Groups | Start with the KCC crop and query-type labels. Embedding clusters are a later experiment. |
| Follow-up questions | Frequent sibling query types for the same crop, and clarifying chips from the metadata field that best splits the neighbours. |
| Generic information | Separate index of passages from an allowlist of authoritative sources (ICAR, state agricultural universities, KVK advisories), searched with the same query vector at the same time, shown with source, date and link. |

A lexical (BM25) stage is allowed because it is not a model, but it helps little across languages. Add it only if the evaluation shows a gain.

## What the user sees

Every query shows two panels at once: **Call centre results** and **Generic information from authoritative sources**. Both are always shown.

Call centre results:

- **Typical advice:** the answer closest to the centre of the retrieved answers, with the count of similar calls.
- **Similar questions:** three to five original pairs with date, district and crop.
- **Disagreement:** when answers differ, show the variants.
- **Labels:** language of each result and a flag on old answers (all of the 2019 to 2021 data is at least five years old).
- **No close match:** say so, using a similarity threshold set on held-out queries.
- **Feedback:** helpful or not helpful.

Generic information:

- Three to five reference passages in their original text, each with source, date and link.
- It still answers when the call-centre panel has no close match.

A Hindi user may get an answer in another language, since nothing translates. Prefer answers in the query's script, then the user's state.

## Evaluation

There are no gold labels.

- Held-out queries split by duplicate group, so near-copies are not in the index.
- Recall@k and MRR, plus crop and query-type match in the top results.
- The same test queries in English, Hindi and each other claimed language, including Roman-script and misspelled forms, written by hand.
- Coverage test: remove one crop from the call-centre index and check that it reports "no close match" while the generic panel still returns relevant passages.
- Grade the generic panel's top results separately.
- Manual grading by the team of the top five results for 50 to 100 queries.
- Report per language. No second model is used as a judge.

## Risks

- **Old or unsafe pesticide and dose advice:** show date and source on every result, add "check with your local KVK", and filter India's banned pesticides by rule.
- **Personal data:** redact before indexing.
- **Official API unreliable:** build on the mirror; add official data only if it arrives early.
- **Time:** build the core first.

## Build order

1. Filter, clean, deduplicate, hold out test queries. In parallel, collect reference documents for a few major crops (paddy, wheat, cotton) and split them into passages.
2. Embed a sample; check Hindi and Roman-script queries against English questions and reference passages.
3. Retrieval API and a minimal web page with **both panels**, working end to end.
4. Answer vectors, metadata ordering, "no close match".
5. Evaluation and README.
6. If time remains: follow-ups, clusters, more crops, larger index.
