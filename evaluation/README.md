# Evaluation: test queries, product outputs, accuracy results

All results are for the **final product configuration**:
* FAISS search;
* document topics and crops labelled by the Param 2 Embedding classifier;
* crop and topic boosts of 0.02 each, chosen on a dev split;
* duplicate cards folded, and one passage per document per language.

The outputs are produced by the same `Index.search()` the app uses. Everything was regenerated with
`pipeline/eval/run_eval.sh` (log: `results/run_eval_log.txt`). Methods and discussion are in [../EVAL.md](../EVAL.md).

## Contents

| Folder / file | What |
|---|---|
| `queries/eval_100.jsonl` | 40 English and 30 Roman-Hindi held-out KCC questions (with the known answer's question groups), and 10 Vikaspedia FAQ headings each in Hindi, Marathi and Telugu |
| `queries/native_590.jsonl` | the same 40 English KCC questions machine-translated to hi, mr, te (IndicTrans2, evaluation only); 100 Hindi and 100 Telugu **real farmer questions** (DigiGreen Agri STT transcripts, CC-BY 4.0) with English translations; 30 Roman-Hindi queries |
| `queries/crosslingual_46.jsonl` | titles and headings of Vikaspedia pages that exist in several languages (cross-language check) |
| `queries/dev_split_305.jsonl` | dev split of held-out KCC questions, used **only** to choose boost weights (never reported as a result) |
| `queries/topic_check_200_cards.jsonl` | 200 random call-centre cards, used to check topic labels |
| `outputs/outputs_eval_100.jsonl`, `outputs/outputs_native_590.jsonl` | **product output per query**: detected topics and crops, the top-5 call-centre cards (question, crop, calls, folded duplicates, first answer) and the reference panel (best passages per language) |
| `results/native_report.json`, `results/eval_100_report.json` | per-language metrics, plain similarity vs tuned |
| `results/reference_panel_judged_report.{json,txt}` | reference-panel precision and hit rate from graded relevance |
| `results/keyword_baseline_report.json`, `results/keyword_baseline_comparison.md` | keyword search (BM25) on the same queries, compared with the product |
| `results/crosslingual_report.json`, `results/topic_check_report.txt`, `results/eval_100_examples.txt` | cross-language check; topic-label accuracy; readable examples |
| `judgments/reference_panel_grades.jsonl`, `judgments/pool_pairs.jsonl`, `judgments/panels_shown.json` | 2,087 graded (query, passage) pairs, their texts, and which passages each configuration showed |
| `judgments/topic_check_judged.jsonl` | independent topic labels for the 200 cards |

## Languages tested

English, Hindi (Devanagari and Roman script), Marathi and Telugu. Queries come from KCC call logs and from real
farmer speech transcripts. Hindi, Marathi and Telugu versions of the KCC questions are machine-translated.
Documents are KCC questions and answers (English, Roman Hindi, Hindi, Marathi, Telugu) and Vikaspedia passages in
all four languages plus TNAU passages in English.

## Results (final configuration)

### Call-centre panel: is the known answer shown?

The same 40 held-out questions are used in every language. A known answer is a question group that gave the
identical answer text, which makes these strict lower bounds.

| Query language | Known answer at rank 1 | In top 5 | In top 10 | MRR | Share of top-5 cards with the right crop |
|---|---:|---:|---:|---:|---:|
| English | 0.25 | 0.43 | 0.50 | 0.32 | 0.60 |
| Hindi (machine-translated) | 0.20 | 0.30 | 0.43 | 0.25 | 0.30 |
| Marathi (machine-translated) | 0.15 | 0.30 | 0.30 | 0.21 | 0.27 |
| Telugu (machine-translated) | 0.15 | 0.25 | 0.40 | 0.21 | 0.28 |
| Roman Hindi (13 with a known answer) | 0.00 | 0.15 | 0.15 | 0.06 | 0.36 |

**Real farmer questions against their English translation** (100 each). This measures how stable the results are
across language:

| | Same top-5 cards | Same reference panel | Same crop detected | Same topic detected |
|---|---:|---:|---:|---:|
| Hindi | 0.42 | 0.40 | 0.73 | 0.81 |
| Telugu | 0.25 | 0.27 | 0.60 | 0.84 |

### Comparison with keyword search (BM25)

`pipeline/eval/keyword_baseline.py` ranks the same cards and passages with BM25 (no model; words split at spaces and
punctuation in any script, no stemming) and passes its results through the same display rules. Only the ranker
differs. Same queries and labels as above; results in `results/keyword_baseline_report.json`.

| Query language | Keyword (BM25) top 5 / MRR | Param 2, plain top 5 / MRR | **Param 2, final** top 5 / MRR | Keyword: no card found |
|---|---|---|---|---|
| English | 0.33 / 0.24 | 0.42 / 0.32 | **0.42 / 0.32** | 0.00 |
| Hindi | 0.03 / 0.01 | 0.30 / 0.24 | **0.30 / 0.25** | 0.90 |
| Marathi | 0.03 / 0.01 | 0.30 / 0.20 | **0.30 / 0.21** | 0.90 |
| Telugu | 0.03 / 0.01 | 0.28 / 0.20 | **0.25 / 0.21** | 0.90 |
| Roman Hindi | 0.00 / 0.03 | 0.15 / 0.06 | **0.15 / 0.06** | 0.00 |

| Real farmer questions vs their English translation | Keyword: same top-5 cards / same panel | **Param 2, final**: same top-5 cards / same panel |
|---|---|---|
| Hindi | 0.00 / 0.00 | **0.42 / 0.40** |
| Telugu | 0.00 / 0.00 | **0.25 / 0.27** |

| Vikaspedia FAQ heading: own page in the panel | Keyword (BM25) | Param 2, plain | **Param 2, final** |
|---|---|---|---|
| Hindi | 1.00 | 0.90 | **0.90** |
| Marathi | 1.00 | 0.80 | **0.80** |
| Telugu | 0.40 | 0.50 | **0.40** |

* **Across scripts, keyword search fails.** All call-centre questions are in Latin script, so it finds no card at
  all for 90% of Hindi, Marathi and Telugu questions, and real farmer questions share none of their results with
  their English translation. Param 2 finds the known answer for 25–30% of them.
* **In English, Param 2 is better** (known answer in the top 5 for 43% against 33%).
* **Keyword search wins when the words match exactly in the same language:** a Hindi or Marathi FAQ heading finds
  its own page 100% of the time, against 90% / 80% for Param 2. The panel shows passages in all four languages,
  so Param 2 spends some of its slots on other languages.

### Reference panel: graded relevance

The panel shows the best 2 passages in each of en, hi, mr, te. The evaluation used 90 queries: 20 each in English,
Hindi and Telugu (the Hindi and Telugu ones are real farmer questions), 20 machine-translated Marathi and 10 Roman
Hindi.

Every passage shown was graded 0, 1 or 2 by an LLM judge (Claude Sonnet, evaluation only). A correct passage in
another language counts as relevant. For queries without a relevant passage in the panel, passages ranked 3–6 in
each language were also graded. **67% of queries have a relevant passage somewhere in our corpus** ("answerable");
the rest are corpus gaps.

| | plain similarity | **final** |
|---|---:|---:|
| Answerable queries with at least one relevant passage in the panel | 0.68 | **0.78** |
| …with the relevant passage in the query's own language | 0.47 | 0.47 |
| First passage shown is relevant (answerable queries) | 0.42 | 0.48 |
| Share of shown passages that are relevant (answerable queries) | 0.18 | 0.20 |

By query language, answerable queries only (at least one relevant passage in the panel, final configuration):
English 0.79, Hindi 0.82, Marathi 0.80, Telugu 0.73, Roman Hindi 0.75.

### Topic labels of documents (200 random cards; labels by an independent LLM judge)

| Topic source | Agreement with judge |
|---|---:|
| Call centre's own query type | 0.79 |
| **Param 2 Embedding classifier on question + answer (used)** | **0.85** |

### Cross-language matching (46 queries)

When only the target language's passages are ranked, a page's translation comes first for 60–100% of language
pairs. That is about as good as same-language matching.

## Notes on the evaluation data

* **IndicTrans2 machine translation** (queries and English glosses) and the **LLM relevance judge** were used only
  to build evaluation data; the product uses only Param 2 Embedding.
* **Judges read most passages in full.** For some of the last pairs they judged on the first 300–450 characters.
  An earlier skim-read pass and a full-read pass agreed on 96% of relevant/not-relevant calls.
* **Strict call-centre relevance counts only the identical answer text,** so equally good answers count as misses.
* **Small samples.** Per-language sets have 13–40 queries with a known answer, so differences of a few points are
  within noise.
