Multilingual farmer Q&A search: project outline
Dec 16, 2026 · @abhi
Goal and users
A search tool where a farmer types a crop problem in any of the 22 languages, in native or Roman script, and sees what Kisan Call Centre (KCC) experts told farmers with similar problems. It uses only a multilingual embedding model: no generative model runs at query time, and no new data is created.
- Farmers: ask in their own language and script, get past expert advice.
- Extension staff and KVK advisers: a quick way to find precedent answers for a district and season.
- Call-centre agents: a lookup that speeds up repeat questions.
Data
The core dataset is the KCC query and answer log, published on data.gov.in and hosted by ICAR at KCC-Chakshu. Records carry season, crop, query type, question, answer, location and date. Check the exact fields of each release.
- Script reality: published analyses describe the text as code-mixed and misspelled, with local-language calls often typed in English letters. How much is in native script is unconfirmed, so the first task is a script audit by state.
- Cleaning: remove duplicates, strip boilerplate from answers, redact personal details, and keep the structured crop and query-type fields as labels.
- Reference text for the generic panel: ICAR and agricultural university packages of practices and KVK advisories. Other Indic corpora are also candidates: Sangraha, IndicCorp, Wikipedia and FineWeb-2. Each would be filtered to agriculture by embedding similarity and a source allowlist, and shown as snippets with a source link.
Approach
Every component uses embeddings, vector arithmetic or simple counting. None needs a second model.
Component
Method
Retrieval
Hybrid: dense plus sparse first stage, multi-vector re-rank. Separate vectors for the question and the cleaned answer, fused by weighted score.
Groups (crop, category)
To be decided: how groups are made, and how records and queries are assigned to them. See the open decision below the table.
Metadata ranking
Re-rank with geography (district, state, zone, national) and time. Time rule depends on query type: seasonal for pests, recent for prices and schemes.
Generic advice
Separate index of reference passages, searched for every query and shown in its own panel beside the call-centre results. A similarity threshold calibrated on held-out queries is used only to tell the user when the call-centre panel has no close match.
Follow-up questions
Retrieval only: frequent sibling query types for the same crop, stored questions nearest to each answer sentence, and clarifying chips from the metadata field that best splits the neighbours.
Open decision: groups. How to form groups, how to classify the stored data into them, and how to classify an incoming query are all still to be decided. The rest of the design works with any grouping. Ideas to compare later: the KCC crop and query-type labels, clusters found in the embeddings, or a mix of both, with group-aware retrieval and confirm-chips for ambiguous queries.
What the user sees
Results are built from the original text only, since nothing can rewrite it.
Every query shows two panels side by side: Call centre results and Generic information. Both are always shown. The generic panel lists reference passages, each with its source, date and a link.
- Typical advice: the answer closest to the centre of the retrieved answers, with the count of similar calls behind it. Optionally, the sentences supported by the most answers.
- Similar questions: three to five original question and answer pairs, each with date, district and crop.
- Disagreement: when answers conflict, say so and show the variants.
- Labels: language of each result, and a flag on old answers.
- Feedback: a helpful or not-helpful control, which gives real relevance labels later.
Evaluation
There are no gold relevance labels, so use layered checks.
- Held-out real queries: split by time and by duplicate cluster, so near-copies never leak into the index.
- Retrieval metrics: Recall@k and MRR on paraphrase clusters, crop and query-type match in the top results, and answer-agreement nDCG judged by a different embedding model.
- Robustness: Romanized, misspelled and code-mixed variants of real test queries.
- Coverage test: remove one crop entirely from the index and check that the call-centre panel reports no close match while the generic panel still returns relevant passages.
- Human review: extension staff grade the top five results for 200 to 300 queries, stratified by language, crop and query type.
- Reporting: per language and per slice, never one average.
Risks and build order
Pesticide and dose advice is the main risk, so every result shows its date and source, plus a note to check with the local KVK. India's banned-pesticide list is used as a rule-based release gate.
1.  Script and language audit of the KCC data.
2.  Cleaning, deduplication and the held-out test split.
3.  Retrieval with the hybrid pipeline and ablations on question versus answer vectors.
4.  Metadata re-ranking.
5.  Group detection and group-aware retrieval.
6.  Generic reference index and the side-by-side display.
7.  Follow-up suggestions and the user interface.
