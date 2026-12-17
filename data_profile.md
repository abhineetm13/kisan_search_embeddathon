# Kisan Call Centre data: profile

Profiled on prajna, 16 Dec 2026. Scripts and full numbers: `prajna:~/work/kcc_profile/` (`profile.py`, `profile.json`).

## Sources

| | Official | Copy profiled |
|---|---|---|
| Where | data.gov.in, resource `cef25fe2-9231-4128-8aec-2c948fedd43f` | Hugging Face `AnmolNimmala0/kcc-farmer-query-transcripts` |
| Records | 48,355,671 (last updated 1 Nov 2026) | 17,510,104 (36%) |
| Years | at least up to 2023 (full range not checked) | 2017 to 2021 only |
| Size | not published | 1,033 Parquet files, about 0.83 GB on disk |
| Publisher / licence | Ministry of Agriculture and Farmers Welfare; GODL-India | community copy, card not available |

The official API gives 10 rows per request with the public sample key. With a personal key it returned HTTP 502 on 16 Dec, so its page size is still unknown.

## Columns

| Column | Contents | Missing |
|---|---|---|
| `QueryText` | farmer's question, as typed by the call agent | 0.02% |
| `KccAns` | answer given | 0.55% empty |
| `StateName`, `DistrictName`, `BlockName` | 28 states/UTs, 585 districts, 5,899 blocks | 0 to 0.6% |
| `_StateCD`, `_DistrictCd` | location codes | 0 |
| `CreatedOn`, `_Year`, `_Month` | time of call | 0 |
| `Sector`, `Category`, `Crop` | 5, 23 and 299 distinct values | 0 to 1.3% |
| `QueryType` | 71 distinct values | 0.06% |
| `Season` | Kharif, Rabi, Jayad | **77%** |
| `KCCCallID` | call ID, **not unique** (61% repeat) | 0 |

`Sector`, `Category` and `QueryType` contain stray numeric codes (`256`, `418`, `187`, `1`) and tabs around some values.

## Language and script

**Questions:** 99.8% Latin script, no native script. A mix of English (often ungrammatical) and romanised Hindi such as "dhan ki fasal me tana bedhak keet laga hai"; the share of each is not measured.

**Answers:**

| Class | Share |
|---|---|
| Native Indian script | 47.7% |
| **Destroyed (stored as `????`)** | **33.7%** |
| Latin script | 17.9% |
| Empty or other | 0.7% |

Native script by share of all answers: Devanagari 35.5%, Gurmukhi 3.6%, Gujarati 3.0%, Tamil 2.3%, Telugu 2.0%, Bengali-Assamese 0.9%, Kannada 0.8%. Odia, Malayalam and Urdu are under 0.1%.

**The damage is by year.** 76.5% of 2017 and 80.1% of 2018 answers are destroyed, with no native text left. 2019 to 2021 are intact (83 to 86% native). Whether the official source has 2017 and 2018 intact is not yet checked.

States with mostly Latin answers: Assam, Odisha, Kerala, Jammu and Kashmir, Karnataka, Nagaland, Manipur.

## Coverage

| Year | Records | | State | Records |
|---|---|---|---|---|
| 2017 | 4.18 M | | Uttar Pradesh | 2.74 M |
| 2018 | 3.37 M | | Rajasthan | 2.43 M |
| 2019 | 4.65 M | | Maharashtra | 1.93 M |
| 2020 | 2.63 M | | Madhya Pradesh | 1.63 M |
| 2021 | 2.68 M | | Haryana | 1.37 M |
| | | | Punjab | 1.14 M |
| | | | Bihar | 1.04 M |

Calls peak July to September and are lowest in April and May.

## What the calls are about

| Query type | Records | Share |
|---|---|---|
| Weather | 7.65 M | 43.7% |
| Plant protection | 3.09 M | 17.7% |
| Government schemes | 1.86 M | 10.6% |
| Nutrient management | 0.78 M | 4.4% |
| Cultural practices | 0.64 M | 3.7% |
| Market information | 0.54 M | 3.1% |
| Fertiliser use | 0.51 M | 2.9% |
| Varieties | 0.41 M | 2.3% |

`Crop` is `Others` for 53% of records. Top named crops: paddy 1.24 M, wheat 0.99 M, cotton 0.50 M, gram, chillies, onion, mustard.

## Text length

| | Median | 95th pct | 99th pct | Max |
|---|---|---|---|---|
| Question, characters | 35 | 79 | 97 | 152,626 |
| Question, Param2 tokens | 10 | 21 | 28 | 1,116 |
| Answer, characters | 90 | 320 | 565 | 230,385 |
| Answer, Param2 tokens | 38 | 119 | 246 | 9,228 |

Token figures come from a 100,000-row sample. Nearly everything fits the model's 2,048-token limit. The very long rows look like parsing errors.

## Repetition and noise

- Distinct questions after normalising: 2.08 M of 17.5 M. The most common are variants of "weather information".
- Weather-related: 45.8%. Schemes: 11.1%. Market price: 3.2%.
- 1.1% of answers contain a 10-digit mobile number.
- Some rows are identical in question and answer text across calls; no row is a full duplicate including call ID and time.

## Usable pool

After dropping weather and market-price calls, destroyed or empty answers, answers under 30 characters and questions under 8 characters:

| | Count |
|---|---|
| Rows | 6,358,613 |
| Unique question-answer pairs | 3,314,419 |
| Unique questions | 1,331,566 |
| Unique answers | 2,502,568 |
| Answers in native script / Latin | 74% / 26% |

## Not yet checked

- Accuracy or currency of the advice.
- Which language the Latin-script answers are in (English or romanised).
- Near-duplicates (only exact matches after normalising were counted).
- The official records for 2022 onwards.
