# Experiments (not part of the product)

These are one-off analyses kept for transparency. Their findings, including the **negative results**, are
summarised in [../EVAL.md](../EVAL.md). Several were run against earlier versions of `pipeline/search.py`; to rerun
one exactly, check out the commit that introduced it (`git log -- experiments/<file>`).

| File | Question | Outcome |
|---|---|---|
| `first_model_test/` | first look at Param 2 Embedding on hand-written queries in several scripts | the query instruction helps; cross-script matching works |
| `classify_eval.py` | which topic / crop classifier: prototypes, kNN, or both combined? | kNN + prototypes (combined) chosen |
| `crop_combo_check.py` | crops by kNN alone vs kNN + crop names | kNN + names is better on native script |
| `diag_crop.py` | native-script crops: ranking or calibration problem? crop centroids? | mostly ranking (a model limit); centroids worse |
| `calib_prep.py`, `floor_sweep.py`, `rule_check.py`, `crop_rule_compare.py` | confidence floors per script / quantile; "most likely class" rule | per-script floors did not help; "most likely class" rule adopted for crops |
| `check_floor.py` | hide results below a chance-level similarity? | would hide 30% of relevant passages, so results are only tagged "weak match" |
| `compare_doc_labels.sh` | document labels: call centre's fields vs embedding classifier | about equal for retrieval, embedding topics more accurate, so embedding labels adopted |
| `lang_census.py` | Hindi vs Marathi vs Telugu in KCC answers | language rules agree with caller state > 99% |
| `handwritten_queries.json` | early hand-written test queries | superseded by real-data evaluation sets |
| `original_outline.md` | the original project plan | superseded by ../README.md |
