#!/bin/bash
# Rebuild the classifier / calibration files and run every evaluation (no model calls: all vectors are precomputed;
# query sets were embedded with pipeline/embed/embed_api.py beforehand). Run from the repository root:
#   bash pipeline/eval/run_eval.sh      (set VENV to activate a Python environment, D for another data directory)
set -e
[ -n "$VENV" ] && . "$VENV/bin/activate"
TAG=${TAG:-v1}
D=${D:-data/demo}; B=pipeline/build; V=pipeline/eval
R="$D/refs_chunks.parquet $D/emb_refs.npy $D/refs_chunks_mrte.parquet $D/emb_refs_mrte.npy"
export SEARCH_BACKEND=faiss
echo "=== 1. classifier (bank, thresholds, card topics, reference passage labels)"; python -u $B/build_classifier.py $D $R | grep -E "bank:|thresholds|card topics"
echo "=== 2. boost weights on the dev split";                          python -u $B/tune_boosts.py tune $D $R | tail -3
echo "=== 3. chance floors (tags weak matches)";                       python -u $B/chance_floor.py $D $R
echo "=== 4. language-wise eval (translated KCC, real farmer questions)"; EVAL_TAG=$TAG python -u $V/eval_native.py eval $D $R
echo "=== 5. 100-query eval (KCC en / Roman Hindi, Vikaspedia FAQ hi/mr/te)"; python -u $V/eval_demo.py $D $R
echo "=== 5b. user topic / crop selection (dev split)";                 python -u $V/eval_selection.py $D $R
echo "=== 5c. product outputs for every evaluation query";            python -u $V/dump_outputs.py $D ${OUT:-evaluation_out} $R
echo "=== 6. judging pool for new panels";                              python -u $V/deep_pool.py $D _$TAG $R
echo "=== 6b. keyword search (BM25) baseline";                      python -u $V/keyword_baseline.py $D evaluation
echo "=== 7. exact vs FAISS benchmark";                                 OMP_NUM_THREADS=1 python -u $V/bench_search.py $D $R
