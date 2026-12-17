#!/bin/bash
# Document labels: call centre's own fields vs embedding classifier. Each run re-tunes boosts on the dev split.
[ -n "$VENV" ] && . "$VENV/bin/activate"
D=data/demo; R="data/refs_chunks.parquet $D/emb_refs.npy data/refs_chunks_mrte.parquet $D/emb_refs_mrte.npy"
export SEARCH_BACKEND=faiss
python -u build_classifier.py $D $R | grep -E "card topics|card crops"
for L in kcc embedding; do
  export DOC_LABELS=$L
  echo "################ DOC_LABELS=$L"
  python -u tune_boosts.py tune $D $R | grep -E "^no boost|chosen"
  EVAL_TAG=lab_$L python -u eval/eval_native.py eval $D $R | awk '/== tuned/{f=1} f' | sed -n 1,9p
  python -u eval/eval_selection.py $D $R
done
