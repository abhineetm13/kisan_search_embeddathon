#!/bin/bash
# Compute every vector the demo needs from the text files in data/demo/ (the only model use: Param 2 Embedding
# through the competition API, ~95k texts), then build the classifier and label the documents. CPU only, no GPU.
# Needs the API key (PARAM_API_KEY or PARAM_KEY_FILE, see README). Resumable: rerun after an interruption and only
# the missing batches are sent. Run from the repository root:  bash pipeline/embed/embed_all.sh
set -e
D=${D:-data/demo}; C=$D/cls; E="python3 -u pipeline/embed/embed_api.py"
R="$D/refs_chunks.parquet $D/emb_refs.npy $D/refs_chunks_mrte.parquet $D/emb_refs_mrte.npy"

# documents (no instruction)
$E $D/kcc_demo.parquet         text_clean $D/emb_kcc_q.npy          # call-centre cards (lead question of each group)
$E $D/refs_chunks.parquet      text_embed $D/emb_refs.npy           # Vikaspedia en/hi + TNAU passages
$E $D/refs_chunks_mrte.parquet text_embed $D/emb_refs_mrte.npy      # Vikaspedia mr/te passages
# classifier bank and prototypes (no instruction)
$E $D/pool.parquet             text_clean $D/emb_pool.npy           # 40k KCC questions
$E $D/kcc_demo.parquet         a_text     $D/emb_kcc_a.npy          # 10k KCC answers
$E $C/bank_native.jsonl        text       $C/emb_bank_native.npy    # 20k Telugu / Marathi KCC answers
$E $C/bank_weather.jsonl       text       $C/emb_bank_weather.npy   # weather questions ("other" class)
$E $C/protos_group.jsonl       text       $C/emb_protos_group.npy   # topic descriptions
$E $C/protos_crop.jsonl        text       $C/emb_protos_crop.npy    # crop names in 5 scripts
$E $D/test.parquet             text_clean $D/emb_test.npy           # held-out questions (classifier thresholds)

# classifier files + document labels (no model calls)
python3 -u pipeline/build/build_classifier.py $D $R

# Optional, the results are already in the repository (cls/boosts.json, cls/chance_floor.json):
if [ "$RETUNE" = 1 ]; then
  $E $D/dev_queries.jsonl   text $D/emb_dev.npy   --query
  $E $C/calib_queries.jsonl text $C/emb_calib.npy --query
  python3 -u pipeline/build/tune_boosts.py tune $D $R
  python3 -u pipeline/build/chance_floor.py $D $R
fi
echo "done: start the demo with  python3 app/server.py"
