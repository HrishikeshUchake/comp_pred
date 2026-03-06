#!/usr/bin/env bash
# file: run_complexity_judge.sh
set -euo pipefail

# -----------------------------
# USER INPUTS (edit or export before running)
# -----------------------------
cd /lustre/hdd/LAS/jannesar-lab/hrishi21/comp_pred

: "${CPP_PATHS:=/lustre/hdd/LAS/jannesar-lab/hrishi21/comp_pred/data/case_3/code_1.cpp}"                     # e.g. "/path/to/src" or "/path/a.cpp,/path/b.cpp"
: "${CALLPATHS_TXT:=/lustre/hdd/LAS/jannesar-lab/hrishi21/comp_pred/data/case_3/OUTPUT/CODE_1/call_path.txt}"                 # e.g. "/path/to/call_paths.txt"
: "${ORIG_COMPLEXITIES_TXT:=/lustre/hdd/LAS/jannesar-lab/hrishi21/comp_pred/data/case_3/OUTPUT/CODE_1/complexity.txt}"         # e.g. "/path/to/original_complexities.txt"
: "${INPUT_VAR:=n}"                    # e.g. "n" or "N" or "m"
: "${OUTPUT_JSON:=/lustre/hdd/LAS/jannesar-lab/hrishi21/comp_pred/results/predictions.json}"   # e.g. "out.json"

# Model selection (minimal changes)
: "${MODEL_ID:=Phind/Phind-CodeLlama-34B-v2}"
: "${TRUST_REMOTE_CODE:=false}"
: "${MAX_NEW_TOKENS:=2048}"
: "${TEMPERATURE:=0.0}"
: "${TOP_P:=1.0}"
: "${REPETITION_PENALTY:=1.0}"

# HF cache paths (recommended on clusters)
: "${HF_HOME:=/lustre/hdd/LAS/jannesar-lab/hrishi21/hf_cache}"
: "${TRANSFORMERS_CACHE:=$HF_HOME/transformers}"
: "${HF_DATASETS_CACHE:=$HF_HOME/datasets}"
: "${HUGGINGFACE_HUB_CACHE:=$HF_HOME/hub}"
: "${TOKENIZERS_PARALLELISM:=false}"

export HF_HOME TRANSFORMERS_CACHE HF_DATASETS_CACHE HUGGINGFACE_HUB_CACHE TOKENIZERS_PARALLELISM

mkdir -p "$HF_HOME" "$TRANSFORMERS_CACHE" "$HF_DATASETS_CACHE" "$HUGGINGFACE_HUB_CACHE"

# Optional: if you rely on private models
# export HF_TOKEN="..."

if [[ -z "${CPP_PATHS}" || -z "${CALLPATHS_TXT}" || -z "${ORIG_COMPLEXITIES_TXT}" ]]; then
  echo "Usage:"
  echo "  CPP_PATHS=/path/to/src_or_files CALLPATHS_TXT=/path/to/call_paths.txt ORIG_COMPLEXITIES_TXT=/path/to/original_complexities.txt \\"
  echo "  INPUT_VAR=n OUTPUT_JSON=out.json MODEL_ID=... ./run_complexity_judge.sh"
  exit 1
fi

./comp_env/bin/python3 -m sources.main \
  --cpp_paths "${CPP_PATHS}" \
  --callpaths_txt "${CALLPATHS_TXT}" \
  --orig_complexities_txt "${ORIG_COMPLEXITIES_TXT}" \
  --input_var "${INPUT_VAR}" \
  --output_json "${OUTPUT_JSON}" \
  --model_id "${MODEL_ID}" \
  --trust_remote_code "${TRUST_REMOTE_CODE}" \
  --max_new_tokens "${MAX_NEW_TOKENS}" \
  --temperature "${TEMPERATURE}" \
  --top_p "${TOP_P}" \
  --repetition_penalty "${REPETITION_PENALTY}"
