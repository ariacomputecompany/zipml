#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

export PYTHONPATH="python:.zipml/pytorch-runtime/site-packages${PYTHONPATH:+:${PYTHONPATH}}"

MODEL_ID="${ZIPML_RLM_CANARY_MODEL_ID:-gyms/rlm_sft/growth-qwen15-to-5b-v3-materialized}"
MODEL_CACHE_DIR="${ZIPML_RLM_CANARY_MODEL_CACHE_DIR:-gyms/rlm_sft/hf-cache}"
CHECKPOINT_PATH="${ZIPML_RLM_CANARY_CHECKPOINT_PATH:-gyms/rlm_rl/run-hf-qwen5b-grown-v3-broad-v22-rl020-001/artifacts/checkpoints/hf-rl-ckpt-step-001020/training_state.pt}"
WORK_DIR="${ZIPML_RLM_CANARY_WORK_DIR:-gyms/rlm_rl/run-hf-qwen5b-grown-v3-live-canary-suite}"
PRECISION="${ZIPML_RLM_CANARY_PRECISION:-bf16}"
DEVICE_KIND="${ZIPML_RLM_CANARY_DEVICE_KIND:-rocm}"
FORMAT="${ZIPML_RLM_CANARY_FORMAT:-text}"

exec python3 gyms/rlm_rl/workflow_canary.py \
  --scenario all \
  --model-id "${MODEL_ID}" \
  --model-cache-dir "${MODEL_CACHE_DIR}" \
  --resume-checkpoint-path "${CHECKPOINT_PATH}" \
  --work-dir "${WORK_DIR}" \
  --reference-model-mode replay_logprob \
  --precision "${PRECISION}" \
  --device-kind "${DEVICE_KIND}" \
  --format "${FORMAT}" \
  "$@"
