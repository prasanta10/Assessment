#!/usr/bin/env bash
# Optional speech-recognition server: Whisper large-v3-turbo behind vLLM's OpenAI-compatible
# /v1/audio/transcriptions endpoint. Runs next to the VLM on the same GPU (~8 GB).
# Requires vLLM with audio support:  pip install "vllm[audio]"
#
#   ./serve_asr.sh                                     # 0.0.0.0:8001
#   HOST=127.0.0.1 PORT=8043 GPU_UTIL=0.08 ./serve_asr.sh  # shared GPU: localhost only (reach it via ssh -L)
#
# Agent side (.env):  VA_ASR_BACKEND=openai  VA_ASR_BASE_URL=http://<gpu-host>:8001/v1
set -euo pipefail
if [[ -z "${CUDA_HOME:-}" ]]; then
  for d in $(ls -d /usr/local/cuda-1[2-9]* 2>/dev/null | sort -rV); do
    if [[ -x "$d/bin/nvcc" ]]; then CUDA_HOME="$d"; break; fi
  done
  [[ -n "${CUDA_HOME:-}" ]] && export CUDA_HOME PATH="$CUDA_HOME/bin:$PATH"
fi
MODEL="${MODEL:-openai/whisper-large-v3-turbo}"
exec vllm serve "$MODEL" \
  --host "${HOST:-0.0.0.0}" --port "${PORT:-8001}" \
  --gpu-memory-utilization "${GPU_UTIL:-0.10}" \
  --max-num-seqs "${MAX_SEQS:-8}" \
  "$@"
