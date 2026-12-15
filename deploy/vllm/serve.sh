#!/usr/bin/env bash
# Launch the self-hosted VLM on a GPU box (tested target: 1x NVIDIA Blackwell, 94-96 GB).
# Exposes an OpenAI-compatible API at http://<host>:${PORT:-8000}/v1 for the voice agent.
#
#   ./serve.sh                                         # default: Qwen3-VL-8B-Instruct-FP8 (benchmarked)
#   MODEL=Qwen/Qwen3.6-35B-A3B-FP8 ./serve.sh          # larger MoE (~3B active); slower here, see REPORT.md
#   HOST=127.0.0.1 GPU_UTIL=0.22 ./serve.sh            # shared GPU: localhost only (reach it via ssh -L)
#
# Tested with vLLM 0.35 on CUDA 12.8+ (Blackwell). Or use the Docker variant below.
set -euo pipefail
# JIT kernels (FlashInfer, DeepGEMM) need a recent nvcc; prefer the newest toolkit installed
if [[ -z "${CUDA_HOME:-}" ]]; then
  for d in $(ls -d /usr/local/cuda-1[2-9]* 2>/dev/null | sort -rV); do
    if [[ -x "$d/bin/nvcc" ]]; then CUDA_HOME="$d"; break; fi
  done
  [[ -n "${CUDA_HOME:-}" ]] && export CUDA_HOME PATH="$CUDA_HOME/bin:$PATH"
fi
MODEL="${MODEL:-Qwen/Qwen3-VL-8B-Instruct-FP8}"
PORT="${PORT:-8000}"
HOST="${HOST:-0.0.0.0}"
ARGS=(
  --host "$HOST" --port "$PORT"
  --max-model-len "${MAX_MODEL_LEN:-32768}"      # a voice session never needs 262k tokens
  --gpu-memory-utilization "${GPU_UTIL:-0.88}"
  --enable-prefix-caching                        # reuse KV of system prompt + history + images
  --enable-prompt-tokens-details                 # report cached prompt tokens (benchmarks show hits)
  --limit-mm-per-prompt '{"image": 4, "video": 0}'
  --mm-processor-cache-gb 4                      # reuse vision-encoder outputs for repeated images
  --max-num-seqs 16
)
case "$MODEL" in
  *Qwen3.5*|*Qwen3.6*)
    # thinking is disabled per request by the agent (chat_template_kwargs.enable_thinking=false);
    # multi-token prediction speeds up decoding of the first spoken clause
    ARGS+=(--reasoning-parser qwen3 --speculative-config '{"method":"qwen3_next_mtp","num_speculative_tokens":2}')
    ;;
esac
[[ -n "${VLLM_API_KEY:-}" ]] && ARGS+=(--api-key "$VLLM_API_KEY")
exec vllm serve "$MODEL" "${ARGS[@]}" "$@"

# Docker alternative (same flags):
#   docker run --gpus all --ipc=host -p 8000:8000 -v ~/.cache/huggingface:/root/.cache/huggingface \
#     vllm/vllm-openai:latest --model Qwen/Qwen3-VL-8B-Instruct-FP8 --max-model-len 32768 \
#     --enable-prefix-caching --limit-mm-per-prompt '{"image":4,"video":0}' --reasoning-parser qwen3
