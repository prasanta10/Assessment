#!/usr/bin/env bash
# Launch the self-hosted VLM on a GPU box (tested target: 1x NVIDIA Blackwell, 94-96 GB).
# Exposes an OpenAI-compatible API at http://<host>:${PORT:-8000}/v1 for the voice agent.
#
#   MODEL=Qwen/Qwen3.6-35B-A3B-FP8 ./serve.sh          # default: MoE, ~3B active params, FP8
#   MODEL=Qwen/Qwen3-VL-8B-Instruct ./serve.sh         # lighter alternative (no thinking mode)
#
# Requires vllm >= 0.19 (Qwen3.6) on CUDA 12.8+ (Blackwell). Or use the Docker variant below.
set -euo pipefail
MODEL="${MODEL:-Qwen/Qwen3.6-35B-A3B-FP8}"
PORT="${PORT:-8000}"
ARGS=(
  --host 0.0.0.0 --port "$PORT"
  --max-model-len "${MAX_MODEL_LEN:-32768}"      # a voice session never needs 262k tokens
  --gpu-memory-utilization "${GPU_UTIL:-0.88}"
  --enable-prefix-caching                        # reuse KV of system prompt + history + images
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
#     vllm/vllm-openai:latest --model Qwen/Qwen3.6-35B-A3B-FP8 --max-model-len 32768 \
#     --enable-prefix-caching --limit-mm-per-prompt '{"image":4,"video":0}' --reasoning-parser qwen3
