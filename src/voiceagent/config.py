"""Runtime configuration.

Every field can be overridden with an environment variable named ``VA_<FIELD>``
(upper-case), or from a ``.env`` file in the working directory. Provider API keys
use their conventional names (``OPENAI_API_KEY``, ``ANTHROPIC_API_KEY``, ...) and
are only read by the backend that needs them.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional: python-dotenv ships with uvicorn[standard]
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

ROOT = Path(__file__).resolve().parents[2]


def _coerce(raw: str, typ: type):
    if typ is bool:
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    if typ is int:
        return int(raw)
    if typ is float:
        return float(raw)
    return raw


@dataclass
class Settings:
    # ---- server -------------------------------------------------------------
    host: str = "127.0.0.1"
    port: int = 8080
    models_dir: str = str(ROOT / "models")
    runs_dir: str = str(ROOT / "runs")
    session_ttl_s: float = 600.0  # keep conversation state for reconnects

    # ---- audio ingestion / VAD ---------------------------------------------
    sample_rate: int = 16000
    frame_samples: int = 512  # 32 ms @ 16 kHz (Silero VAD window)
    vad_model: str = "vad/silero_vad.onnx"
    vad_threshold: float = 0.5  # speech onset probability
    vad_neg_threshold: float = 0.35  # hysteresis: speech continues until below this
    vad_min_speech_ms: int = 96  # onset needs this much consecutive speech
    vad_resume_ms: int = 64  # speech during a pause needed to count as "resumed"
    preroll_ms: int = 320  # audio kept before onset and fed to ASR
    speculative_silence_ms: int = 96  # start the response speculatively after this pause (cheap to cancel)
    endpoint_silence_ms: int = 420  # default end-of-turn silence
    endpoint_silence_complete_ms: int = 300  # transcript ends like a finished sentence
    endpoint_silence_incomplete_ms: int = 800  # transcript ends with "and", "um", ...
    max_utterance_s: float = 30.0

    # ---- barge-in -----------------------------------------------------------
    bargein_enabled: bool = True
    bargein_threshold: float = 0.6  # stricter while the agent is talking (echo safety)
    bargein_min_speech_ms: int = 64

    # ---- ASR ----------------------------------------------------------------
    asr_backend: str = "moonshine-base"  # moonshine-base | moonshine-tiny | nemo-streaming | openai
    asr_threads: int = 2  # 2 matches 4 on an idle CPU and is much faster when the CPU is busy
    asr_base_url: str = ""  # openai backend: OpenAI-compatible server, e.g. vLLM serving Whisper (serve_asr.sh)
    asr_model: str = "openai/whisper-large-v3-turbo"  # openai backend (Groq: whisper-large-v3-turbo)
    asr_api_key_env: str = "VA_ASR_API_KEY"  # name of the env var holding the key, if the server needs one
    asr_language: str = "en"
    asr_partial_interval_ms: int = 700  # 0 disables live partial transcripts

    # ---- VLM ----------------------------------------------------------------
    llm_backend: str = "openai"  # openai (any OpenAI-compatible server) | anthropic | mock
    llm_base_url: str = "http://localhost:8000/v1"  # vLLM / SGLang / Ollama / Gemini / Groq ...
    llm_model: str = "Qwen/Qwen3-VL-8B-Instruct-FP8"  # beat Qwen3.6-35B-A3B on latency and accuracy (REPORT.md)
    llm_api_key_env: str = "VA_LLM_API_KEY"  # name of the env var holding the key
    llm_max_tokens: int = 160
    llm_temperature: float = 0.3
    llm_timeout_s: float = 20.0
    llm_prewarm: bool = True  # pre-fill system+history+current frame while the user talks
    llm_keepalive_s: float = 15.0  # keep the HTTP connection warm
    llm_extra_body: str = ""  # JSON merged into the request body (provider-specific knobs)
    anthropic_model: str = "claude-opus-5-5"
    anthropic_effort: str = "low"
    anthropic_max_tokens: int = 4096  # thinking shares this budget on Opus 5.5

    # ---- TTS ----------------------------------------------------------------
    tts_backend: str = "piper"  # piper | mock
    tts_voice: str = "tts/en_US-lessac-medium.onnx"
    tts_length_scale: float = 1.0
    tts_threads: int = 4  # ONNX Runtime threads; 0 = library default (much slower under CPU load)
    first_chunk_max_words: int = 4  # flush the first clause early for low TTFAB
    chunk_max_words: int = 24
    audio_out_slice_ms: int = 80

    # ---- vision -------------------------------------------------------------
    vision_enabled: bool = True
    image_max_side: int = 448  # resolution sent to the VLM
    vision_px_per_token: int = 32  # Qwen3-VL/3.5/3.6: 16 px patches, 2x2 merge (Qwen2.5-VL: 28)
    image_jpeg_quality: int = 82
    max_images_per_turn: int = 2
    turn_visual_window_s: float = 6.0  # keyframes from this long before speech onset count as "this turn"
    history_image_turns: int = 1  # past turns whose images stay in the prompt
    keyframe_change_threshold: float = 0.33  # shift-aligned z-MAD vs last keyframe (same p95 ~0.2, new scene p5 ~0.38)
    keyframe_hash_threshold: int = 18  # dHash Hamming distance /64 (same scene p95 13, new scene p5 20)
    keyframe_chroma_threshold: float = 7.0  # mean |dCbCr| on an 8x6 grid (same p95 ~3.7, new scene min ~8)
    motion_threshold: float = 0.25  # frame-to-frame z-MAD below this = camera "settled"
    stable_frames: int = 2
    keyframe_refresh_s: float = 20.0
    keyframe_buffer: int = 12
    vision_captions: bool = True  # background one-line captions of keyframes (idle only)
    camera_stale_s: float = 2.5

    # ---- prompt -------------------------------------------------------------
    assistant_name: str = "Iris"
    system_prompt: str = field(default="")

    @classmethod
    def from_env(cls, env_file: str | os.PathLike | None = ".env", **overrides) -> Settings:
        if load_dotenv is not None and env_file and Path(env_file).exists():
            load_dotenv(env_file, override=False)
        kwargs = {}
        for f in dataclasses.fields(cls):
            raw = os.environ.get(f"VA_{f.name.upper()}")
            if raw is not None:
                typ = f.type if isinstance(f.type, type) else {"str": str, "int": int, "float": float, "bool": bool}.get(str(f.type), str)
                kwargs[f.name] = _coerce(raw, typ)
        kwargs.update(overrides)
        return cls(**kwargs)

    def model_path(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else Path(self.models_dir) / p

    @property
    def frame_ms(self) -> float:
        return 1000.0 * self.frame_samples / self.sample_rate

    def llm_api_key(self) -> str | None:
        return os.environ.get(self.llm_api_key_env) or None

    def public(self) -> dict:
        """Settings that are safe to show in the UI (no secrets, no private URLs)."""
        hidden = {"llm_base_url", "llm_api_key_env", "asr_base_url", "asr_api_key_env", "system_prompt", "llm_extra_body", "models_dir", "runs_dir"}
        return {k: v for k, v in dataclasses.asdict(self).items() if k not in hidden}
