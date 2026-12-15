# Real-Time Multimodal Voice Agent

A streaming voice assistant that **sees through your webcam and talks back while you are still
in the conversation**. Webcam frames and microphone audio stream continuously to the server over one
WebSocket. Speech is endpointed by a neural VAD, transcribed on the CPU, and answered by a
vision-language model. The reply is synthesised and streamed back clause by clause, and it can be
interrupted mid-sentence.

| Target | Result (real VLM) | How |
|---|---|---|
| Time-to-first-audio-byte < 500 ms after the user stops talking | **p50 355 ms, p95 436 ms**; 96.8 % of 63 turns under 500 ms | speculative turn start, gated audio, first-clause TTS, KV-cache pre-warming |
| Visual-verbal accuracy | **100 %** (63/63, incl. "what did I show you before?" and a hard set: small text, analog clock, counting, false premise) | keyframe memory + current view, perceptual dedup |
| Barge-in cancels generation **and** playback < 150 ms | **0.14 ms** server cancel; **72 ms** from the first syllable to "stop playback"; 0 late packets | priority control lane, turn-tagged audio, worklet flush |
| VAD precision | 100 % turn recall, 0 false alarms down to 5 dB SNR | Silero + hysteresis + semantic endpointing |
| Visual context without overloading the context window | **2.6 %** of frames reach the model, 100 % scene recall, 38× fewer tokens | change + settle + sharpest-frame keyframing |

All numbers and their methodology are in [docs/RESULTS.md](docs/RESULTS.md); the simulated session is in
[docs/demo-simulation.mp4](docs/demo-simulation.mp4).

The full write-up (design, trade-offs, measurements) is in **[REPORT.md](REPORT.md)**.

> **Hardware disclosure.** The agent (VAD, ASR, TTS, vision filtering, transport) runs on a laptop CPU
> (AMD Ryzen 5 5500U, no GPU). The benchmarked VLM, `Qwen3-VL-8B-Instruct-FP8`, was **self-hosted with
> vLLM on a separate workstation with an NVIDIA RTX PRO 6000 Blackwell GPU (96 GB)**. The headline numbers
> were measured while that GPU was otherwise idle. An earlier run, while another user's jobs held it at 100 %
> utilization, is reported too (p50 426 ms, p95 499 ms). The larger `Qwen3.6-35B-A3B-FP8` was benchmarked on
> the same idle GPU and was slower and less accurate, so the 8 B model stays the default.
> You do not need that machine: point the agent at any OpenAI-compatible endpoint or Claude with **your
> own API key**, or use the offline mock backend. Latency depends on where the model runs.

---

## Architecture

```mermaid
flowchart LR
  subgraph Browser
    MIC[mic AudioWorklet<br/>48k→16k, 32 ms frames] --> WS
    CAM[camera canvas<br/>JPEG @ 8 fps] --> WS
    WS((WebSocket)) --> PLAY[playback AudioWorklet<br/>flushable ring buffer]
  end
  subgraph Server["Server (asyncio, one event bus per session)"]
    WS --> A[AudioPipeline<br/>Silero VAD + endpointer]
    WS --> V[VisionPipeline<br/>cheap analysis → keyframes]
    A -- speech events --> T[TurnManager<br/>speculation · gating · barge-in]
    A -- utterance --> ASR[Moonshine ASR]
    V -- keyframes / current view --> T
    T --> R[Response task<br/>VLM stream → chunker → Piper TTS]
    R --> O[Outbound writer<br/>priority control lane]
    T -. interrupt .-> O
    V -. idle captions .-> CAP[Captioner]
  end
  R <--> VLM[(VLM server<br/>vLLM / any OpenAI-compatible / Claude)]
  O --> WS
```

* **Ingestion, inference and rendering are decoupled.** Readers push into bounded queues; perception
  publishes typed events on a per-session bus; the turn manager owns turn-taking; the UI forwarder
  and metrics only subscribe. Heavy work (ASR, TTS, JPEG decode) runs on worker threads, so the event
  loop and barge-in detection are never blocked.
* **Speculative turn start.** At 96 ms of silence the transcript is computed and the VLM and TTS start
  behind a *gate*. When the endpoint is confirmed (300–800 ms, adapted from the transcript's punctuation),
  the gate opens and already-synthesised audio flows immediately. If the user keeps talking, the
  speculative response is cancelled before anyone hears it.
* **Visual buffering.** Every frame gets a ~1 ms analysis: a 1/4-scale DCT decode, a z-normalised
  thumbnail, dHash, a chroma grid and sharpness. A keyframe is committed only when the scene changed
  *and* the camera settled, and it is the sharpest frame of that settled run. At the end of a turn the model
  gets the current view plus distinct keyframes from the utterance; older scenes live on as one-line captions.
  Perceptually identical views reuse identical bytes, so vLLM's prefix cache can reuse their image tokens.
* **Barge-in.** A speech onset while the agent is generating or audible cancels the response task, which
  closes the VLM HTTP stream (aborting generation server-side). It also purges queued audio, sends an
  `interrupt` on the priority lane (the client flushes its worklet buffer and drops late packets by turn id),
  and truncates the assistant's message in history to what was actually heard.

## Quick start

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), ffmpeg, a Chromium-based browser.

```bash
make setup          # uv sync + download models (~420 MB: Silero VAD, Moonshine ASR, Piper voices)
cp .env.example .env  # pick a VLM backend (see below)
make run            # http://localhost:8080 → Start (allow camera + mic). Headphones recommended.
```

No GPU and no key? `make run-mock` runs the whole pipeline with a deterministic mock VLM
(it names the dominant colour of what the camera sees).

### Choosing the VLM

| Backend | `.env` | Notes |
|---|---|---|
| **Self-hosted vLLM** (used for the benchmarks) | `VA_LLM_BASE_URL=http://gpu-host:8000/v1`, `VA_LLM_MODEL=Qwen/Qwen3-VL-8B-Instruct-FP8` (`Qwen/Qwen3.6-35B-A3B-FP8` also works, but measured slower and less accurate here) | start the server with [`deploy/vllm/serve.sh`](deploy/vllm/serve.sh); prefix caching + KV pre-warming; for Qwen3.5/3.6 add the `enable_thinking: false` extra body from `.env.example` |
| Google Gemini | OpenAI-compatible endpoint + `GEMINI_API_KEY` | free tier |
| Groq / OpenAI / OpenRouter / Ollama | OpenAI-compatible endpoint + key | any vision chat model |
| Anthropic Claude | `VA_LLM_BACKEND=anthropic` + `ANTHROPIC_API_KEY` | official SDK; default `claude-opus-5-5` at `effort: low` with server-side refusal fallback; `VA_ANTHROPIC_MODEL=claude-haiku-5-5` for lower latency |

All presets are in [`.env.example`](.env.example); every knob is documented in
[`src/voiceagent/config.py`](src/voiceagent/config.py) (`VA_<FIELD>` env vars).

### Demo videos

* **Simulation:** [`docs/demo-simulation.mp4`](docs/demo-simulation.mp4) (30 s) is rendered by `make demo-video`
  from a scripted session against the real VLM. It shows a camera that pans between scenes, three spoken
  questions, a barge-in on a long answer, and a follow-up answered from keyframe memory. Every number on
  screen was measured by the client during that session.
* **Live:** run `make run`, open http://localhost:8080 in Chrome, press **Start**, and record the screen
  (GNOME: Ctrl+Shift+Alt+R; OBS works too). Suggested script: hold up an object and ask what it is; show some
  text and ask what it says; ask for a detailed description and interrupt it mid-sentence; then ask "what did
  I show you before this?". The right-hand panel shows TTFAB, VLM and TTS latency per turn, and the
  barge-in cancel time.

### Docker

```bash
docker compose up --build                 # agent on :8080, VLM from .env
docker compose --profile gpu up --build   # agent + vLLM on the same NVIDIA host
```

## Tests and benchmarks

```bash
make test           # 26 tests: units, real-model WebSocket end-to-end, barge-in, reconnect, fake VLM servers
make browser-test   # headless Chrome with fake mic/camera drives the real web client (add ARGS=--bargein)
                    # (Flatpak Chrome: make browser-test CHROME="flatpak run com.google.Chrome")
make bench-vad      # Phase 1: frame/turn precision & recall vs SNR, endpoint latency (offline)
make bench-vision   # Phase 2: frames forwarded / tokens vs scene recall, 4 policies (offline)
make bench-ttfab    # Phase 3: TTFAB over 3×21 turns + visual-verbal accuracy (needs a VLM)
make bench-bargein  # Phase 4: 20 interruptions: detect→cancel, onset→playback stop, late packets
make report         # results/*.json → docs/RESULTS.md
make demo-video     # scripted simulation session → docs/demo-simulation.mp4
```

The latency benchmarks run the agent in a **separate process** and stream real-time audio (32 ms frames,
continuous microphone with silence between turns) and camera frames over the same WebSocket protocol as the
browser. TTFAB is measured on the client from the **exact last speech sample** of the question to the
**first agent audio byte received**. Client and server share `CLOCK_MONOTONIC`, so there is no clock skew.

## Repository layout

```
src/voiceagent/
  server.py, session.py        FastAPI app, per-connection wiring, process-wide model resources
  transport/                   wire protocol, priority writer, UI event forwarder
  audio/                       Silero VAD + endpointing state machine, ASR engines, audio pipeline
  vision/                      frame analysis + keyframe filter, vision pipeline, idle captioner
  dialogue/                    turn manager (speculation, barge-in), response pipeline, chunker, prompt
  llm/                         OpenAI-compatible, Anthropic and mock VLM backends
  tts/                         Piper TTS (+ mock)
  sim/                         headless streaming client + reproducible speech/camera assets
web/                           browser client (app.js, AudioWorklets, UI)
bench/                         one benchmark per phase, report generator, demo renderer
tests/                         pytest suite
deploy/vllm/serve.sh           GPU server launch script
```

## Limitations

* Speech recognition and synthesis are English-only CPU models; Piper's voice is clear but not expressive.
* Acoustic echo cancellation is the browser's. With loud speakers instead of headphones, the agent's own
  voice can still trigger a barge-in. Barge-in mode raises the VAD threshold while the agent talks, but
  headphones remain the robust setup.
* Endpointing is acoustic plus a punctuation heuristic. Fragments that sound complete ("Look at this.")
  can end a turn early; the barge-in path recovers when the user keeps talking.
* The accuracy eval uses synthetic scenes (including a harder set) plus four public-domain photos; it checks
  grounding, reading, counting and memory, not broad visual knowledge.
