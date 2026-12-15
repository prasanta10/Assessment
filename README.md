# Real-Time Multimodal Voice Agent

A voice assistant that **sees through your webcam and answers out loud, fast enough to feel like a
conversation**. Camera frames and microphone audio stream to the server over a single WebSocket. The agent
detects when you stop talking, asks a vision-language model (VLM) about what it hears and sees, and speaks
the answer clause by clause. It stops immediately when you interrupt.

* **Full technical report:** [REPORT.md](REPORT.md) covers design decisions, trade-offs and measurements.
* **Every benchmark table:** [docs/RESULTS.md](docs/RESULTS.md), generated from [`results/`](results).

## Demo

[**docs/demo-simulation.mp4**](docs/demo-simulation.mp4) (30 s) is a scripted session against the real VLM.
A camera pans between scenes while a voice asks three questions, interrupts a long answer, and then asks
about something that is no longer on screen. Every number shown in the video was measured during that
session.

The demo is reproducible with one command, with or without a GPU (see [Reproduce](#reproduce-the-results)):

```bash
make demo-mock    # fully offline: mock VLM, real speech/vision pipeline  -> docs/demo-simulation-mock.mp4
make demo-video   # with the VLM configured in .env                        -> docs/demo-simulation.mp4
```

## Results

Measured with `Qwen3-VL-8B-Instruct-FP8` (self-hosted, see the disclosure below) and a laptop CPU for
everything else.

| Requirement | Target | Result | How |
|---|---|---|---|
| Time to first audio byte after the user stops talking | < 500 ms | **p50 355 ms, p95 436 ms**; 96.8 % of 63 turns under 500 ms | speculative turn start, first-clause TTS, KV-cache pre-warming |
| Barge-in: playback stops | < 150 ms | **72 ms** from the user's first syllable; 0 late audio packets | priority control lane, turn-tagged audio, client buffer flush |
| Barge-in: generation cancelled | < 150 ms | **0.14 ms** after detection | cancelling the response closes the VLM stream |
| Speech detection | precise | 100 % turn recall, 0 false alarms down to 5 dB SNR | Silero VAD, hysteresis, punctuation-aware endpointing |
| Visual context without overloading the model | efficient | **2.6 %** of frames reach the model, 100 % of scenes kept, 38× fewer image tokens | keyframes chosen on scene change + camera settle |
| Visual-verbal accuracy | grounded | **63/63**, including memory of earlier scenes and a hard set (small text, clock, counting, false premise) | current view + keyframe memory |

> **Hardware disclosure.** The agent (VAD, speech recognition, speech synthesis, vision filtering,
> transport) runs on a laptop CPU (AMD Ryzen 5 5500U, no GPU). The VLM was **self-hosted with vLLM on a
> separate workstation with an NVIDIA RTX PRO 6000 Blackwell GPU (96 GB)**. Headline numbers were taken
> while that GPU was otherwise idle; a run while another user's jobs kept it at 100 % is reported too
> (p50 426 ms, p95 499 ms). A larger model, `Qwen3.6-35B-A3B-FP8`, was slower and less accurate on the same
> tests, so the 8B model is the default.
>
> **You do not need that hardware.** Use your own API key (Gemini, OpenAI, Groq, Claude, …), any
> OpenAI-compatible server, or the offline mock. Latency then depends on where the model runs.

## Quick start

Requirements: Linux (tested on Fedora and in a clean Debian container; macOS should work but is untested),
[uv](https://docs.astral.sh/uv/), Chrome or Chromium, and ffmpeg (only for the demo video and browser
check). uv installs Python 3.12 if needed.

```bash
git clone <this repository> && cd <repository folder>
make setup       # Python dependencies + on-device models (~420 MB, downloaded once into models/)
make run-mock    # no GPU or API key needed  ->  open http://localhost:8080
```

In Chrome, open http://localhost:8080, press **Start** and allow the camera and microphone.
**Wear headphones:** through laptop speakers the agent hears its own voice and interrupts itself.

The mock VLM only names the dominant colour in view, but everything around it is the real pipeline: VAD,
speech recognition, vision filtering, speech synthesis and barge-in. For real answers, choose a VLM:

```bash
cp .env.example .env   # uncomment one block and add your key
make run
```

| VLM option | Settings in `.env` | Notes |
|---|---|---|
| Your API key: Gemini, OpenAI, Groq, OpenRouter | `VA_LLM_BASE_URL`, `VA_LLM_MODEL`, the provider's key | any OpenAI-compatible vision model; Gemini has a free tier |
| Your API key: Claude | `VA_LLM_BACKEND=anthropic`, `ANTHROPIC_API_KEY` | official Anthropic SDK |
| Self-hosted vLLM (used for the benchmarks) | `VA_LLM_BASE_URL=http://<gpu-host>:8000/v1`, `VA_LLM_MODEL=Qwen/Qwen3-VL-8B-Instruct-FP8` | launch with [`deploy/vllm/serve.sh`](deploy/vllm/serve.sh) on an NVIDIA GPU with ≥ 24 GB |
| Local Ollama | `VA_LLM_BASE_URL=http://localhost:11434/v1`, `VA_LLM_MODEL=qwen3-vl:8b` | |

Ready-made blocks for each are in [`.env.example`](.env.example). Every setting is documented in
[`src/voiceagent/config.py`](src/voiceagent/config.py) and can be overridden with a `VA_<FIELD>` variable.

**Docker** works too: `docker compose up --build` runs the agent on :8080 with the VLM from `.env`, and
`docker compose --profile gpu up --build` also starts vLLM on the same NVIDIA host.

### Trying it live

Things worth trying, each showing one part of the system:

1. Hold up an object: *"What am I holding?"*
2. Show some text: *"What does this say?"*
3. *"Describe everything you can see in detail."* Interrupt halfway: *"Stop. What colour is my shirt?"*
4. Show one thing, then another: *"What did I show you before this?"*

The side panel shows each turn's time to first audio, VLM and TTS latency, and barge-in cancel time.

## Reproduce the results

| What | Command | Needs | Output |
|---|---|---|---|
| Demo video, offline | `make demo-mock` | ffmpeg | `docs/demo-simulation-mock.mp4` |
| Demo video, real VLM | `make demo-video` | a VLM in `.env`, ffmpeg | `docs/demo-simulation.mp4` |
| Test suite (26 tests, ~1 min) | `make test` | nothing | |
| Browser client check | `make browser-test` | Chrome, ffmpeg (`CHROME="flatpak run com.google.Chrome"` for Flatpak) | |
| Phase 1: VAD and endpointing | `make bench-vad` | nothing | `results/vad.json` |
| Phase 2: visual frame filtering | `make bench-vision` | nothing | `results/vision.json` |
| Phase 3: time to first audio + accuracy | `make bench-ttfab LABEL=<name>` | a VLM | `results/ttfab-<name>.json` |
| Phase 4: barge-in | `make bench-bargein LABEL=<name>` | a VLM | `results/bargein-<name>.json` |
| Result tables | `make report` | | `docs/RESULTS.md` |

Phases 3 and 4 also run without a GPU: prefix them with `VA_LLM_BACKEND=mock`. The mock has a fixed ~120 ms
first token. On the laptop above it gives p50 441 ms to first audio, a useful baseline for checking a
reproduction on your machine.

**How latency is measured.** The benchmarks start the agent as a separate process and stream real-time
microphone audio (32 ms frames, continuous, with silence between turns) and camera frames over the same
WebSocket protocol as the browser. Time to first audio is measured on the client, from the **exact last
speech sample** of the question to the **first agent audio byte received**. Client and server share
`CLOCK_MONOTONIC`, so there is no clock skew.

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs setup, lint and the full test suite on a
clean machine for every push.

## How it works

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

Ingestion, inference and playback are decoupled. Readers push into bounded queues, perception publishes
typed events on a per-session bus, and only the turn manager decides who is speaking. Heavy work (ASR,
TTS, JPEG decoding) runs on worker threads, so the event loop, and with it barge-in detection, is never
blocked.

* **Phase 1: streaming ingestion and VAD.** Silero VAD scores every 32 ms frame. A hysteresis state machine
  turns the scores into speech start, pause and end events. The end-of-turn silence (300–800 ms) adapts to
  whether the transcript so far sounds finished.
* **Phase 2: visual buffering.** Every frame gets a ~1 ms analysis: a reduced-size decode, a normalised
  thumbnail, a perceptual hash and a sharpness score. A keyframe is kept only when the scene changed *and*
  the camera settled, and it is the sharpest frame of that moment. The model receives the current view and
  the distinct keyframes from the utterance. Older scenes survive as one-line captions, and repeated views
  reuse identical image bytes so the VLM's prefix cache applies.
* **Phase 3: pipelined inference.** After 96 ms of silence the agent transcribes and starts the VLM and TTS
  *speculatively*, with the audio held behind a gate. When the end of the turn is confirmed, the gate
  opens and audio that is already synthesised plays at once. If the user keeps talking, the speculative
  answer is discarded unheard. The first clause is synthesised as soon as it is complete, and the KV
  cache is pre-warmed with the conversation and images while the user is still speaking.
* **Phase 4: barge-in.** Speech onset while the agent is generating or audible cancels the response task.
  That closes the VLM stream, which aborts generation on the server. Queued audio is purged and an
  `interrupt` goes out on a priority lane. The browser flushes its playback buffer and drops late packets
  by turn id, and the conversation history keeps only the part of the answer the user actually heard.

## Repository layout

```
src/voiceagent/
  server.py, session.py   FastAPI app, per-connection wiring, shared model resources
  transport/              wire protocol, priority writer, UI event forwarder
  audio/                  Silero VAD + endpointing state machine, ASR engines, audio pipeline
  vision/                 frame analysis + keyframe filter, vision pipeline, idle captioner
  dialogue/               turn manager (speculation, barge-in), response pipeline, chunker, prompt
  llm/                    OpenAI-compatible, Anthropic and mock VLM backends
  tts/                    Piper TTS (+ mock)
  sim/                    headless streaming client + reproducible speech/camera test assets
web/                      browser client (app.js, AudioWorklets, UI)
bench/                    one benchmark per phase, report generator, demo renderer
tests/                    pytest suite: units, backends against fake servers, real-model end-to-end
results/                  raw benchmark results (JSON) behind docs/RESULTS.md
deploy/vllm/serve.sh      GPU server launch script
scripts/                  model download, headless-browser check
```

## Limitations

* Speech recognition and synthesis are English-only CPU models. Piper's voice is clear but not expressive.
* Echo cancellation is the browser's. Through laptop speakers, leftover echo of the agent's own voice can
  trigger a false barge-in, so use headphones.
* Endpointing is acoustic plus a punctuation heuristic. Fragments that sound complete ("Look at this.") can
  end a turn early; the agent recovers when the user keeps talking.
* The accuracy evaluation uses synthetic scenes (including a harder set) and four public-domain photos. It
  checks grounding, reading, counting and memory, not broad visual knowledge.
