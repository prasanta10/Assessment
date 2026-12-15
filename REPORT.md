# Real-Time Multimodal Voice Agent: Technical Report

**Task:** an event-driven streaming assistant that ingests continuous webcam video and microphone audio,
reasons over both with a vision-language model (VLM), and streams speech back. It must reach a
time-to-first-audio-byte (TTFAB) under 500 ms after the user finishes speaking, and must cancel generation
and playback within 150 ms when the user interrupts.

**Environment.** Everything except the VLM runs on a laptop CPU: AMD Ryzen 5 5500U, 6 cores, no GPU,
14 GB RAM. That covers transport, VAD, ASR, TTS and vision filtering.

The VLM, **`Qwen/Qwen3-VL-8B-Instruct-FP8` served by vLLM 0.35**, was **self-hosted on a separate
workstation with an NVIDIA RTX PRO 6000 Blackwell Max-Q GPU (96 GB)**. It was reached over the campus
network (about 6 ms ping) through an SSH tunnel. vLLM was capped at 22 % of GPU memory, because the GPU is
shared with another user.

The headline numbers were measured while the GPU was **otherwise idle**. The first benchmark runs were made
while that user's training jobs held the GPU at **100 % utilization**. They are kept for reference because
they show what contention does: decoding slows to about 25–40 tokens/s and p95 TTFAB rises from 436 to
499 ms.

With the GPU idle, the larger `Qwen3.6-35B-A3B-FP8` was benchmarked against the 8 B model on the same cases
(Section 5). It was **slower and less accurate**, so the 8 B model remains the choice.

Anyone without such a machine can plug in their own API key (Gemini, Groq, OpenAI, Claude) or run the
offline mock backend; see the README.

**Live demo.** For the live recording, speech recognition also ran on that GPU: Whisper large-v3-turbo,
served by a second vLLM instance (Section 8). All benchmark figures below use the default on-device
recogniser (Moonshine on the laptop CPU) and were measured before the live-session fixes of Section 8.

### Results at a glance

| Criterion | Target | Measured (`Qwen3-VL-8B-Instruct-FP8`, idle GPU) |
|---|---|---|
| **TTFAB** from the user's last speech sample to the first agent audio byte, 63 turns | < 500 ms | **p50 355 ms, p90 429 ms, p95 436 ms**; **96.8 %** of turns under 500 ms (max 540 ms) |
| Visual-verbal accuracy (21 cases × 3 runs: colour, OCR, counting, shape, direction, photos, *temporal memory*, and a hard set) | correct and grounded | **100 %** (63/63); hard set 24/24 |
| **Barge-in**: VAD detection to VLM generation + TTS cancelled | < 150 ms | **0.14 ms** p50 (0.22 ms max) |
| Barge-in: user's first syllable to client told to stop playback | < 150 ms | **72 ms** p50 (73 ms max); 20/20 interrupted, **0** late audio packets |
| VAD: turn recall / false alarms, clean to 5 dB SNR | precise | **100 % / 0**; raw frame precision 0.99 |
| Visual filtering: frames that reach the model / scene recall | efficient | **2.6 %** of frames, **100 %** of scenes, 38× fewer visual tokens than streaming every frame |
| ASR word error rate on the spoken questions | — | 0.8 % |

The hard set covers:
- a room number in small print;
- an analog clock;
- counting circles among squares;
- a spatial relation;
- arithmetic on a card;
- a false premise ("what does the writing say?" with nothing written);
- a scene that has left the turn's image window and survives only as a caption.

The two of 63 turns over 500 ms (507 and 540 ms) were caused by VLM first-token outliers of 257 and 294 ms.

Earlier runs on the shared GPU, with the core 13 cases only:
- **Shared GPU:** p50 426 ms, p95 499 ms, 94.9 % under 500 ms.
- **Heavier contention:** p50 412 ms, p95 841 ms, 84.6 % under 500 ms. The tail came entirely from VLM
  first-token spikes of up to 750 ms while the co-tenant job saturated the GPU. That run also exposed a reset
  race in the vision memory (Section 4), which is now fixed.

---

## 1. How latency is defined and measured

A voice agent cannot respond the instant speech stops. It first has to decide that the user has
*finished*, and that decision takes some silence. We therefore report two numbers per turn:

| Metric | From | To | Meaning |
|---|---|---|---|
| **TTFAB (headline)** | the **last speech sample** of the user's utterance | the **first agent audio byte received by the client** | what the user perceives; includes the end-of-turn wait |
| TTFAB after endpoint | the end-of-turn decision on the server | first agent audio byte sent | system processing latency |

The headline number is measured by a benchmark client that behaves like the browser. It sends a
continuous 16 kHz microphone stream in real-time 32 ms frames (silence between turns), a camera stream at
8 fps, and simulated playback that answers interrupts. Questions are synthesised speech whose exact last
speech sample is known. Client and server run as **separate processes on one host** and share
`CLOCK_MONOTONIC`, so the measurement has sample-level precision and no clock skew. The server also logs a
per-stage timeline for every turn (endpoint, ASR, VLM first token, first clause, TTS, gate, first audio
sent) to `runs/*.jsonl`. The browser UI shows the server-side estimate live.

## 2. Architecture

```
Browser ── one WebSocket ──────────────────────────────────────────────────────────────┐
 mic AudioWorklet (48k→16k, 512-sample frames)  ─ binary AUDIO_IN ─┐                     │
 camera canvas → JPEG @ 8 fps                    ─ binary VIDEO_IN ─┤                     │
 playback AudioWorklet (flushable ring buffer)   ◀ binary AUDIO_OUT ┤ JSON control/events │
                                                                    ▼                     │
Server (asyncio, one event bus + task set per session)                                   │
 reader ─▶ AudioPipeline: Silero VAD → endpointer ─(speech events)─▶ TurnManager         │
        └▶ VisionPipeline: cheap analysis → keyframes ─(memory)────▶   speculation, gate,│
                                                                       barge-in, prompt  │
 TurnManager ─▶ Response task: VLM stream ─▶ clause chunker ─▶ Piper TTS (thread)        │
 Outbound writer (priority control lane) ◀── audio / UI events / interrupt ──────────────┘
```

**Event-driven decoupling.** Ingestion, inference and rendering never call each other directly.
- *Ingestion:* the socket reader timestamps each packet and pushes it into a bounded queue. Audio is never
  dropped. Video uses a latest-frame-wins queue of size 2, so frames are dropped first under load.
- *Perception:* the `AudioPipeline` and `VisionPipeline` tasks publish typed events (`SpeechStarted`,
  `SpeechPaused`, `SpeechResumed`, `SpeechEnded`, `Keyframe`, …) on a per-session `EventBus`. Every
  subscriber gets its own queue, so a slow consumer cannot stall a producer.
- *Turn-taking:* the `TurnManager` is the only component that decides when to answer or stop. It owns
  speculation, gating, barge-in and prompt assembly.
- *Rendering:* the `UIForwarder` and metrics only subscribe. A single `Outbound` writer serialises the
  socket and has a priority lane for control messages.

**Threading.** CPU-heavy model calls run on single-worker thread pools, one each for ASR, TTS and vision.
ONNX Runtime releases the GIL, so these calls run in parallel with the event loop, and a single worker keeps
each model's calls ordered. The event loop only does microsecond-scale work plus the VAD (0.2 ms per
32 ms frame), so barge-in detection is never queued behind a transcription or a synthesis.

**Wire protocol.** Binary media frames carry a 20-byte header: kind, sequence, stream id and sender
timestamp. Agent audio is tagged with its **turn id**, so the client can discard packets of a cancelled
turn that were already in flight. Control and events are JSON: `hello`, `vad`, `transcript`, `agent_text`,
`interrupt`, `turn_metrics`, `keyframe`, `ping`/`pong`, `playback`, `interrupt_ack`, `reset`.

**Robustness.** The transport has:
- exponential-backoff reconnect in the client;
- **session resume**: conversation state survives a reconnect for 10 minutes, keyed by a session id;
- WebSocket keepalive pings;
- client-side backpressure: camera frames are skipped when `bufferedAmount` grows, audio never is;
- server-side bounded queues;
- tolerance of bursty delivery: frames are re-timed from the packet arrival time and sample count, and
  there is a test where audio arrives in 128 ms bursts;
- per-turn error isolation: if the VLM is unreachable the agent apologises instead of crashing the session.

## 3. Phase 1: Streaming ingestion and voice activity detection

**Capture.** An AudioWorklet in the browser low-passes the microphone signal (two cascaded biquads at
0.45 × 16 kHz) and resamples it to 16 kHz. It ships exactly 512-sample (32 ms) Int16 frames, which is the
Silero VAD window, so the server never re-buffers. Echo cancellation, noise suppression and automatic gain
control come from `getUserMedia`.

**VAD.** Silero VAD v5 runs on ONNX Runtime at 0.2 ms per frame, with state carried across frames. It feeds a
hysteresis **endpointing state machine** that is separate from the model and unit-tested on its own:

```
SILENCE ─(3 frames ≥ 0.5)─▶ SPEECH ─(96 ms < 0.35)─▶ PAUSED ─(endpoint silence)─▶ SILENCE
                              ▲                        │
                              └──(64 ms ≥ 0.5) RESUMED─┘
```

* *Onset* needs 96 ms of confident speech, which rejects clicks and keyboard noise. The onset time is
  back-dated to the first speech frame, and a 320 ms pre-roll buffer is fed to ASR so the first phoneme is
  not lost.
* *PAUSED* is a **speculative** end of turn, reached after 96 ms of silence. *ENDED* is the confirmed
  endpoint. A *RESUMED* transition lets the turn manager discard a speculative answer if the user keeps
  talking (Section 5).
* **Semantic endpointing.** The transcript computed at the pause sets the endpoint:

  | Transcript | Example | Endpoint |
  |---|---|---|
  | ends with `?` or `!` (two or more words), or `.` (four or more words) | "What's up?", a full sentence | **300 ms** |
  | an unpunctuated question or request that does not end on a dangling word | "are you shy", "what is this" | **300 ms** |
  | a standalone greeting or thanks | "Hello", "Thank you" | **300 ms** |
  | ends with a comma or a dangling word | "know is,", "the", "what color is", "tell me" | **800 ms** |
  | anything else | no opinion | **420 ms** (default) |

  Short statements ("Look at this.", "Okay.") get no shortening: they often open a longer turn. The
  question and greeting rules were added after live sessions (Section 8), where real speech often reached
  the recogniser without final punctuation.
* *Barge-in mode.* While the agent is talking, onset needs a higher probability (0.6) but only 64 ms, which
  makes detection faster and resists echo.

**ASR choice.** We compared candidate models on this CPU, using synthetic questions from a voice that is not
the agent's, with realistic pre-roll:

| Model (sherpa-onnx, int8) | WER | Latency at end of utterance |
|---|---|---|
| NeMo FastConformer streaming transducer (80 ms) | 3.6 % | 165 ms (tail padding) |
| Kroko streaming zipformer | 14.5 % | 20 ms (truncates sentence endings) |
| Moonshine-tiny (2026) | 4.8 % | ~43 ms for 2.2 s of audio |
| **Moonshine-base (2026), chosen** | **1.2 %** | ~75 ms for 2.2 s of audio |

Moonshine is not a streaming model, but its cost scales with audio length and is **hidden by speculation**:
it runs during the pause, before the endpoint is confirmed. Its result is cached by the amount of voiced
audio seen, so a confirmed endpoint with no new speech reuses the transcript at zero cost. A guard removes
seq2seq repetition loops.

On real speech from the laptop's far-field microphone, Moonshine-base made more mistakes than on these
synthetic voices. An optional `openai` backend therefore sends each utterance to any OpenAI-compatible
transcription endpoint: Whisper large-v3-turbo on the GPU host, Groq or OpenAI (Section 8).

**VAD evaluation** (`bench/bench_vad.py`). The test signal is a 130 s stream: 36 turns in 3 voices at
varied speaking rates, 8 of them containing a deliberate 250–450 ms hesitation, plus clicks and keyboard
bursts in the gaps. It was mixed with white noise and replayed frame by frame through the same code as the
server, with semantic endpointing done by the real ASR at each pause:

| SNR | Frame P / R (raw Silero) | Turn recall | False alarms | Splits (hesitation / plain) | End-of-turn p50 |
|---|---|---|---|---|---|
| clean | 0.99 / 0.97 | 100 % | 0 | 1 / 0 | 338 ms |
| 20 dB | 0.99 / 0.96 | 100 % | 0 | 2 / 0 | 339 ms |
| 10 dB | 0.99 / 0.93 | 100 % | 0 | 2 / 0 | 322 ms |
| 5 dB | 0.99 / 0.91 | 100 % | 0 | 0 / 0 | 326 ms |
| *energy VAD, 10 dB* | 1.00 / 0.23 | 94 % | 0 | 7 / 6 | — |

How to read this table:
- Silero keeps 100 % turn recall with **zero false alarms down to 5 dB SNR**. The adaptive energy baseline
  fires on clicks when the audio is clean and collapses at 10 dB.
- Semantic endpointing ends turns **about 115 ms sooner** than a fixed 420 ms endpoint (≈320–340 vs
  ≈440–460 ms after the true end of speech).
- It also splits fewer hesitation turns than the fixed endpoint: 5 vs 12 across the four noise levels.
- The remaining splits come from fragments that genuinely sound complete. In the live system the barge-in
  path recovers them: the premature answer is cut off and both halves stay in the conversation history.
- Onset is confirmed about 100 ms after speech starts (64 ms in barge-in mode).

## 4. Phase 2: Dynamic visual buffering and token optimisation

The model never sees raw video. Frames go through a **cost cascade**:

1. **About 1 ms per frame, for every frame.** The JPEG is decoded at 1/4 scale in the DCT domain (libjpeg
   scaling via PIL `draft`, YCbCr) and four signatures are computed:
   - a 64×48 **z-normalised luma thumbnail**, which is illumination invariant;
   - a 64-bit **dHash**;
   - an 8×6 **chroma grid**, which catches a red mug swapped for a blue one (a change luma alone misses);
   - **Laplacian variance**, as a sharpness score.
2. **About 0.1 ms per frame: keyframe decision.** A frame is committed only if:
   - the scene **changed** against the last keyframe, measured by a *shift-tolerant* z-MAD (minimum over
     ±1 thumbnail pixel, so hand shake does not count), dHash distance and chroma distance, and the change
     persisted for 2 frames; **and**
   - the camera has **settled**, meaning frame-to-frame motion stayed low for 2 frames.

   The committed frame is the **sharpest frame of the settled run**. If the camera never settles, the
   sharpest frame of the last 0.5 s is committed after 1.5 s. Slow drift triggers a refresh every 20 s.
3. **About 7.5 ms, only for frames that reach memory or a prompt:** a full decode, resize to 448 px and JPEG
   re-encode.

**Calibration.** Thresholds come from measured distributions on noisy, jittered, exposure-shifted synthetic
camera frames, not from guesses:

| Signal | Same scene (p95) | Different scenes | Threshold |
|---|---|---|---|
| Shift-aligned z-MAD | ≈ 0.20 | ≥ 0.375 (p5) | 0.33 |
| Chroma distance | ≈ 3.7 | ≥ 8 (min) | 7.0 |

**What the model receives each turn:**
- the **current view** (the sharpest recent frame at the end of the utterance);
- up to one **distinct keyframe from during the utterance**, labelled "Camera earlier", for "what did I
  just show you?";
- a one-line **visual timeline** of older scenes. These come from background captions that run only while
  nobody is talking and are cancelled the moment the user speaks.

Images from past turns are dropped beyond the previous turn, so context stays bounded however long the
session runs.

The "during the utterance" window opens **6 s before speech onset**. It was widened from 4 s after the
benchmark showed that a scene shown just before the user started talking should travel as an image, not
only as a caption.

A `reset` bumps an epoch counter, so a keyframe that was still being encoded when the context was reset is
discarded instead of leaking into the next conversation. The first real-model run found exactly that race.

**Byte-stable images and prefix caching.** If the current view is perceptually identical to an image already
in the prompt, the model gets a short text note instead of a second copy. If it matches an earlier keyframe,
the *same bytes* are reused. Because the prompt is ordered stable-first (system, then history, then the
current turn), vLLM's automatic prefix caching can reuse the KV of the system prompt, the history and even
the image tokens. While the user is still talking, the agent **pre-warms** that prefix: a one-token request
with history plus the current view, so at the endpoint only the transcript tokens need prefill.

**Evaluation** (`bench/bench_vision.py`): 2 865 frames from 3 synthetic 8 fps sessions. They contain
24 scene segments each, joined by cuts, pans with motion blur and hand occlusion, with shake, exposure drift
and revisits inside scenes:

| Policy | Frames forwarded | Visual tokens / min | Scene recall | Clean (non-transition) picks | Picks per scene |
|---|---|---|---|---|---|
| **ours** | **2.6 %** | **1 754** | **100 %** | **100 %** | **1.03** |
| naive frame difference | 11.5 % | 7 703 | 100 % | 22.6 % | 1.00 |
| uniform 1 fps | 12.5 % | 8 431 | 100 % | 92.0 % | 4.60 |
| every frame | 100 % | 67 271 | 100 % | 91.0 % | 36.3 |

**What this shows:**
- The filter keeps every scene while sending **38× fewer visual tokens** than streaming the video and
  **4.8× fewer** than 1 fps sampling.
- It never forwards a mid-pan or occluded frame. Naive differencing forwards exactly those 77 % of the time.
- A scene is captured about 210 ms after it settles.
- The CPU cost is 1 ms per frame, against 7.5 ms if every frame were fully decoded.

## 5. Phase 3: Pipelined streaming inference

**Speculative turn start with an audio gate.** This is the core latency idea:

```
user stops ─96 ms─▶ PAUSED: ASR snapshot (~60 ms) → select images → start VLM + TTS  (gate CLOSED)
            ─300–800 ms─▶ ENDED: transcript unchanged? → open gate → held audio leaves at once
                          user resumed?                → cancel; nothing was heard
```

The pipeline gets a 200–700 ms head start, so most of the VLM and TTS latency happens *inside* the
end-of-turn silence the system has to wait for anyway. Text and audio produced behind the gate are held, so
the UI and the speaker never see a speculative answer that is later discarded.

**Streaming and pipelining.**
- The VLM streams tokens into a **clause chunker**. The first chunk is cut at the first clause boundary or
  after 4 words, because it alone determines TTFAB. Later chunks follow sentences, for better prosody.
  Markdown, emoji and URLs are stripped.
- Generation and synthesis run as two concurrent tasks joined by a queue: chunk *n+1* is generated while
  chunk *n* is synthesised and played.
- Piper (VITS, ONNX) synthesises a 4-word clause in about 50–70 ms on this CPU (real-time factor ≈ 0.04).
- Audio leaves in 80 ms slices.

**VLM serving.**
- vLLM serves `Qwen3-VL-8B-Instruct-FP8` with:
  - block-scaled FP8 CUTLASS kernels on Blackwell (sm_120);
  - automatic prefix caching;
  - CUDA graphs;
  - the FlashInfer sampler;
  - a 16 k context cap.
- The launch script also supports `Qwen3.6-35B-A3B-FP8`, a mixture-of-experts model with about 3 B active
  parameters. Thinking is disabled per request, and decoding uses multi-token-prediction speculation. It was
  measured against the 8 B model below and lost.
- The agent keeps the HTTP connection warm (a keepalive every 15 s and a warm-up request at startup), so no
  turn pays a connection setup.
- The system prompt asks for one or two short spoken sentences that lead with the answer.

**Results** (`bench/bench_ttfab.py`). 21 cases × 3 repetitions with two different user voices. Each case
resets the context, streams its camera timeline, then asks the question by voice. The VLM is
`Qwen3-VL-8B-Instruct-FP8` on the otherwise idle Blackwell GPU.

| Stage (ms) | p50 | p90 | p95 | max |
|---|---|---|---|---|
| **TTFAB: last speech sample → first audio byte (client)** | **355** | **429** | **436** | **540** |
| end-of-turn wait (VAD silence after the last voiced frame) | 289 | 290 | 291 | 416 |
| TTFAB after the endpoint decision (server) | 37 | 98 | 127 | 196 |
| ASR snapshot (during the pause) | 52 | 70 | 75 | 79 |
| VLM time to first token | 101 | 168 | 183 | 294 |
| first clause tokens | 4 | 37 | 46 | 91 |
| TTS of the first clause | 42 | 63 | 66 | 80 |

**How the budget composes.**
- The pipeline starts at the 96 ms speculative pause and then needs about 52 + 101 + 4 + 42 ≈ 200 ms.
- Its first audio is therefore ready ~300 ms after the last voiced frame, i.e. a median 23 ms after the
  confirmed endpoint at ~290 ms.
- The client sees it ~355 ms after the last speech sample. The difference is the 32 ms VAD frame and the
  transport.
- Without speculation the same stages would start at the endpoint, and TTFAB would be roughly
  290 + 200 + 30 ≈ 520 ms.

The remaining critical path is the VLM's first token. That covers image preprocessing plus prefill of the
uncached tail of the prompt. On the shared GPU, the co-tenant held decode at 25–40 tokens/s, and the first
clause alone took 80 ms. Idle, it takes 4 ms.

**Accuracy and context efficiency.**
- **100 % visual-verbal accuracy (63/63)**: synthetic scenes 21/21, real photos 12/12, temporal memory 6/6,
  hard set 24/24.
  - Example answers from the core set: "The sign says OPEN 24 HOURS", "Forty-two", "Three stars", "A tabby
    cat with green eyes", and for "what colour was the shape you saw before this one?", "Orange".
  - From the hard set: "Room 214", "The clock shows seven thirty", "There are seven circles visible in the
    image", "There is no writing visible in the image".
  - "What did the sign I showed you earlier say?" is answered with "OPEN 24 HOURS" from the idle captioner's
    timeline, because that keyframe is no longer in the image window.
- A typical turn sends a single 448×336 image (≈140 visual tokens). Turns where the scene changed while the
  user spoke send two images (280 tokens).
- The whole prompt is ≈375 tokens, of which a median **320 (85 %) are served from vLLM's prefix cache**.
- ASR word error rate on the spoken questions is 0.8 %; every turn was answered from a speculative start.

**Does a bigger VLM help?** With the GPU idle, `Qwen3.6-35B-A3B-FP8` was run through the same 63 turns. It
is a 35 B mixture-of-experts model with ~3 B active parameters and hybrid Gated-DeltaNet/attention layers,
served with MTP speculative decoding at 55 % of GPU memory.

| VLM (idle GPU, 63 turns) | TTFAB p50 | TTFAB p95 | < 500 ms | VLM first token p50 | cached prompt tokens | accuracy (core / hard) |
|---|---|---|---|---|---|---|
| **`Qwen3-VL-8B-Instruct-FP8`** | **355 ms** | **436 ms** | 96.8 % | **101 ms** | 320 of 376 | **39/39 / 24/24** |
| `Qwen3.6-35B-A3B-FP8` | 407 ms | 474 ms | 96.8 % | 153 ms | 0 of 388 | 39/39 / 21/24 |

- **It is slower.** Its hybrid layers can reuse cached state only at the 1 088-token block boundaries vLLM
  chooses for this architecture. Our whole prompt is ~390 tokens, so prefix caching and KV pre-warming never
  hit, and every turn re-encodes the full prompt. MTP made decoding very fast (the first clause takes 1 ms),
  but the first clause is only four words, so that does not offset the lost cache.
- **It is not more accurate.** It answered "six circles" for seven in all three runs, and matched the 8 B
  model everywhere else.
- **Verdict:** on this workload model size is not the bottleneck; first-token latency is, and it depends on
  prefix-cache reuse. The 8 B model stays the default. The larger model remains a one-line change
  (`VA_LLM_MODEL`, see the README).

## 6. Phase 4: Interruption handling (barge-in)

A confirmed speech onset while the agent is generating or still audible triggers the following, in order,
without waiting on any model:

1. `Outbound.interrupt(turn)` purges every queued audio packet of that turn and puts `interrupt` at the
   **front** of the control lane.
2. The response task is cancelled. This cancels both the generation and the synthesis task. Closing the
   streaming HTTP response makes vLLM **abort the generation on the GPU**, which a test against a fake
   server verifies. A TTS call already in flight finishes on its thread (under 70 ms) and its result is
   discarded.
3. The browser's playback worklet empties its ring buffer on the next 128-sample render quantum (≈ 6 ms at
   22 kHz) and replies with `interrupt_ack`, carrying the exact number of samples played and the flush time.
   Any packet of that turn still in flight is dropped by turn id.
4. The assistant message in the history is **truncated to what the user actually heard** and marked
   "(interrupted)", so the next answer does not assume the user heard the rest.

Echo safety: browser acoustic echo cancellation is combined with a stricter VAD threshold while the agent
speaks. Headphones are recommended for the live demo.

**Results** (`bench/bench_bargein.py`). 20 long descriptions from the real VLM, each interrupted by voice at
a random 0.3–2.5 s after the first audio:

| Barge-in latency | p50 | p95 | max |
|---|---|---|---|
| VAD detection → VLM stream and TTS cancelled (server) | **0.14 ms** | 0.22 ms | 0.22 ms |
| VAD detection → `interrupt` queued to the client | 0.14 ms | 0.21 ms | 0.22 ms |
| user's speech onset → barge-in confirmed by VAD | 64.8 ms | 65.5 ms | 65.6 ms |
| **user's speech onset → client told to stop (end to end)** | **72.3 ms** | 73.3 ms | 73.4 ms |

All 20 answers were interrupted, and **no audio packet of a cancelled turn reached the client after its
interrupt**. The figures are the same with the shared GPU and with the 35 B model (72 ms p50, 0 late
packets), because cancellation never waits on the model.

Cancellation is effectively instantaneous: it is a task cancel plus a queue purge, never waiting on a model.
The end-to-end figure is dominated by the 64 ms of speech the VAD needs before it is confident a barge-in is
not a cough or click.

**In a real browser** (`scripts/browser_e2e.py --bargein`: headless Chrome with a fake microphone that
interrupts the agent mid-answer):

| Measure | Result |
|---|---|
| server cancel | 0.24 ms |
| playback AudioWorklet flush, measured as `postMessage` → worklet → acknowledgement | **0.5 ms** |
| audio the browser reports having played | 3 866 ms |
| server's estimate of audio played | 3 869 ms |

So playback stops within one audio render quantum of the interrupt arriving. The history is truncated to
what the user actually heard, accurate to within a few milliseconds.

Adding it up, playback stops about **72 ms after the user's first syllable**, well inside the 150 ms budget.

## 7. Engineering, testing and reproducibility

* **Code:** `src/voiceagent` holds the subpackages `transport`, `audio`, `vision`, `dialogue`, `llm`, `tts`
  and `sim`. Configuration is a single dataclass with an environment override for every field (`VA_*`).
  There are three VLM backends:
  - OpenAI-compatible: vLLM, SGLang, Ollama, Gemini, Groq, OpenAI;
  - Anthropic: official SDK, effort control, server-side refusal fallback;
  - mock: deterministic and offline.
* **Tests (`make test`, 27 tests):**
  - unit tests: endpointer transitions, chunker, transcript clean-up, prompt and context bounds, the frame
    filter under pans, lighting drift and noise, and a turn whose speculative answer finished before
    the endpoint still being timed;
  - **end-to-end over a real WebSocket with the real VAD, ASR and TTS models:** visual turn with
    speculation, barge-in (cancel under 150 ms and no late packets), mid-sentence hesitation, reconnect
    and resume, bursty network;
  - both VLM clients against fake streaming servers: wire format, usage parsing, and cancellation stopping
    the server's token stream.
* **Browser test (`make browser-test`):** headless Chrome with a fake microphone (WAV) and camera (Y4M)
  drives the real web client end to end. It found and fixed an ordering bug where a speculative turn's
  first text delta reached the UI before the turn's transcript.
* **Benchmarks:** one script per phase, with JSON results in `results/`, aggregated into
  `docs/RESULTS.md` by `make report`. A scripted simulation session is rendered to MP4 by
  `make demo-video`, or fully offline with the mock VLM by `make demo-mock`.
* **Setup:** `make setup` (uv plus model download), `make run`, Docker and Compose (with an optional vLLM
  GPU profile), `deploy/vllm/serve.sh` for the GPU server, and copy-paste `.env` settings for every
  provider in the README.
* **Clean-machine check:** GitHub Actions CI runs `make setup`, `make lint` (ruff) and `make test` on a fresh
  Ubuntu runner for every push. The same steps were run in a clean container limited to 2 CPU cores.

## 8. Hardening from live sessions

The benchmarks drive the agent from a lightweight scripted client. Using the real browser client live,
with a person speaking into the laptop microphone while recording the screen, exposed problems the
benchmarks did not. They were fixed and re-tested on 15 December.

**Where live turns went over 500 ms.** The per-turn logs showed two causes.

| Cause | What the logs showed | Fix |
|---|---|---|
| End-of-turn wait | Live transcripts were often unpunctuated ("are you shy") or short ("What's up?"). The hint then had no opinion (420 ms wait) or wrongly said "unfinished": "what is this" waited 800 ms. | The rules in Section 3: short questions, unpunctuated questions and requests, and greetings count as finished; a trailing "this" or "that" is the object of a question. Those turns now wait 300 ms. On `bench_vad` the end-of-turn p50 fell to 322–339 ms (from 334–343 ms) with fewer hesitation splits (5 vs 7 of 32). |
| CPU contention | First-clause TTS took 225–280 ms while the browser, the camera and the screen recorder shared the laptop CPU, against 42 ms p50 in the benchmark. | ONNX Runtime thread pools capped: Piper at 4 threads (it used the library default), Moonshine at 2 (was 4). |

Effect of the thread caps, with other processes spinning on the CPU to imitate the browser and recorder:

| p50 / p90 (ms) | Idle CPU | 6 busy processes | 10 busy processes |
|---|---|---|---|
| Piper first clause, library default | 103 / 145 | 321 / 355 | 287 / 421 |
| **Piper first clause, 4 threads** | **61 / 66** | **105 / 115** | **147 / 195** |
| Moonshine, 2.2 s question, 4 threads | 85 / 93 | 167 / 192 | 329 / 499 |
| **Moonshine, 2.2 s question, 2 threads** | **82 / 86** | **129 / 137** | **216 / 236** |

End to end, the old settings with 6 busy processes gave a TTFAB p50 of 663 ms (21 turns, 1 under 500 ms):
on a laptop, the CPU left over by the browser and the recorder matters as much as the model. The full
end-to-end benchmark has not yet been repeated with the new settings.

**Speech recognition on the GPU (optional).** Moonshine-base is small. On the far-field laptop microphone
it produced transcripts such as "any here we properly" for "can you hear me properly". The new `openai`
backend sends each utterance, as WAV over one keep-alive connection, to an OpenAI-compatible transcription
endpoint. Whisper large-v3-turbo runs on the same GPU as the VLM in a second vLLM instance
(`deploy/vllm/serve_asr.sh`, about 8 GB). On the same audio:

| | Moonshine-base (laptop CPU, 2 threads) | Whisper large-v3-turbo (GPU, over the SSH tunnel) |
|---|---|---|
| Latency p50, 1–4 s questions | 61–67 ms on an idle CPU, rising under load | 64–70 ms, independent of laptop load |
| With room noise at 5 dB SNR | "What is ranging in this box?", "To stride everything you can see…" | both correct |

The live demo used this backend. Moonshine stays the default so the project runs without a GPU, and the
same backend works with Groq's or OpenAI's Whisper and the user's own key.

**Other fixes from live use.**
- **Missing timing on short answers.** A short speculative answer could be fully synthesised before the
  endpoint. The turn was then recorded before its held audio left the outbound writer, so it had no TTFAB.
  The turn is now recorded after the first packet is sent (with a regression test).
- **Stale web client.** Browsers cached the old page because the server sent no cache headers. The page
  and its scripts are now served with `Cache-Control: no-cache`.
- **Speaker echo.** Through laptop speakers, leftover echo of the agent's voice triggered false barge-ins.
  Headphones avoid it (Section 9).
- **Web client.** It was redesigned around the measurements: an agent-state indicator driven by the
  microphone and playback levels, a TTFAB gauge against the 500 ms budget, a per-turn latency chart and
  session statistics. Its animation is capped at 30 fps to leave the CPU to the agent.

## 9. Limitations and next steps

* **Transport:** WebSocket over TCP is ideal on a LAN but suffers head-of-line blocking on lossy links. A
  WebRTC/Opus transport (e.g. aiortc) would fit behind the same `Outbound` and reader interfaces.
* **Speech recognition by default:** the on-device Moonshine-base model is fast but makes mistakes on
  far-field, accented, conversational speech. Use the Whisper backend when a GPU or an API key is available.
* **Acoustic echo:** echo cancellation is left to the browser. Through laptop speakers, leftover echo of the
  agent's own voice can pass the barge-in threshold, and the agent stops mid-answer (seen in live testing;
  headphones avoid it). A fix that keeps the 150 ms stop: pause playback at the onset, cancel only once the
  speech contains words that are not an echo of the reply being played, and otherwise resume.
* **Endpointing:** acoustic plus punctuation only. A small learned turn-detection model could cut the
  300–420 ms end-of-turn wait further without more false endpoints.
* **TTS:** Piper is fast but not expressive. A streaming neural TTS on the GPU server would improve quality
  at a similar first-chunk latency, once the network round trip is included.
* **Evaluation scope:** the accuracy eval uses synthetic scenes (including a harder set) plus four
  public-domain photos. It tests grounding, reading, counting and short-term visual memory, not open-world
  recognition.
* **GPU load:** the headline numbers come from an otherwise idle GPU. Under a co-tenant at 100 % utilization,
  p95 TTFAB rose to 499 ms (and to 841 ms in the worst run), so a production deployment should reserve its GPU.
* **Hybrid-attention VLMs:** models such as Qwen3.5/3.6 get no prefix-cache reuse on prompts this short in
  vLLM 0.35. A pre-warm request that ends exactly where the final prompt diverges could recover it.
