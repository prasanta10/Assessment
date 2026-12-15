// Browser client: captures mic + camera, streams them over one WebSocket, plays agent speech,
// and renders live transcripts, keyframes, the agent's state and latency telemetry.
"use strict";

const HDR = 20, AUDIO_IN = 0x01, VIDEO_IN = 0x02, AUDIO_OUT = 0x11;
const BUDGET_MS = 500;
const $ = (id) => document.getElementById(id);

const S = {
  ws: null, media: null, capCtx: null, playCtx: null, capNode: null, playNode: null,
  sessionId: sessionStorage.getItem("va_session") || null,
  outRate: 22050, seqA: 0, seqV: 0, videoTimer: null, running: false, backoff: 500,
  cancelled: new Set(), agentBubbles: new Map(), lastPlaybackReport: 0, rtt: null,
  pendingFlush: new Map(), stats: null,
  // UI state
  live: false, micAn: null, outAn: null, userSpeaking: false, agentAudible: false,
  thinkingSince: 0, interruptedUntil: 0, ttfabs: [], keyframes: 0,
};

function packet(kind, seq, payload) {
  const buf = new ArrayBuffer(HDR + payload.byteLength);
  const dv = new DataView(buf);
  dv.setUint8(0, kind);
  dv.setUint32(4, seq >>> 0, true);
  dv.setUint32(8, 0, true);
  dv.setFloat64(12, performance.now(), true);
  new Uint8Array(buf, HDR).set(new Uint8Array(payload.buffer || payload, payload.byteOffset || 0, payload.byteLength));
  return buf;
}

function sendJSON(obj) {
  if (S.ws && S.ws.readyState === WebSocket.OPEN) S.ws.send(JSON.stringify(obj));
}

// ---------------------------------------------------------------- lifecycle
async function start() {
  $("start").disabled = true;
  setStatus("starting", "Requesting camera and microphone…");
  const health = await fetch("/api/health").then((r) => r.json()).catch(() => null);
  if (health && health.sample_rate) S.outRate = health.sample_rate;
  try {
    S.media = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
      video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 15 } },
    });
  } catch (e) {
    setStatus("error", "Camera/microphone permission denied: " + e.message);
    $("start").disabled = false;
    return;
  }
  $("video").srcObject = S.media;
  await setupAudio();
  S.running = true;
  $("stop").disabled = false;
  connect();
}

function stop() {
  S.running = false;
  setLive(false);
  clearInterval(S.videoTimer);
  if (S.ws) S.ws.close();
  if (S.media) S.media.getTracks().forEach((t) => t.stop());
  if (S.capCtx) S.capCtx.close();
  if (S.playCtx) S.playCtx.close();
  Object.assign(S, { ws: null, media: null, capCtx: null, playCtx: null, capNode: null, playNode: null, micAn: null, outAn: null });
  $("video").srcObject = null;
  $("start").disabled = false;
  $("stop").disabled = true;
  setAgentAudible(false);
  setVad(0, "silence");
  setStatus("idle", "Stopped");
}

async function setupAudio() {
  S.capCtx = new AudioContext();
  await S.capCtx.audioWorklet.addModule("/static/worklets.js");
  const src = S.capCtx.createMediaStreamSource(S.media);
  S.capNode = new AudioWorkletNode(S.capCtx, "capture", { processorOptions: { targetRate: 16000, frameSamples: 512 } });
  S.capNode.port.onmessage = (e) => {
    if (S.ws && S.ws.readyState === WebSocket.OPEN) S.ws.send(packet(AUDIO_IN, S.seqA++, e.data));
  };
  const mute = S.capCtx.createGain();
  mute.gain.value = 0;
  src.connect(S.capNode).connect(mute).connect(S.capCtx.destination);
  S.micAn = analyser(S.capCtx, src); // level for the orb only; the stream itself is untouched

  S.playCtx = new AudioContext({ sampleRate: S.outRate });
  await S.playCtx.audioWorklet.addModule("/static/worklets.js");
  S.playNode = new AudioWorkletNode(S.playCtx, "playback", { outputChannelCount: [1] });
  S.playNode.connect(S.playCtx.destination);
  S.playNode.port.onmessage = onPlaybackMsg;
  S.outAn = analyser(S.playCtx, S.playNode);
  await Promise.all([S.capCtx.resume(), S.playCtx.resume()]);
}

function analyser(ctx, node) {
  const an = ctx.createAnalyser();
  an.fftSize = 512;
  an.smoothingTimeConstant = 0.6;
  node.connect(an);
  an.buf = new Float32Array(an.fftSize);
  return an;
}

function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  S.ws = ws;
  setStatus("connecting", "Connecting…");
  ws.onopen = () => {
    S.backoff = 500;
    ws.send(JSON.stringify({ type: "hello", session_id: S.sessionId, client: "browser" }));
  };
  ws.onmessage = onMessage;
  ws.onclose = () => {
    clearInterval(S.videoTimer);
    setLive(false);
    if (!S.running) return;
    setStatus("connecting", `Disconnected, retrying in ${Math.round(S.backoff / 100) / 10}s…`);
    setTimeout(() => S.running && connect(), S.backoff);
    S.backoff = Math.min(S.backoff * 2, 8000);
  };
}

function startVideo() {
  clearInterval(S.videoTimer);
  const fps = Number($("fps").value);
  updateCamMeta();
  if (!fps) return;
  const v = $("video"), c = document.createElement("canvas"), ctx = c.getContext("2d");
  S.videoTimer = setInterval(() => {
    const ws = S.ws;
    if (!ws || ws.readyState !== WebSocket.OPEN || !v.videoWidth) return;
    if (ws.bufferedAmount > 512 * 1024) return; // client-side backpressure: skip video, never audio
    const w = 640, h = Math.round((640 * v.videoHeight) / v.videoWidth);
    c.width = w; c.height = h;
    ctx.drawImage(v, 0, 0, w, h);
    c.toBlob((b) => b && b.arrayBuffer().then((buf) => ws.readyState === 1 && ws.send(packet(VIDEO_IN, S.seqV++, new Uint8Array(buf)))), "image/jpeg", 0.75);
  }, 1000 / fps);
}

// ---------------------------------------------------------------- server messages
function onMessage(ev) {
  if (ev.data instanceof ArrayBuffer) return onAudio(ev.data);
  const m = JSON.parse(ev.data);
  switch (m.type) {
    case "hello":
      S.sessionId = m.session_id;
      sessionStorage.setItem("va_session", m.session_id);
      setStatus("live", m.resumed ? `Live · session resumed (${m.turns_in_history} turns)` : "Live");
      $("backend").textContent = `${m.config.llm} · ASR ${m.config.asr} · TTS ${m.config.tts}`;
      setLive(true);
      startVideo();
      break;
    case "vad":
      setVad(m.p, m.state);
      S.userSpeaking = m.state !== "silence";
      break;
    case "user_speech": $("user-live").classList.toggle("on", m.state === "start"); break;
    case "transcript":
      if (m.final) {
        $("user-live").textContent = "";
        S.thinkingSince = performance.now();
        addUser(m);
      } else $("user-live").textContent = m.text + " …";
      break;
    case "agent_text": agentBubble(m.turn_id).querySelector(".txt").textContent += m.delta; scrollLog(); break;
    case "turn_metrics": onTurnMetrics(m); break;
    case "interrupt": onInterrupt(m.turn_id); break;
    case "bargein": {
      const b = S.agentBubbles.get(m.turn_id);
      if (b) b.querySelector(".chips").insertAdjacentHTML("beforeend", `<span class="chip warn">barge-in · cancelled in ${m.cancel_ms} ms</span>`);
      break;
    }
    case "keyframe": addKeyframe(m); break;
    case "caption": { const k = document.querySelector(`[data-kf="${m.id}"] figcaption`); if (k) k.textContent = m.text; break; }
    case "pong": S.rtt = performance.now() - m.t; break;
    case "stats": S.stats = m; renderStats(); break;
  }
}

function onAudio(buf) {
  const dv = new DataView(buf);
  if (dv.getUint8(0) !== AUDIO_OUT) return;
  const turn = dv.getUint32(8, true);
  if (S.cancelled.has(turn) || !S.playNode) return; // late packet of an interrupted turn
  const pcm = new Int16Array(buf, HDR);
  const f32 = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) f32[i] = pcm[i] / 32768;
  S.playNode.port.postMessage({ type: "push", turn, samples: f32 }, [f32.buffer]);
  S.thinkingSince = 0;
  setAgentAudible(true);
}

function onInterrupt(turn) {
  S.cancelled.add(turn);
  const t = performance.now();
  S.pendingFlush.set(turn, t);
  if (S.playNode) S.playNode.port.postMessage({ type: "flush", turn, t });
  S.interruptedUntil = t + 900;
  S.thinkingSince = 0;
  const b = S.agentBubbles.get(turn);
  if (b) b.classList.add("interrupted");
}

function onPlaybackMsg(e) {
  const m = e.data;
  if (m.type === "flushed") {
    const t0 = S.pendingFlush.get(m.turn);
    S.pendingFlush.delete(m.turn);
    const played_ms = (1000 * m.played) / S.outRate;
    sendJSON({ type: "interrupt_ack", turn_id: m.turn, played_ms, flush_ms: t0 ? performance.now() - t0 : null });
    setAgentAudible(false);
  } else if (m.type === "drained") {
    sendJSON({ type: "playback", turn_id: m.turn, state: "done", buffered_ms: 0 });
    setAgentAudible(false);
  } else if (m.type === "state") {
    const now = performance.now();
    if (now - S.lastPlaybackReport > 200) {
      S.lastPlaybackReport = now;
      sendJSON({ type: "playback", turn_id: m.turn, state: "playing", buffered_ms: (1000 * m.buffered) / S.outRate });
    }
  }
}

// ---------------------------------------------------------------- rendering
const f = (x) => (x === null || x === undefined ? "–" : Math.round(x));

function setStatus(kind, text) {
  const el = $("status");
  el.dataset.kind = kind;
  el.textContent = text;
  el.title = text;
}

function setLive(on) {
  S.live = on;
  document.body.toggleAttribute("data-live", on);
  updateCamMeta();
}

function setAgentAudible(on) {
  S.agentAudible = on;
  $("agent-speaking").classList.toggle("on", on);
}

function updateCamMeta() {
  const v = $("video"), fps = Number($("fps").value);
  $("cam-meta").textContent = !S.live ? "offline" : !fps ? "camera off" : `${v.videoWidth || 640}×${v.videoHeight || 480} · ${fps} fps`;
}

function setVad(p, state) {
  $("vad-bar").style.width = `${Math.round(p * 100)}%`;
  $("vad-state").textContent = state;
  $("vad-state").dataset.state = state;
}

function scrollLog() {
  const log = $("log");
  log.scrollTop = log.scrollHeight;
}

function addUser(m) {
  const d = document.createElement("div");
  d.className = "msg user";
  const tags = [m.speculative ? `<span class="chip ok">speculative start</span>` : "", m.images ? `<span class="chip">${m.images} image${m.images > 1 ? "s" : ""}</span>` : `<span class="chip">no new image</span>`].join("");
  d.innerHTML = `<div class="txt"></div><div class="chips">${tags}</div>`;
  d.querySelector(".txt").textContent = m.text;
  $("log").appendChild(d);
  agentBubble(m.turn_id);
  scrollLog();
}

function agentBubble(turn) {
  let b = S.agentBubbles.get(turn);
  if (!b) {
    b = document.createElement("div");
    b.className = "msg agent";
    b.innerHTML = `<div class="txt"></div><div class="chips"></div>`;
    $("log").appendChild(b);
    S.agentBubbles.set(turn, b);
  }
  return b;
}

function onTurnMetrics(m) {
  const r = m.metrics, b = agentBubble(m.turn_id);
  const ttfab = r.ttfab_from_speech_end_ms;
  const cls = ttfab === null || ttfab === undefined ? "" : ttfab < BUDGET_MS ? "ok" : "bad";
  b.querySelector(".chips").insertAdjacentHTML(
    "afterbegin",
    `<span class="chip ${cls}" title="user stopped speaking → first agent audio">TTFAB ${f(ttfab)} ms</span>` +
      `<span class="chip" title="end-of-turn decision → first audio">after endpoint ${f(r.ttfab_from_endpoint_ms)} ms</span>` +
      `<span class="chip" title="VLM time to first token">VLM ${f(r.llm_ttft_ms)} ms</span>` +
      `<span class="chip" title="first TTS chunk synthesis">TTS ${f(r.tts_first_ms)} ms</span>` +
      (r.image_tokens_est ? `<span class="chip" title="estimated visual tokens sent">${r.image_tokens_est} img tok</span>` : "")
  );
  S.thinkingSince = 0;
  if (ttfab === null || ttfab === undefined) return;
  $("last-ttfab").textContent = f(ttfab);
  $("last-ttfab").dataset.ok = ttfab < BUDGET_MS;
  $("last-endpoint").textContent = `${f(r.ttfab_from_endpoint_ms)} ms`;
  $("last-vlm").textContent = `${f(r.llm_ttft_ms)} ms`;
  $("last-tts").textContent = `${f(r.tts_first_ms)} ms`;
  setGauge(ttfab);
  S.ttfabs.push(ttfab);
  drawSpark();
}

// 270° gauge from 0 to 2 × budget; the budget mark sits at the top.
const RING = 2 * Math.PI * 50, SWEEP = 0.75 * RING;
function setGauge(ms) {
  const arc = $("gauge-arc");
  const frac = ms === null ? 0 : Math.min(ms / (2 * BUDGET_MS), 1);
  arc.style.strokeDasharray = `${(SWEEP * frac).toFixed(2)} ${RING.toFixed(2)}`;
  if (ms === null) delete arc.dataset.ok;
  else arc.dataset.ok = ms < BUDGET_MS;
}

function drawSpark() {
  const svg = $("spark"), w = Math.max(svg.clientWidth, 120), h = 58, pad = 6;
  const xs = S.ttfabs.slice(-24);
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  $("turn-count").textContent = `${S.ttfabs.length} turn${S.ttfabs.length === 1 ? "" : "s"}`;
  if (!xs.length) {
    svg.innerHTML = `<text class="sp-empty" x="${w / 2}" y="${h / 2 + 4}" text-anchor="middle">waiting for the first turn</text>`;
    return;
  }
  const top = Math.max(2 * BUDGET_MS, ...xs) * 1.05;
  const X = (i) => (xs.length === 1 ? w / 2 : pad + (i * (w - 2 * pad)) / (xs.length - 1));
  const Y = (v) => h - pad - (v / top) * (h - 2 * pad);
  const pts = xs.map((v, i) => `${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join(" ");
  const yb = Y(BUDGET_MS).toFixed(1);
  svg.innerHTML =
    `<defs><linearGradient id="sp-fill" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#3ee0ff" stop-opacity=".28"/><stop offset="1" stop-color="#3ee0ff" stop-opacity="0"/></linearGradient></defs>` +
    `<line class="sp-budget" x1="0" x2="${w}" y1="${yb}" y2="${yb}"/>` +
    `<text class="sp-label" x="${w}" y="${yb - 4}" text-anchor="end">${BUDGET_MS} ms</text>` +
    (xs.length > 1 ? `<polygon points="${X(0)},${h - pad} ${pts} ${X(xs.length - 1)},${h - pad}" fill="url(#sp-fill)"/><polyline class="sp-line" points="${pts}"/>` : "") +
    xs.map((v, i) => `<circle cx="${X(i).toFixed(1)}" cy="${Y(v).toFixed(1)}" r="3" class="${v < BUDGET_MS ? "ok" : "bad"}"/>`).join("");
}

function addKeyframe(m) {
  const strip = $("keyframes");
  const fig = document.createElement("figure");
  fig.dataset.kf = m.id;
  fig.innerHTML = `<img alt="keyframe ${m.id}" src="data:image/jpeg;base64,${m.thumb}"><figcaption>keyframe #${m.id}</figcaption>`;
  strip.prepend(fig);
  while (strip.children.length > 8) strip.lastChild.remove();
  S.keyframes += 1;
  $("kf-count").textContent = `${S.keyframes} stored`;
  const cam = $("camera");
  cam.classList.remove("flash");
  void cam.offsetWidth; // restart the animation
  cam.classList.add("flash");
}

function renderStats() {
  const s = S.stats, v = s.vision || {}, mt = (s.summary && s.summary.metrics) || {};
  const row = (label, key) => {
    const x = mt[key];
    return `<tr><th>${label}</th><td>${x ? f(x.p50) : "–"}</td><td>${x ? f(x.p90) : "–"}</td><td>${x ? x.n : 0}</td></tr>`;
  };
  $("stats").innerHTML =
    `<table><thead><tr><th></th><th>p50</th><th>p90</th><th>n</th></tr></thead><tbody>` +
    row("TTFAB from speech end (ms)", "ttfab_from_speech_end_ms") +
    row("TTFAB after endpoint (ms)", "ttfab_from_endpoint_ms") +
    row("VLM first token (ms)", "llm_ttft_ms") +
    row("Barge-in cancel (ms)", "bargein_detect_to_cancelled_ms") +
    row("Client flush (ms)", "client_flush_ms") +
    `</tbody></table>` +
    `<dl><dt>Frames in</dt><dd>${v.frames_in ?? "–"}</dd><dt>Keyframes</dt><dd>${v.keyframes ?? "–"}</dd>` +
    `<dt>Full decodes</dt><dd>${v.full_decode_ratio !== undefined ? (100 * v.full_decode_ratio).toFixed(1) + "%" : "–"}</dd>` +
    `<dt>Analyse / frame</dt><dd>${v.analyze_ms_avg ?? "–"} ms</dd>` +
    `<dt>Speculative hit/miss</dt><dd>${s.speculative_hits}/${s.speculative_misses}</dd>` +
    `<dt>RTT</dt><dd>${S.rtt === null ? "–" : S.rtt.toFixed(1) + " ms"}</dd></dl>`;
}

// ---------------------------------------------------------------- agent state orb
const STATES = {
  offline: { label: "Standby", c: ["#4a5a80", "#2a3658"] },
  connecting: { label: "Connecting", c: ["#ffb547", "#8b5cff"] },
  listening: { label: "Listening", c: ["#3ee0ff", "#4f7dff"] },
  hearing: { label: "Hearing you", c: ["#3cf2a6", "#3ee0ff"] },
  thinking: { label: "Thinking", c: ["#8b5cff", "#3ee0ff"] },
  speaking: { label: "Speaking", c: ["#ff4fd8", "#8b5cff"] },
  interrupted: { label: "Interrupted", c: ["#ffb547", "#ff5a76"] },
};

function uiState() {
  const now = performance.now();
  if (!S.running) return "offline";
  if (!S.live) return "connecting";
  if (now < S.interruptedUntil) return "interrupted";
  if (S.agentAudible) return "speaking";
  if (S.userSpeaking) return "hearing";
  if (S.thinkingSince && now - S.thinkingSince < 10000) return "thinking";
  return "listening";
}

function level(an) {
  if (!an) return 0;
  an.getFloatTimeDomainData(an.buf);
  let s = 0;
  for (let i = 0; i < an.buf.length; i++) s += an.buf[i] * an.buf[i];
  return Math.sqrt(s / an.buf.length);
}

function rgba(hex, a) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}

const ORB = { level: 0, last: 0, state: "", c1: [74, 90, 128], c2: [42, 54, 88] };
const REDUCED = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function mix(cur, hex, k) {
  const n = parseInt(hex.slice(1), 16), t = [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  for (let i = 0; i < 3; i++) cur[i] += (t[i] - cur[i]) * k;
  return `#${cur.map((x) => Math.round(x).toString(16).padStart(2, "0")).join("")}`;
}

function drawOrb(ts) {
  requestAnimationFrame(drawOrb);
  if (ts - ORB.last < 33) return; // ~30 fps is plenty and keeps the CPU free for the agent
  ORB.last = ts;
  const state = uiState();
  if (state !== ORB.state) {
    ORB.state = state;
    document.body.dataset.state = state;
    $("orb-state").textContent = STATES[state].label;
  }
  const cv = $("orb"), w = cv.clientWidth, h = cv.clientHeight;
  if (!w || !h) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
    cv.width = Math.round(w * dpr);
    cv.height = Math.round(h * dpr);
  }
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  let target = 0;
  if (state === "speaking") target = level(S.outAn) * 5;
  else if (state === "hearing") target = level(S.micAn) * 7;
  else if (state === "listening") target = level(S.micAn) * 3;
  else if (state === "thinking") target = 0.18;
  ORB.level += (Math.min(1, target) - ORB.level) * (target > ORB.level ? 0.45 : 0.12);
  const lv = ORB.level;
  const t = (ts / 1000) * (REDUCED ? 0.25 : 1);
  const c1 = mix(ORB.c1, STATES[state].c[0], 0.12), c2 = mix(ORB.c2, STATES[state].c[1], 0.12);
  const cx = w / 2, cy = h * 0.41, R = Math.min(w, h) * 0.24;

  // halo
  const halo = ctx.createRadialGradient(cx, cy, R * 0.2, cx, cy, R * 2.1);
  halo.addColorStop(0, rgba(c1, 0.32 + 0.35 * lv));
  halo.addColorStop(0.45, rgba(c2, 0.1 + 0.12 * lv));
  halo.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = halo;
  ctx.fillRect(0, 0, w, h);

  ctx.globalCompositeOperation = "lighter";
  // HUD tick ring, slowly rotating
  const ticks = 72, rt = R * 1.48, rot = t * 0.12;
  for (let i = 0; i < ticks; i++) {
    const a = rot + (i / ticks) * Math.PI * 2, major = i % 6 === 0;
    const r0 = rt, r1 = rt + (major ? 7 : 3.5);
    ctx.beginPath();
    ctx.moveTo(cx + r0 * Math.cos(a), cy + r0 * Math.sin(a));
    ctx.lineTo(cx + r1 * Math.cos(a), cy + r1 * Math.sin(a));
    ctx.strokeStyle = rgba(major ? c1 : c2, major ? 0.5 : 0.28);
    ctx.lineWidth = major ? 1.4 : 1;
    ctx.stroke();
  }
  // "thinking": orbiting arc segments
  if (state === "thinking" || state === "connecting") {
    for (let j = 0; j < 3; j++) {
      const a0 = t * 2.2 + (j * Math.PI * 2) / 3;
      ctx.beginPath();
      ctx.arc(cx, cy, R * 1.3, a0, a0 + 0.85);
      ctx.strokeStyle = rgba(j % 2 ? c2 : c1, 0.85);
      ctx.lineWidth = 2.2;
      ctx.lineCap = "round";
      ctx.stroke();
    }
  }
  // fluid rings that deform with the voice level
  for (let k = 0; k < 4; k++) {
    ctx.beginPath();
    for (let i = 0; i <= 120; i++) {
      const a = (i / 120) * Math.PI * 2;
      const wob = 0.5 * Math.sin(3 * a + t * (1.3 + 0.35 * k) + k) + 0.3 * Math.sin(5 * a - t * (0.9 + 0.3 * k) + 2 * k) + 0.2 * Math.sin(7 * a + t * 1.7 - k);
      const r = R * (1 + 0.035 * k) + R * (0.035 + 0.3 * lv) * wob;
      const x = cx + r * Math.cos(a), y = cy + r * Math.sin(a);
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    }
    ctx.closePath();
    ctx.strokeStyle = rgba(k % 2 ? c2 : c1, 0.62 - k * 0.11);
    ctx.lineWidth = 1.7 - k * 0.25;
    ctx.stroke();
  }
  ctx.globalCompositeOperation = "source-over";
  // glassy core
  const core = ctx.createRadialGradient(cx - R * 0.28, cy - R * 0.32, R * 0.05, cx, cy, R * (0.9 + 0.12 * lv));
  core.addColorStop(0, "rgba(255,255,255,0.85)");
  core.addColorStop(0.18, rgba(c1, 0.75));
  core.addColorStop(0.7, rgba(c2, 0.45));
  core.addColorStop(1, rgba(c2, 0.05));
  ctx.beginPath();
  ctx.arc(cx, cy, R * (0.74 + 0.14 * lv), 0, Math.PI * 2);
  ctx.fillStyle = core;
  ctx.fill();
}

// ---------------------------------------------------------------- wiring
setInterval(() => {
  sendJSON({ type: "ping", t: performance.now() });
  sendJSON({ type: "stats" });
}, 2000);

$("start").onclick = start;
$("stop").onclick = stop;
$("fps").onchange = startVideo;
$("video").onloadedmetadata = updateCamMeta;
$("reset").onclick = () => {
  sendJSON({ type: "reset" });
  $("log").innerHTML = "";
  $("keyframes").innerHTML = "";
  S.agentBubbles.clear();
  S.ttfabs = [];
  S.keyframes = 0;
  $("kf-count").textContent = "0 stored";
  for (const id of ["last-ttfab", "last-endpoint", "last-vlm", "last-tts"]) $(id).textContent = "–";
  delete $("last-ttfab").dataset.ok;
  setGauge(null);
  drawSpark();
};
window.addEventListener("resize", drawSpark);
drawSpark();
requestAnimationFrame(drawOrb);
