// Browser client: captures mic + camera, streams them over one WebSocket, plays agent speech,
// and renders live transcripts, keyframes and latency metrics.
"use strict";

const HDR = 20, AUDIO_IN = 0x01, VIDEO_IN = 0x02, AUDIO_OUT = 0x11;
const $ = (id) => document.getElementById(id);

const S = {
  ws: null, media: null, capCtx: null, playCtx: null, capNode: null, playNode: null,
  sessionId: sessionStorage.getItem("va_session") || null,
  outRate: 22050, seqA: 0, seqV: 0, videoTimer: null, running: false, backoff: 500,
  cancelled: new Set(), agentBubbles: new Map(), lastPlaybackReport: 0, rtt: null,
  pendingFlush: new Map(), stats: null,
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
  clearInterval(S.videoTimer);
  if (S.ws) S.ws.close();
  if (S.media) S.media.getTracks().forEach((t) => t.stop());
  if (S.capCtx) S.capCtx.close();
  if (S.playCtx) S.playCtx.close();
  Object.assign(S, { ws: null, media: null, capCtx: null, playCtx: null, capNode: null, playNode: null });
  $("start").disabled = false;
  $("stop").disabled = true;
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

  S.playCtx = new AudioContext({ sampleRate: S.outRate });
  await S.playCtx.audioWorklet.addModule("/static/worklets.js");
  S.playNode = new AudioWorkletNode(S.playCtx, "playback", { outputChannelCount: [1] });
  S.playNode.connect(S.playCtx.destination);
  S.playNode.port.onmessage = onPlaybackMsg;
  await Promise.all([S.capCtx.resume(), S.playCtx.resume()]);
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
    if (!S.running) return;
    setStatus("connecting", `Disconnected, retrying in ${Math.round(S.backoff / 100) / 10}s…`);
    setTimeout(() => S.running && connect(), S.backoff);
    S.backoff = Math.min(S.backoff * 2, 8000);
  };
}

function startVideo() {
  clearInterval(S.videoTimer);
  const fps = Number($("fps").value);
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
      setStatus("live", m.resumed ? `Live (session resumed, ${m.turns_in_history} turns kept)` : "Live");
      $("backend").textContent = `${m.config.llm} · ASR ${m.config.asr} · TTS ${m.config.tts}`;
      startVideo();
      break;
    case "vad": setVad(m.p, m.state); break;
    case "user_speech": $("user-live").classList.toggle("on", m.state === "start"); break;
    case "transcript":
      if (m.final) { $("user-live").textContent = ""; addUser(m); } else $("user-live").textContent = m.text + " …";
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
  $("agent-speaking").classList.add("on");
}

function onInterrupt(turn) {
  S.cancelled.add(turn);
  const t = performance.now();
  S.pendingFlush.set(turn, t);
  if (S.playNode) S.playNode.port.postMessage({ type: "flush", turn, t });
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
    $("agent-speaking").classList.remove("on");
  } else if (m.type === "drained") {
    sendJSON({ type: "playback", turn_id: m.turn, state: "done", buffered_ms: 0 });
    $("agent-speaking").classList.remove("on");
  } else if (m.type === "state") {
    const now = performance.now();
    if (now - S.lastPlaybackReport > 200) {
      S.lastPlaybackReport = now;
      sendJSON({ type: "playback", turn_id: m.turn, state: "playing", buffered_ms: (1000 * m.buffered) / S.outRate });
    }
  }
}

// ---------------------------------------------------------------- rendering
function setStatus(kind, text) {
  const el = $("status");
  el.dataset.kind = kind;
  el.textContent = text;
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

const f = (x) => (x === null || x === undefined ? "–" : Math.round(x));

function onTurnMetrics(m) {
  const r = m.metrics, b = agentBubble(m.turn_id);
  const ttfab = r.ttfab_from_speech_end_ms;
  const cls = ttfab === null ? "" : ttfab < 500 ? "ok" : "bad";
  b.querySelector(".chips").insertAdjacentHTML(
    "afterbegin",
    `<span class="chip ${cls}" title="user stopped speaking → first agent audio">TTFAB ${f(ttfab)} ms</span>` +
      `<span class="chip" title="end-of-turn decision → first audio">after endpoint ${f(r.ttfab_from_endpoint_ms)} ms</span>` +
      `<span class="chip" title="VLM time to first token">VLM ${f(r.llm_ttft_ms)} ms</span>` +
      `<span class="chip" title="first TTS chunk synthesis">TTS ${f(r.tts_first_ms)} ms</span>` +
      (r.image_tokens_est ? `<span class="chip" title="estimated visual tokens sent">${r.image_tokens_est} img tok</span>` : "")
  );
  $("last-ttfab").textContent = f(ttfab);
  $("last-ttfab").dataset.ok = ttfab !== null && ttfab < 500;
}

function addKeyframe(m) {
  const strip = $("keyframes");
  const fig = document.createElement("figure");
  fig.dataset.kf = m.id;
  fig.innerHTML = `<img alt="keyframe ${m.id}" src="data:image/jpeg;base64,${m.thumb}"><figcaption>keyframe #${m.id}</figcaption>`;
  strip.prepend(fig);
  while (strip.children.length > 8) strip.lastChild.remove();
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

setInterval(() => {
  sendJSON({ type: "ping", t: performance.now() });
  sendJSON({ type: "stats" });
}, 2000);

$("start").onclick = start;
$("stop").onclick = stop;
$("fps").onchange = startVideo;
$("reset").onclick = () => {
  sendJSON({ type: "reset" });
  $("log").innerHTML = "";
  $("keyframes").innerHTML = "";
  S.agentBubbles.clear();
};
