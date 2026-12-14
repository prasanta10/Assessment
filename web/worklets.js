// AudioWorklet processors (run on the real-time audio thread).
//  - "capture":  mic -> anti-alias low-pass -> resample to 16 kHz -> Int16 frames of 512 samples
//  - "playback": queue of agent PCM chunks tagged by turn id; "flush" empties it instantly

class Biquad {
  // RBJ low-pass, Direct Form I
  constructor(fs, fc, q = Math.SQRT1_2) {
    const w0 = (2 * Math.PI * fc) / fs, a = Math.sin(w0) / (2 * q), c = Math.cos(w0);
    const a0 = 1 + a;
    this.b0 = (1 - c) / 2 / a0; this.b1 = (1 - c) / a0; this.b2 = this.b0;
    this.a1 = (-2 * c) / a0; this.a2 = (1 - a) / a0;
    this.x1 = this.x2 = this.y1 = this.y2 = 0;
  }
  step(x) {
    const y = this.b0 * x + this.b1 * this.x1 + this.b2 * this.x2 - this.a1 * this.y1 - this.a2 * this.y2;
    this.x2 = this.x1; this.x1 = x; this.y2 = this.y1; this.y1 = y;
    return y;
  }
}

class CaptureProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const o = (options && options.processorOptions) || {};
    this.target = o.targetRate || 16000;
    this.frame = o.frameSamples || 512;
    this.ratio = sampleRate / this.target;
    this.filters = this.ratio > 1 ? [new Biquad(sampleRate, this.target * 0.45), new Biquad(sampleRate, this.target * 0.45)] : [];
    this.next = 1; // position of the next output sample, relative to the previous input sample
    this.prev = 0;
    this.buf = new Int16Array(this.frame);
    this.n = 0;
  }
  emit(v) {
    v = v > 1 ? 1 : v < -1 ? -1 : v;
    this.buf[this.n++] = v * 32767;
    if (this.n === this.frame) {
      const out = this.buf;
      this.port.postMessage(out, [out.buffer]);
      this.buf = new Int16Array(this.frame);
      this.n = 0;
    }
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    for (let k = 0; k < ch.length; k++) {
      let y = ch[k];
      for (const f of this.filters) y = f.step(y);
      if (this.ratio === 1) { this.emit(y); continue; }
      while (this.next <= 1) {
        this.emit(this.prev + (y - this.prev) * this.next);
        this.next += this.ratio;
      }
      this.next -= 1;
      this.prev = y;
    }
    return true;
  }
}

class PlaybackProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.q = [];
    this.buffered = 0;
    this.turn = -1;
    this.played = new Map();
    this.playing = false;
    this.tick = 0;
    this.port.onmessage = (e) => {
      const m = e.data;
      if (m.type === "push") {
        this.q.push({ turn: m.turn, data: m.samples, off: 0 });
        this.buffered += m.samples.length;
      } else if (m.type === "flush") {
        this.q = [];
        this.buffered = 0;
        this.playing = false;
        this.port.postMessage({ type: "flushed", turn: m.turn, played: this.played.get(m.turn) || 0, t: m.t });
      }
    };
  }
  process(_inputs, outputs) {
    const out = outputs[0][0];
    let i = 0;
    while (i < out.length && this.q.length) {
      const h = this.q[0];
      const n = Math.min(out.length - i, h.data.length - h.off);
      out.set(h.data.subarray(h.off, h.off + n), i);
      h.off += n; i += n; this.buffered -= n;
      this.played.set(h.turn, (this.played.get(h.turn) || 0) + n);
      this.turn = h.turn;
      if (h.off >= h.data.length) this.q.shift();
    }
    if (i < out.length) {
      out.fill(0, i);
      if (this.playing && this.q.length === 0) {
        this.playing = false;
        this.port.postMessage({ type: "drained", turn: this.turn, played: this.played.get(this.turn) || 0 });
      }
    } else {
      this.playing = true;
    }
    if (this.playing && ++this.tick % 20 === 0) {
      this.port.postMessage({ type: "state", turn: this.turn, buffered: this.buffered, played: this.played.get(this.turn) || 0 });
    }
    return true;
  }
}

registerProcessor("capture", CaptureProcessor);
registerProcessor("playback", PlaybackProcessor);
