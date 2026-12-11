/**
 * 16kHz mono Int16 PCM capture AudioWorkletProcessor.
 * Resamples from AudioContext sampleRate to 16000 Hz and emits exact 32ms (512-sample) frames.
 */
class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._targetRate = 16000;
    this._frameSamples = 512;
    this._ratio = sampleRate / this._targetRate;
    this._readOffset = 0;
    this._outBuffer = new Int16Array(this._frameSamples);
    this._outIdx = 0;
    this._prevSample = 0;
    this._muted = false;

    this.port.onmessage = (event) => {
      if (event.data && event.data.type === "set_muted") {
        this._muted = Boolean(event.data.muted);
      }
    };
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0 || !input[0]) {
      return true;
    }
    const channel = input[0];
    const len = channel.length;
    if (len === 0) {
      return true;
    }

    if (this._ratio === 1) {
      for (let i = 0; i < len; i++) {
        const s = this._muted ? 0 : Math.max(-1, Math.min(1, channel[i]));
        this._outBuffer[this._outIdx++] = s < 0 ? s * 32768 : s * 32767;
        if (this._outIdx >= this._frameSamples) {
          this._emitFrame();
        }
      }
      return true;
    }

    // Linear interpolation resampler to 16kHz
    let pos = this._readOffset;
    while (pos < len) {
      const idx0 = Math.floor(pos);
      const frac = pos - idx0;
      const s0 = idx0 < 0 ? this._prevSample : channel[idx0];
      const s1 = idx0 + 1 < len ? channel[idx0 + 1] : channel[len - 1];
      const interp = this._muted ? 0 : s0 + (s1 - s0) * frac;
      const clamped = Math.max(-1, Math.min(1, interp));
      this._outBuffer[this._outIdx++] = clamped < 0 ? clamped * 32768 : clamped * 32767;
      if (this._outIdx >= this._frameSamples) {
        this._emitFrame();
      }
      pos += this._ratio;
    }
    this._prevSample = channel[len - 1];
    this._readOffset = pos - len;
    return true;
  }

  _emitFrame() {
    const copy = new Int16Array(this._outBuffer);
    this.port.postMessage(
      { type: "audio_frame", pcm16: copy.buffer },
      [copy.buffer]
    );
    this._outIdx = 0;
  }
}

registerProcessor("capture-processor", CaptureProcessor);
