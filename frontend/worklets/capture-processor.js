/**
 * 16kHz mono Int16 PCM capture AudioWorkletProcessor.
 * Uses fractional-box anti-aliasing decimation from AudioContext sampleRate
 * to 16000 Hz and emits exact 32ms (512-sample) Int16 frames.
 */
class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._targetRate = 16000;
    this._frameSamples = 512;
    this._ratio = sampleRate / this._targetRate;
    this._inBuf = new Float32Array(4096);
    this._inLen = 0;
    this._readPos = 0;
    this._outBuffer = new Int16Array(this._frameSamples);
    this._outIdx = 0;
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

    if (this._ratio <= 1.001 && this._ratio >= 0.999) {
      for (let i = 0; i < len; i++) {
        const s = this._muted ? 0 : Math.max(-1, Math.min(1, channel[i]));
        this._outBuffer[this._outIdx++] = s < 0 ? s * 32768 : s * 32767;
        if (this._outIdx >= this._frameSamples) {
          this._emitFrame();
        }
      }
      return true;
    }

    // Append incoming quantum into scratch buffer
    if (this._inLen + len > this._inBuf.length) {
      const next = new Float32Array(Math.max(this._inBuf.length * 2, this._inLen + len));
      next.set(this._inBuf.subarray(0, this._inLen));
      this._inBuf = next;
    }
    if (this._muted) {
      this._inBuf.fill(0, this._inLen, this._inLen + len);
    } else {
      this._inBuf.set(channel, this._inLen);
    }
    this._inLen += len;

    // Fractional box-window anti-aliasing downsampler
    const ratio = this._ratio;
    while (this._readPos + ratio <= this._inLen) {
      const start = this._readPos;
      const end = start + ratio;
      const iStart = Math.floor(start);
      const iEnd = Math.floor(end);

      let acc = 0;
      if (iStart === iEnd) {
        acc = this._inBuf[iStart] * ratio;
      } else {
        acc += this._inBuf[iStart] * (iStart + 1 - start);
        for (let k = iStart + 1; k < iEnd; k++) {
          acc += this._inBuf[k];
        }
        if (end > iEnd && iEnd < this._inLen) {
          acc += this._inBuf[iEnd] * (end - iEnd);
        }
      }

      const avg = acc / ratio;
      const clamped = Math.max(-1, Math.min(1, avg));
      this._outBuffer[this._outIdx++] = clamped < 0 ? clamped * 32768 : clamped * 32767;
      if (this._outIdx >= this._frameSamples) {
        this._emitFrame();
      }
      this._readPos = end;
    }

    // Compact remaining fractional tail (< ratio samples)
    const consumed = Math.floor(this._readPos);
    if (consumed > 0) {
      const remaining = this._inLen - consumed;
      if (remaining > 0) {
        this._inBuf.copyWithin(0, consumed, this._inLen);
      }
      this._inLen = remaining;
      this._readPos -= consumed;
    }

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
