/**
 * 24kHz PCM ring-buffer playback AudioWorkletProcessor.
 * - Continuous fractional-phase linear resampling from 24000 Hz -> globalThis.sampleRate.
 * - 60ms jitter pre-buffer per epoch to eliminate inter-clause choppiness.
 * - Tracks exact played_samples -> played_ms per active epoch.
 * - Drops zombie chunks whose epoch !== activeEpoch.
 * - Supports <3ms soft linear ramp-down flush on barge-in.
 * - Emits live agentRms (~16ms cadence) for avatar lip-sync animation.
 */
class PlaybackProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._sourceRate = 24000;
    this._ratio = this._sourceRate / sampleRate;
    // 10 s @ 24 kHz to start; grows when a long reply arrives faster than it plays (replies
    // are generated far faster than real time, so a 30 s answer can be buffered at once).
    this._ringCapacity = 240000;
    this._ring = new Float32Array(this._ringCapacity);
    this._writePtr = 0;
    this._readPtr = 0;
    this._available = 0;
    this._fracPos = 0;

    this._activeEpoch = 0;
    this._playedSourceSamples = 0;

    // 24ms jitter pre-buffer (576 samples @ 24kHz) for snappy first-audio start
    this._prebufferSamples = Math.round(this._sourceRate * 0.024);
    this._buffering = true;
    this._streamEnded = false;

    // 2.5ms linear ramp-down on flush/underrun + 2ms fade-in on resume
    this._rampSamplesTotal = Math.max(16, Math.round(sampleRate * 0.0025));
    this._rampRemaining = 0;
    this._fadeInTotal = Math.max(16, Math.round(sampleRate * 0.002));
    this._fadeInRemaining = 0;
    this._lastOutSample = 0;

    // ~16ms RMS reporting cadence
    this._rmsWindowSamples = Math.max(128, Math.round(sampleRate * 0.016));
    this._rmsAccum = 0;
    this._rmsCount = 0;
    this._ackCounter = 0;

    this.port.onmessage = (event) => {
      const msg = event.data;
      if (!msg) return;

      if (msg.type === "flush") {
        const prevEpoch = this._activeEpoch;
        const playedMs = (this._playedSourceSamples / this._sourceRate) * 1000.0;
        const newEpoch = typeof msg.epoch === "number" ? msg.epoch : prevEpoch + 1;

        this._activeEpoch = newEpoch;
        this._readPtr = 0;
        this._writePtr = 0;
        this._available = 0;
        this._fracPos = 0;
        this._playedSourceSamples = 0;
        this._buffering = true;
        this._streamEnded = false;
        this._fadeInRemaining = 0;
        this._rampRemaining = Math.abs(this._lastOutSample) > 1e-4 ? this._rampSamplesTotal : 0;

        this.port.postMessage({
          type: "flushed",
          previousEpoch: prevEpoch,
          epoch: newEpoch,
          playedMs,
        });
        return;
      }

      if (msg.type === "set_epoch") {
        this._activeEpoch = msg.epoch;
        this._readPtr = 0;
        this._writePtr = 0;
        this._available = 0;
        this._fracPos = 0;
        this._playedSourceSamples = 0;
        this._buffering = true;
        this._streamEnded = false;
        this._fadeInRemaining = 0;
        return;
      }

      if (msg.type === "stream_end") {
        if (typeof msg.epoch !== "number" || msg.epoch === this._activeEpoch) {
          this._streamEnded = true;
          if (this._buffering && this._available > 0) {
            this._buffering = false;
            this._fadeInRemaining = this._fadeInTotal;
          }
        }
        return;
      }

      if (msg.type === "audio_chunk") {
        if (typeof msg.epoch === "number" && msg.epoch !== this._activeEpoch) {
          // Reject stale zombie packet
          return;
        }
        const int16 = new Int16Array(msg.pcm24k);
        this._pushSamples(int16);
        if (this._buffering && (this._available >= this._prebufferSamples || this._streamEnded)) {
          this._buffering = false;
          this._fadeInRemaining = this._fadeInTotal;
        }
      }
    };
  }

  _grow(minCapacity) {
    const capacity = Math.max(this._ringCapacity * 2, minCapacity);
    const ring = new Float32Array(capacity);
    for (let i = 0; i < this._available; i++) {
      ring[i] = this._ring[(this._readPtr + i) % this._ringCapacity];
    }
    this._ring = ring;
    this._ringCapacity = capacity;
    this._readPtr = 0;
    this._writePtr = this._available;
  }

  _pushSamples(int16) {
    const n = int16.length;
    if (this._available + n > this._ringCapacity) this._grow(this._available + n);
    for (let i = 0; i < n; i++) {
      this._ring[this._writePtr] = int16[i] / 32768.0;
      this._writePtr = (this._writePtr + 1) % this._ringCapacity;
      this._available++;
    }
  }

  process(_inputs, outputs) {
    const output = outputs[0];
    if (!output || output.length === 0) return true;
    const ch0 = output[0];
    const frames = ch0.length;

    for (let i = 0; i < frames; i++) {
      let sample = 0;

      if (this._rampRemaining > 0) {
        const gain = this._rampRemaining / this._rampSamplesTotal;
        sample = this._lastOutSample * gain;
        this._rampRemaining--;
        if (this._rampRemaining === 0) {
          this._lastOutSample = 0;
        }
      } else if (!this._buffering && this._available >= 1) {
        const s0 = this._ring[this._readPtr];
        const s1 =
          this._available > 1
            ? this._ring[(this._readPtr + 1) % this._ringCapacity]
            : s0;
        sample = s0 + (s1 - s0) * this._fracPos;

        if (this._fadeInRemaining > 0) {
          const fadeIn = 1.0 - this._fadeInRemaining / this._fadeInTotal;
          sample *= fadeIn;
          this._fadeInRemaining--;
        }

        this._fracPos += this._ratio;
        while (this._fracPos >= 1.0 && this._available > 0) {
          this._fracPos -= 1.0;
          this._readPtr = (this._readPtr + 1) % this._ringCapacity;
          this._available--;
          this._playedSourceSamples++;
        }

        this._lastOutSample = sample;

        if (this._available === 0 && !this._streamEnded) {
          // Soft ramp on mid-stream underrun and re-engage 60ms jitter buffer
          this._buffering = true;
          this._fracPos = 0;
          if (Math.abs(this._lastOutSample) > 1e-4) {
            this._rampRemaining = this._rampSamplesTotal;
          }
        }
      } else {
        this._lastOutSample = 0;
      }

      ch0[i] = sample;
      for (let c = 1; c < output.length; c++) {
        output[c][i] = sample;
      }

      this._rmsAccum += sample * sample;
      this._rmsCount++;

      if (this._rmsCount >= this._rmsWindowSamples) {
        const rms = Math.min(1.0, Math.sqrt(this._rmsAccum / this._rmsCount) * 2.5);
        const playedMs = (this._playedSourceSamples / this._sourceRate) * 1000.0;
        this.port.postMessage({
          type: "rms",
          rms,
          epoch: this._activeEpoch,
          playedMs,
          bufferedSamples: this._available,
        });
        this._rmsAccum = 0;
        this._rmsCount = 0;
        this._ackCounter++;
        if (this._ackCounter >= 5 && this._available > 0) {
          this._ackCounter = 0;
          this.port.postMessage({
            type: "ack",
            epoch: this._activeEpoch,
            playedMs,
          });
        }
      }
    }

    return true;
  }
}

registerProcessor("playback-processor", PlaybackProcessor);
