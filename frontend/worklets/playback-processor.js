/**
 * 24kHz PCM ring-buffer playback AudioWorkletProcessor.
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
    this._ringCapacity = 24000 * 30; // 30s ring buffer
    this._ring = new Float32Array(this._ringCapacity);
    this._writePtr = 0;
    this._readPtr = 0;
    this._available = 0;
    this._fracPos = 0;

    this._activeEpoch = 0;
    this._playedSourceSamples = 0;

    // 2.5ms linear ramp-down on flush to eliminate speaker clicks
    this._rampSamplesTotal = Math.max(16, Math.round(sampleRate * 0.0025));
    this._rampRemaining = 0;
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
        this._rampRemaining = this._rampSamplesTotal;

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
        this._playedSourceSamples = 0;
        return;
      }

      if (msg.type === "audio_chunk") {
        if (typeof msg.epoch === "number" && msg.epoch !== this._activeEpoch) {
          // Reject stale zombie packet
          return;
        }
        const int16 = new Int16Array(msg.pcm24k);
        this._pushSamples(int16);
      }
    };
  }

  _pushSamples(int16) {
    const n = int16.length;
    for (let i = 0; i < n; i++) {
      if (this._available >= this._ringCapacity) {
        // Drop oldest if buffer overflows
        this._readPtr = (this._readPtr + 1) % this._ringCapacity;
        this._available--;
      }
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
      } else if (this._available > 1) {
        if (this._ratio === 1) {
          sample = this._ring[this._readPtr];
          this._readPtr = (this._readPtr + 1) % this._ringCapacity;
          this._available--;
          this._playedSourceSamples++;
        } else {
          const idx0 = this._readPtr;
          const idx1 = (this._readPtr + 1) % this._ringCapacity;
          const s0 = this._ring[idx0];
          const s1 = this._ring[idx1];
          sample = s0 + (s1 - s0) * this._fracPos;
          this._fracPos += this._ratio;
          const step = Math.floor(this._fracPos);
          if (step > 0) {
            const advance = Math.min(step, this._available);
            this._readPtr = (this._readPtr + advance) % this._ringCapacity;
            this._available -= advance;
            this._playedSourceSamples += advance;
            this._fracPos -= step;
          }
        }
        this._lastOutSample = sample;
      } else if (this._available === 1) {
        sample = this._ring[this._readPtr];
        this._readPtr = (this._readPtr + 1) % this._ringCapacity;
        this._available = 0;
        this._playedSourceSamples++;
        this._lastOutSample = sample;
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
