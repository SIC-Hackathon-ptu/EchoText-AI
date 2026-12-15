/**
 * AudioWorkletProcessor that captures microphone input, resamples to 16 kHz mono
 * PCM16, and posts ~0.5 s (8000-sample) chunks to the main thread.
 *
 * When the AudioContext runs natively at 16 kHz (ratio = 1.0), samples pass
 * through directly. When running at a higher hardware rate (e.g. 48 kHz or
 * 44.1 kHz), a 5-tap symmetric low-pass anti-aliasing filter is applied before
 * linear interpolation to avoid high-frequency aliasing.
 */
class Pcm16ResamplerProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = (options && options.processorOptions) || {};
    this.targetSampleRate = opts.targetSampleRate || 16000;
    this.chunkSamples = opts.chunkSamples || 8000;
    this.buffer = new Int16Array(this.chunkSamples);
    this.writeIndex = 0;

    // Fractional index in the current input block for continuous resampling.
    this.inputPos = 0;
    this.prevTail = new Float32Array(4);
    this.peak = 0;
    this.sentMeta = false;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0 || !input[0] || input[0].length === 0) {
      return true;
    }

    // Mix down to mono if multiple channels are supplied.
    const numChannels = input.length;
    const frameCount = input[0].length;
    let mono;
    if (numChannels === 1) {
      mono = input[0];
    } else {
      mono = new Float32Array(frameCount);
      for (let i = 0; i < frameCount; i++) {
        let sum = 0;
        for (let c = 0; c < numChannels; c++) {
          sum += input[c][i];
        }
        mono[i] = sum / numChannels;
      }
    }

    // sampleRate is the AudioContext input sample rate in AudioWorkletGlobalScope.
    const step = sampleRate / this.targetSampleRate;
    const needsAntiAlias = step > 1.05;

    if (!this.sentMeta) {
      this.sentMeta = true;
      this.port.postMessage({
        type: "meta",
        inputSampleRate: sampleRate,
        targetSampleRate: this.targetSampleRate,
        ratio: step,
        inputChannels: numChannels,
        blockSize: frameCount,
        chunkSamples: this.chunkSamples,
        antiAliasFilter: needsAntiAlias,
      });
    }

    // Prepend 4-sample tail from previous block so boundary interpolation and
    // 5-tap anti-aliasing filter are continuous across 128-sample render quanta.
    const padded = new Float32Array(4 + frameCount);
    padded.set(this.prevTail, 0);
    padded.set(mono, 4);

    let filtered = padded;
    if (needsAntiAlias) {
      filtered = new Float32Array(4 + frameCount);
      // 5-tap symmetric low-pass [0.1, 0.2, 0.4, 0.2, 0.1]
      for (let i = 2; i < 4 + frameCount - 2; i++) {
        filtered[i] =
          0.1 * padded[i - 2] +
          0.2 * padded[i - 1] +
          0.4 * padded[i] +
          0.2 * padded[i + 1] +
          0.1 * padded[i + 2];
      }
      // Edge fallback for the last 2 samples
      for (let i = Math.max(2, 4 + frameCount - 2); i < 4 + frameCount; i++) {
        filtered[i] = padded[i];
      }
    }

    // Offset by +4 inside `filtered` so index 4 corresponds to mono[0].
    let pos = this.inputPos + 4;
    const endPos = 4 + frameCount - (needsAntiAlias ? 2 : 0);

    while (pos < endPos) {
      let sampleValue;
      if (step === 1.0 && Math.abs(pos - Math.round(pos)) < 1e-6) {
        sampleValue = filtered[Math.round(pos)];
      } else {
        const idx0 = Math.floor(pos);
        const idx1 = Math.min(idx0 + 1, filtered.length - 1);
        const frac = pos - idx0;
        sampleValue = filtered[idx0] + (filtered[idx1] - filtered[idx0]) * frac;
      }

      const clamped = Math.max(-1, Math.min(1, sampleValue));
      const absVal = Math.abs(clamped);
      if (absVal > this.peak) {
        this.peak = absVal;
      }

      const int16 = Math.max(-32768, Math.min(32767, Math.round(clamped * 32767)));
      this.buffer[this.writeIndex++] = int16;

      if (this.writeIndex >= this.chunkSamples) {
        const out = this.buffer;
        const peakLevel = this.peak;
        this.port.postMessage(
          { type: "chunk", pcmBuffer: out.buffer, peak: peakLevel },
          [out.buffer]
        );
        this.buffer = new Int16Array(this.chunkSamples);
        this.writeIndex = 0;
        this.peak = 0;
      }

      pos += step;
    }

    // Keep last 4 raw samples for next block and shift phase into next block's coordinates.
    for (let k = 0; k < 4; k++) {
      this.prevTail[k] = padded[frameCount + k];
    }
    this.inputPos = pos - 4 - frameCount;

    return true;
  }
}

registerProcessor("pcm16-resampler", Pcm16ResamplerProcessor);
