/**
 * AudioWorkletProcessor that captures microphone input, resamples to 16 kHz mono
 * via linear interpolation with phase continuity, converts to PCM16, and posts
 * ~0.5 s (8000-sample) chunks to the main thread.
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
    this.prevSample = 0;
    this.hasPrev = false;

    this.peak = 0;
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

    while (this.inputPos < frameCount) {
      let sampleValue;
      if (this.inputPos < 0) {
        // Interpolate between prevSample (at -1) and mono[0] (at 0).
        const frac = this.inputPos + 1;
        sampleValue = this.prevSample + (mono[0] - this.prevSample) * frac;
      } else {
        const idx0 = Math.floor(this.inputPos);
        const idx1 = idx0 + 1;
        const frac = this.inputPos - idx0;
        const s0 = mono[idx0];
        const s1 = idx1 < frameCount ? mono[idx1] : s0;
        sampleValue = s0 + (s1 - s0) * frac;
      }

      const clamped = Math.max(-1, Math.min(1, sampleValue));
      const absVal = Math.abs(clamped);
      if (absVal > this.peak) {
        this.peak = absVal;
      }

      this.buffer[this.writeIndex++] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;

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

      this.inputPos += step;
    }

    this.prevSample = mono[frameCount - 1];
    this.hasPrev = true;
    this.inputPos -= frameCount;

    return true;
  }
}

registerProcessor("pcm16-resampler", Pcm16ResamplerProcessor);
