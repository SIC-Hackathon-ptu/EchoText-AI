class PCMWorklet extends AudioWorkletProcessor {
  constructor() {
    super()
    this.chunks = []
    this.length = 0
    this.target = 1600 // ~100 ms at 16 kHz
  }
  process(inputs) {
    const ch = inputs[0][0]
    if (ch) {
      this.chunks.push(new Float32Array(ch))
      this.length += ch.length
      if (this.length >= this.target) {
        const out = new Int16Array(this.length)
        let o = 0
        for (const c of this.chunks) {
          for (let i = 0; i < c.length; i++) {
            const s = Math.max(-1, Math.min(1, c[i]))
            out[o++] = s < 0 ? s * 0x8000 : s * 0x7fff
          }
        }
        this.port.postMessage(out.buffer, [out.buffer])
        this.chunks = []
        this.length = 0
      }
    }
    return true
  }
}
registerProcessor('pcm-worklet', PCMWorklet)