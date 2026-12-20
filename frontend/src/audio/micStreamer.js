export async function startMic(onPacket) {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: {
      channelCount: 1,
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false,
    },
  })
  const ctx = new AudioContext({ sampleRate: 16000 })
  await ctx.audioWorklet.addModule('/pcm-worklet.js')

  const source = ctx.createMediaStreamSource(stream)
  const node = new AudioWorkletNode(ctx, 'pcm-worklet')
  const mute = ctx.createGain()
  mute.gain.value = 0 // keeps the graph running without playing the mic back

  let seq = 0
  node.port.onmessage = (e) => {
    const pcm = new Uint8Array(e.data)
    const buf = new ArrayBuffer(12 + pcm.byteLength)
    const view = new DataView(buf)
    view.setUint32(0, seq++, true)            // little-endian, matches "<Id"
    view.setFloat64(4, Date.now() / 1000, true)
    new Uint8Array(buf, 12).set(pcm)
    onPacket(buf)
  }

  source.connect(node)
  node.connect(mute)
  mute.connect(ctx.destination)

  return () => {
    node.disconnect()
    source.disconnect()
    stream.getTracks().forEach((t) => t.stop())
    ctx.close()
  }
}