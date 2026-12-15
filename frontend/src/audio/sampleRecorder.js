/**
 * Short 16 kHz mono PCM16 voice sample recorder for Method B enrollment.
 * Uses the same /pcm-worklet.js processor as live listening.
 */

function int16ChunksToBase64(chunks) {
  let totalSamples = 0;
  for (const buf of chunks) {
    totalSamples += buf.byteLength / 2;
  }
  const combined = new Uint8Array(totalSamples * 2);
  let offset = 0;
  for (const buf of chunks) {
    const view = new Uint8Array(buf);
    combined.set(view, offset);
    offset += view.byteLength;
  }

  let binary = "";
  const sliceSize = 0x8000;
  for (let i = 0; i < combined.length; i += sliceSize) {
    binary += String.fromCharCode(...combined.subarray(i, i + sliceSize));
  }
  return {
    pcmBase64: btoa(binary),
    durationMs: Math.round((totalSamples / 16000) * 1000),
  };
}

export async function recordEnrollmentSample({ durationMs = 2000, onProgress } = {}) {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    throw new Error("Microphone access requires http://localhost or HTTPS.");
  }

  const stream = await navigator.mediaDevices.getUserMedia({
    audio: {
      channelCount: 1,
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
    },
    video: false,
  });

  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  let ctx;
  try {
    ctx = new AudioCtx({ sampleRate: 16000 });
  } catch {
    ctx = new AudioCtx();
  }

  const chunks = [];
  let source = null;
  let worklet = null;
  let silentGain = null;

  try {
    if (ctx.state === "suspended") {
      await ctx.resume();
    }
    await ctx.audioWorklet.addModule("/pcm-worklet.js");

    source = ctx.createMediaStreamSource(stream);
    // Use ~250 ms (4000 samples) chunks so a 2 s recording collects 8 chunks cleanly.
    worklet = new AudioWorkletNode(ctx, "pcm16-resampler", {
      processorOptions: {
        targetSampleRate: 16000,
        chunkSamples: 4000,
      },
    });
    silentGain = ctx.createGain();
    silentGain.gain.value = 0;

    worklet.port.onmessage = (event) => {
      const msg = event.data;
      if (msg && msg.type === "chunk" && msg.pcmBuffer) {
        chunks.push(msg.pcmBuffer);
      }
    };

    source.connect(worklet);
    worklet.connect(silentGain);
    silentGain.connect(ctx.destination);

    const start = performance.now();
    await new Promise((resolve) => {
      const interval = window.setInterval(() => {
        const elapsed = performance.now() - start;
        onProgress?.(Math.min(1, elapsed / durationMs));
        if (elapsed >= durationMs) {
          window.clearInterval(interval);
          resolve();
        }
      }, 80);
    });
  } finally {
    if (worklet) {
      worklet.port.onmessage = null;
      worklet.disconnect();
    }
    if (source) source.disconnect();
    if (silentGain) silentGain.disconnect();
    for (const track of stream.getTracks()) {
      track.stop();
    }
    try {
      await ctx.close();
    } catch {
      // Ignore teardown close error.
    }
  }

  const { pcmBase64, durationMs: recordedMs } = int16ChunksToBase64(chunks);
  return { pcmBase64, sampleRate: 16000, durationMs: recordedMs };
}
