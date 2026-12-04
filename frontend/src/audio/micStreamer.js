/**
 * Browser microphone streamer using getUserMedia + AudioWorklet + WebSocket.
 *
 * Packet format sent to `/ws/listen` (little-endian):
 *   bytes 0..3   : uint32 chunkSeq (1-based monotonic sequence)
 *   bytes 4..11  : float64 clientSentMs (performance.now() when chunk left client)
 *   bytes 12..   : Int16 PCM mono audio @ 16000 Hz (~0.5 s = 8000 samples = 16000 bytes)
 */

const HEADER_BYTES = 12;
const TARGET_SAMPLE_RATE = 16000;
const CHUNK_SAMPLES = 8000; // 0.5 s at 16 kHz

export function buildWsUrl(path = "/ws/listen") {
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${protocol}//${window.location.host}${path}`;
}

export class MicStreamer {
  constructor({ onStatus, onVadState, onTranscript, onLevel, onError }) {
    this.onStatus = onStatus;
    this.onVadState = onVadState;
    this.onTranscript = onTranscript;
    this.onLevel = onLevel;
    this.onError = onError;

    this.ws = null;
    this.audioContext = null;
    this.mediaStream = null;
    this.sourceNode = null;
    this.workletNode = null;
    this.silentGain = null;

    this.chunkSeq = 0;
    this.sentTimestamps = new Map();
    this.isStopping = false;
  }

  async start() {
    this.isStopping = false;
    this.chunkSeq = 0;
    this.sentTimestamps.clear();

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error(
        "Microphone access is unavailable in this browser context. " +
          "Open this page on http://localhost or over HTTPS."
      );
    }

    // Request microphone first so permission errors are surfaced clearly.
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
        video: false,
      });
    } catch (err) {
      if (err && (err.name === "NotAllowedError" || err.name === "PermissionDeniedError")) {
        throw new Error(
          "Microphone permission was denied. Please allow mic access in your browser and try again."
        );
      }
      if (err && err.name === "NotFoundError") {
        throw new Error("No microphone was detected on this device.");
      }
      throw new Error(`Could not open microphone: ${err?.message || String(err)}`);
    }

    this.mediaStream = stream;

    try {
      await this._connectWebSocket();
      await this._startAudioGraph(stream);
    } catch (err) {
      await this.stop();
      throw err;
    }
  }

  _connectWebSocket() {
    return new Promise((resolve, reject) => {
      const ws = new WebSocket(buildWsUrl("/ws/listen"));
      ws.binaryType = "arraybuffer";
      let settled = false;

      ws.onopen = () => {
        settled = true;
        this.ws = ws;
        this.onStatus?.({ wsConnected: true });
        resolve();
      };

      ws.onerror = () => {
        if (!settled) {
          settled = true;
          reject(new Error("Could not connect to backend WebSocket (/ws/listen). Is the backend running?"));
        } else {
          this.onError?.("WebSocket connection error.");
        }
      };

      ws.onclose = (event) => {
        this.onStatus?.({ wsConnected: false });
        if (!this.isStopping && settled) {
          const reason = event.reason ? ` (${event.reason})` : "";
          this.onError?.(`WebSocket disconnected unexpectedly${reason}.`);
          this.stop();
        }
      };

      ws.onmessage = (event) => {
        this._handleServerMessage(event.data);
      };
    });
  }

  async _startAudioGraph(stream) {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) {
      throw new Error("Web Audio API is not supported in this browser.");
    }

    const ctx = new AudioCtx();
    this.audioContext = ctx;
    if (ctx.state === "suspended") {
      await ctx.resume();
    }

    if (!ctx.audioWorklet) {
      throw new Error("AudioWorklet is not supported in this browser context (requires localhost or HTTPS).");
    }

    await ctx.audioWorklet.addModule("/pcm-worklet.js");

    const source = ctx.createMediaStreamSource(stream);
    const worklet = new AudioWorkletNode(ctx, "pcm16-resampler", {
      processorOptions: {
        targetSampleRate: TARGET_SAMPLE_RATE,
        chunkSamples: CHUNK_SAMPLES,
      },
    });

    // Keep graph active without routing mic audio back to speakers.
    const silentGain = ctx.createGain();
    silentGain.gain.value = 0;

    worklet.port.onmessage = (event) => {
      const msg = event.data;
      if (!msg || msg.type !== "chunk") return;
      this.onLevel?.(msg.peak || 0);
      this._sendAudioChunk(msg.pcmBuffer);
    };

    source.connect(worklet);
    worklet.connect(silentGain);
    silentGain.connect(ctx.destination);

    this.sourceNode = source;
    this.workletNode = worklet;
    this.silentGain = silentGain;
  }

  _sendAudioChunk(pcmArrayBuffer) {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      return;
    }

    this.chunkSeq += 1;
    const seq = this.chunkSeq;
    const sentAt = performance.now();

    this.sentTimestamps.set(seq, sentAt);
    if (this.sentTimestamps.size > 240) {
      const oldestKey = this.sentTimestamps.keys().next().value;
      this.sentTimestamps.delete(oldestKey);
    }

    const packet = new ArrayBuffer(HEADER_BYTES + pcmArrayBuffer.byteLength);
    const view = new DataView(packet);
    view.setUint32(0, seq, true);
    view.setFloat64(4, sentAt, true);
    new Uint8Array(packet, HEADER_BYTES).set(new Uint8Array(pcmArrayBuffer));

    this.ws.send(packet);
  }

  _handleServerMessage(raw) {
    let payload;
    try {
      payload = JSON.parse(raw);
    } catch {
      return;
    }

    if (payload.type === "status") {
      this.onStatus?.(payload);
    } else if (payload.type === "vad_state") {
      this.onVadState?.(payload);
    } else if (payload.type === "transcript") {
      const triggerSeq = payload.trigger_chunk_seq;
      const sentAt = triggerSeq != null ? this.sentTimestamps.get(triggerSeq) : undefined;
      const e2eClientMs =
        sentAt !== undefined ? Math.max(0, Math.round(performance.now() - sentAt)) : null;

      this.onTranscript?.({
        ...payload,
        e2e_client_ms: e2eClientMs,
      });
    } else if (payload.type === "error") {
      this.onError?.(payload.message || "Backend reported an error.");
    }
  }

  async stop() {
    this.isStopping = true;

    if (this.workletNode) {
      this.workletNode.port.onmessage = null;
      this.workletNode.disconnect();
      this.workletNode = null;
    }
    if (this.sourceNode) {
      this.sourceNode.disconnect();
      this.sourceNode = null;
    }
    if (this.silentGain) {
      this.silentGain.disconnect();
      this.silentGain = null;
    }
    if (this.mediaStream) {
      for (const track of this.mediaStream.getTracks()) {
        track.stop();
      }
      this.mediaStream = null;
    }
    if (this.audioContext) {
      try {
        await this.audioContext.close();
      } catch {
        // Ignore close errors during teardown.
      }
      this.audioContext = null;
    }
    if (this.ws) {
      try {
        if (this.ws.readyState === WebSocket.OPEN) {
          this.ws.send(JSON.stringify({ type: "flush" }));
          this.ws.close(1000, "Client stopped listening");
        }
      } catch {
        // Ignore WS close errors during teardown.
      }
      this.ws = null;
    }
    this.onLevel?.(0);
    this.onStatus?.({ wsConnected: false });
  }
}
