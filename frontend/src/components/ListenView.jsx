import React, { useEffect, useMemo, useRef, useState } from "react";
import { MicStreamer } from "../audio/micStreamer";

function formatClockTime(isoString) {
  try {
    return new Date(isoString).toLocaleTimeString([], {
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  } catch {
    return "";
  }
}

export default function ListenView() {
  const [listening, setListening] = useState(false);
  const [starting, setStarting] = useState(false);
  const [wsConnected, setWsConnected] = useState(false);
  const [speechActive, setSpeechActive] = useState(false);
  const [speechProb, setSpeechProb] = useState(0);
  const [micLevel, setMicLevel] = useState(0);
  const [health, setHealth] = useState(null);
  const [errorMsg, setErrorMsg] = useState("");
  const [transcripts, setTranscripts] = useState([]);

  const streamerRef = useRef(null);

  useEffect(() => {
    let active = true;
    async function loadHealth() {
      try {
        const res = await fetch("/api/health");
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        if (active) setHealth(data);
      } catch {
        if (active) {
          setHealth({
            status: "unreachable",
            stt_ready: false,
            vad_ready: false,
            error: "Backend API is unreachable. Start FastAPI on port 8000.",
          });
        }
      }
    }
    loadHealth();
    return () => {
      active = false;
      streamerRef.current?.stop();
    };
  }, []);

  const latencyStats = useMemo(() => {
    const withE2e = transcripts.filter((t) => typeof t.e2e_client_ms === "number");
    const withServer = transcripts.filter((t) => typeof t.latency?.server_total_ms === "number");
    if (withE2e.length === 0 && withServer.length === 0) {
      return null;
    }
    const latest = transcripts[0] || null;
    const avgE2e =
      withE2e.length > 0
        ? Math.round(withE2e.reduce((sum, t) => sum + t.e2e_client_ms, 0) / withE2e.length)
        : null;
    const maxE2e =
      withE2e.length > 0 ? Math.max(...withE2e.map((t) => t.e2e_client_ms)) : null;
    const avgStt =
      withServer.length > 0
        ? Math.round(withServer.reduce((sum, t) => sum + t.latency.stt_ms, 0) / withServer.length)
        : null;

    return { latest, avgE2e, maxE2e, avgStt, count: transcripts.length };
  }, [transcripts]);

  async function handleToggleListen() {
    if (listening || starting) {
      await streamerRef.current?.stop();
      streamerRef.current = null;
      setListening(false);
      setStarting(false);
      setSpeechActive(false);
      setSpeechProb(0);
      return;
    }

    setErrorMsg("");
    setStarting(true);

    const streamer = new MicStreamer({
      onStatus: (status) => {
        if (typeof status.wsConnected === "boolean") {
          setWsConnected(status.wsConnected);
        }
        if (status.model_label || status.stt_ready !== undefined) {
          setHealth((prev) => ({ ...(prev || {}), ...status }));
        }
      },
      onVadState: (vad) => {
        setSpeechActive(Boolean(vad.speech_active));
        if (typeof vad.speech_prob === "number") {
          setSpeechProb(vad.speech_prob);
        }
      },
      onTranscript: (item) => {
        setTranscripts((prev) => [item, ...prev].slice(0, 100));
      },
      onLevel: (peak) => {
        setMicLevel(peak);
      },
      onError: (msg) => {
        setErrorMsg(msg);
        setListening(false);
        setStarting(false);
        setSpeechActive(false);
      },
    });

    streamerRef.current = streamer;
    try {
      await streamer.start();
      setListening(true);
    } catch (err) {
      setErrorMsg(err?.message || "Failed to start microphone streaming.");
      setListening(false);
    } finally {
      setStarting(false);
    }
  }

  const modelReady = health?.stt_ready && health?.vad_ready;

  return (
    <section className="listen-view">
      <div className="panel control-panel">
        <div className="control-header">
          <div>
            <h2>Live Listening (Phase 1)</h2>
            <p className="muted">
              Streams 16 kHz mono PCM in 0.5 s chunks → Silero VAD → faster-whisper.
            </p>
          </div>
          <button
            type="button"
            className={`primary-btn ${listening ? "stop" : "start"}`}
            onClick={handleToggleListen}
            disabled={starting}
          >
            {starting ? "Starting..." : listening ? "Stop Listening" : "Start Listening"}
          </button>
        </div>

        <div className="status-row">
          <span className={`pill ${wsConnected ? "ok" : "idle"}`}>
            WebSocket: {wsConnected ? "Connected" : "Disconnected"}
          </span>
          <span className={`pill ${modelReady ? "ok" : "warn"}`}>
            Models: {modelReady ? health.model_label || "Ready" : health?.status === "unreachable" ? "Backend offline" : "Not ready"}
          </span>
          <span className={`pill ${speechActive ? "active-speech" : "idle"}`}>
            VAD: {speechActive ? `Voice detected (${Math.round(speechProb * 100)}%)` : "Quiet"}
          </span>
        </div>

        <div className="meter-wrap" aria-label="Microphone input level">
          <span className="meter-label">Mic level</span>
          <div className="meter-track">
            <div
              className="meter-fill"
              style={{ width: `${Math.min(100, Math.round(micLevel * 180))}%` }}
            />
          </div>
        </div>

        {(errorMsg || health?.error) && (
          <div className="error-banner" role="alert">
            <strong>Attention:</strong> {errorMsg || health.error}
          </div>
        )}
      </div>

      <div className="panel latency-panel">
        <div className="panel-title-row">
          <h3>Latency Measurement</h3>
          <span className="muted">Target: &lt; 2000 ms end-to-end on laptop CPU</span>
        </div>

        {!latencyStats ? (
          <p className="muted">Speak a short phrase while listening to measure end-to-end latency.</p>
        ) : (
          <div className="metrics-grid">
            <div className="metric-card">
              <span className="metric-label">Last Client E2E</span>
              <strong className={`metric-value ${latencyStats.latest?.e2e_client_ms <= 2000 ? "good" : "slow"}`}>
                {latencyStats.latest?.e2e_client_ms ?? "—"} ms
              </strong>
              <span className="metric-sub">Chunk sent → transcript shown</span>
            </div>
            <div className="metric-card">
              <span className="metric-label">Last Server Total</span>
              <strong className="metric-value">
                {Math.round(latencyStats.latest?.latency?.server_total_ms ?? 0)} ms
              </strong>
              <span className="metric-sub">
                STT {Math.round(latencyStats.latest?.latency?.stt_ms ?? 0)} ms · VAD hangover{" "}
                {Math.round(latencyStats.latest?.latency?.vad_hangover_ms ?? 0)} ms
              </span>
            </div>
            <div className="metric-card">
              <span className="metric-label">Session Avg E2E</span>
              <strong className="metric-value">{latencyStats.avgE2e ?? "—"} ms</strong>
              <span className="metric-sub">
                Max {latencyStats.maxE2e ?? "—"} ms · Avg STT {latencyStats.avgStt ?? "—"} ms
              </span>
            </div>
          </div>
        )}
      </div>

      <div className="panel transcript-panel">
        <div className="panel-title-row">
          <h3>Live Transcripts ({transcripts.length})</h3>
          {transcripts.length > 0 && (
            <button type="button" className="ghost-btn" onClick={() => setTranscripts([])}>
              Clear
            </button>
          )}
        </div>

        {transcripts.length === 0 ? (
          <p className="muted">No speech segments transcribed yet.</p>
        ) : (
          <ul className="transcript-list">
            {transcripts.map((item) => (
              <li key={item.id} className="transcript-item">
                <div className="transcript-meta">
                  <span>{formatClockTime(item.timestamp)}</span>
                  <span>
                    Lang: <strong>{item.language || "unknown"}</strong>
                    {item.language_probability ? ` (${Math.round(item.language_probability * 100)}%)` : ""}
                  </span>
                  <span>Speech: {Math.round(item.speech_duration_ms)} ms</span>
                  <span>
                    E2E: <strong>{item.e2e_client_ms ?? "—"} ms</strong> (STT{" "}
                    {Math.round(item.latency?.stt_ms ?? 0)} ms)
                  </span>
                </div>
                <p className={`transcript-text ${item.text ? "" : "empty"}`}>
                  {item.text || "(No recognizable words transcribed for this sound)"}
                </p>
              </li>
            ))}
          </ul>
        )}
      </div>
    </section>
  );
}
