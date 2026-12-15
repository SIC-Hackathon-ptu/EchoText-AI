import React, { useEffect, useMemo, useRef, useState } from "react";
import { MicStreamer } from "../audio/micStreamer";
import AlertOverlay, { triggerDeviceAlert } from "./AlertOverlay";
import WhyCard from "./WhyCard";

export default function ListenView({
  onOpenProfile,
  onProfileUpdated,
  onEventLogged,
  profileRevision,
}) {
  const [listening, setListening] = useState(false);
  const [starting, setStarting] = useState(false);
  const [switchingModel, setSwitchingModel] = useState(false);
  const [autoGainControl, setAutoGainControl] = useState(true);
  const [wsConnected, setWsConnected] = useState(false);
  const [reconnecting, setReconnecting] = useState(false);
  const [speechActive, setSpeechActive] = useState(false);
  const [speechProb, setSpeechProb] = useState(0);
  const [micLevel, setMicLevel] = useState(0);
  const [audioMeta, setAudioMeta] = useState(null);
  const [health, setHealth] = useState(null);
  const [profileNames, setProfileNames] = useState([]);
  const [alertStyles, setAlertStyles] = useState({ flash: true, vibration: true, notification: true });
  const [notifPerm, setNotifPerm] = useState(
    typeof window !== "undefined" && "Notification" in window
      ? window.Notification.permission
      : "unsupported"
  );
  const [activeAlert, setActiveAlert] = useState(null);
  const [errorMsg, setErrorMsg] = useState("");
  const [events, setEvents] = useState([]);

  const streamerRef = useRef(null);
  const vibrationSupported =
    typeof navigator !== "undefined" && typeof navigator.vibrate === "function";

  async function fetchHealthAndProfile() {
    try {
      const [hRes, pRes] = await Promise.all([fetch("/api/health"), fetch("/api/profile")]);
      if (!hRes.ok) throw new Error(`HTTP ${hRes.status}`);
      const hData = await hRes.json();
      setHealth(hData);
      if (pRes.ok) {
        const pData = await pRes.json();
        setProfileNames(
          (pData.names || []).map((n) => ({ id: n.id, canonical: n.canonical }))
        );
        if (pData.alert_styles) {
          setAlertStyles(pData.alert_styles);
        }
      }
      return hData;
    } catch {
      const offline = {
        status: "unreachable",
        stt_ready: false,
        vad_ready: false,
        error: "Backend API is unreachable. Start FastAPI on port 8000.",
      };
      setHealth(offline);
      return offline;
    }
  }

  useEffect(() => {
    fetchHealthAndProfile();
  }, [profileRevision]);

  useEffect(() => {
    const shouldPoll = health?.status !== "ok" || reconnecting;
    if (!shouldPoll) return undefined;
    const timer = window.setInterval(() => {
      fetchHealthAndProfile();
    }, 3000);
    return () => window.clearInterval(timer);
  }, [health?.status, reconnecting]);

  useEffect(() => {
    return () => {
      streamerRef.current?.stop();
    };
  }, []);

  const latencyStats = useMemo(() => {
    const withE2e = events.filter((t) => typeof t.e2e_client_ms === "number");
    const withServer = events.filter((t) => typeof t.latency?.server_total_ms === "number");
    if (withE2e.length === 0 && withServer.length === 0) {
      return null;
    }
    const latest = events[0] || null;
    const last10E2e = withE2e.slice(0, 10).map((t) => t.e2e_client_ms).sort((a, b) => a - b);
    const median10E2e =
      last10E2e.length > 0
        ? Math.round(
            last10E2e.length % 2 === 1
              ? last10E2e[(last10E2e.length - 1) / 2]
              : (last10E2e[last10E2e.length / 2 - 1] + last10E2e[last10E2e.length / 2]) / 2
          )
        : null;
    const avgE2e =
      withE2e.length > 0
        ? Math.round(withE2e.reduce((sum, t) => sum + t.e2e_client_ms, 0) / withE2e.length)
        : null;
    const maxE2e = withE2e.length > 0 ? Math.max(...withE2e.map((t) => t.e2e_client_ms)) : null;
    const avgStt =
      withServer.length > 0
        ? Math.round(withServer.reduce((sum, t) => sum + t.latency.stt_ms, 0) / withServer.length)
        : null;

    return {
      latest,
      median10E2e,
      last10Count: last10E2e.length,
      avgE2e,
      maxE2e,
      avgStt,
      count: events.length,
    };
  }, [events]);

  async function handleEnableNotifications() {
    if (typeof window === "undefined" || !("Notification" in window)) return;
    try {
      const perm = await window.Notification.requestPermission();
      setNotifPerm(perm);
    } catch {
      // Ignore permission prompt failures.
    }
  }

  function handleTestAlert(level) {
    const synthetic = {
      id: `test-${Date.now()}`,
      text: "Hey Ayush",
      triage: { level, confidence: level === "HIGH" ? 0.85 : 0.52 },
      why: {
        best_name: profileNames[0]?.canonical || "Ayush",
        headline: `${level} test alert`,
        alert_styles: alertStyles,
      },
    };
    triggerDeviceAlert(synthetic);
    setActiveAlert({
      level,
      headline: synthetic.why.headline,
      heardText: synthetic.text,
      confidence: synthetic.triage.confidence,
      flashEnabled: Boolean(alertStyles.flash),
    });
  }

  async function handleModelChange(newSize) {
    setSwitchingModel(true);
    setErrorMsg("");
    try {
      const res = await fetch("/api/stt/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_size: newSize, beam_size: 1 }),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || `HTTP ${res.status}`);
      }
      const data = await res.json();
      setHealth(data);
    } catch (err) {
      setErrorMsg(`Failed to switch Whisper model: ${err?.message || String(err)}`);
    } finally {
      setSwitchingModel(false);
    }
  }

  async function handleToggleListen() {
    if (listening || starting) {
      await streamerRef.current?.stop();
      streamerRef.current = null;
      setListening(false);
      setStarting(false);
      setReconnecting(false);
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
          if (status.wsConnected) {
            setErrorMsg("");
            fetchHealthAndProfile();
          }
        }
        if (typeof status.reconnecting === "boolean") {
          setReconnecting(status.reconnecting);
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
        setEvents((prev) => [item, ...prev].slice(0, 100));
        onEventLogged?.();

        const level = item.triage?.level;
        if (level === "HIGH" || level === "MEDIUM") {
          triggerDeviceAlert(item);
          setActiveAlert({
            level,
            headline: item.why?.headline || `${level} alert`,
            heardText: item.text,
            confidence: item.triage?.confidence ?? 0,
            flashEnabled: Boolean(item.why?.alert_styles?.flash),
          });
        }
      },
      onLevel: (peak) => {
        setMicLevel(peak);
      },
      onAudioInfo: (meta) => {
        setAudioMeta(meta);
      },
      onError: (msg) => {
        setErrorMsg(msg);
      },
    });

    streamerRef.current = streamer;
    try {
      await streamer.start({ autoGainControl });
      setListening(true);
    } catch (err) {
      setErrorMsg(err?.message || "Failed to start microphone streaming.");
      setListening(false);
    } finally {
      setStarting(false);
    }
  }

  const modelReady = health?.stt_ready && health?.vad_ready;
  const noNamesRegistered = health?.status === "ok" && (health?.registered_names_count ?? 0) === 0;

  return (
    <section className="listen-view">
      <AlertOverlay activeAlert={activeAlert} onDismiss={() => setActiveAlert(null)} />

      {health?.debug_save_audio && (
        <div className="debug-banner" role="status">
          <strong>DEBUG-ONLY AUDIO RECORDING IS ON:</strong> Speech segments are being saved as WAV
          files in <code>{health.debug_audio_dir || "data/debug"}</code>.{" "}
          <strong>Delete those WAV files after debugging!</strong>
        </div>
      )}

      <div className="panel control-panel">
        <div className="control-header">
          <div>
            <h2>Live Listening &amp; Attention Triage (Phase 3)</h2>
            <p className="muted">
              16 kHz PCM → Silero VAD → Whisper → Method A/B → Triage (HIGH / MEDIUM / LOW).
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

        <div className="tuning-bar">
          <label className="inline-control">
            <span>Whisper model:</span>
            <select
              value={health?.model_size || "base"}
              onChange={(e) => handleModelChange(e.target.value)}
              disabled={switchingModel || health?.status === "unreachable"}
            >
              <option value="tiny">tiny (fastest)</option>
              <option value="base">base (default balanced)</option>
              <option value="small">small (most accurate, slower CPU)</option>
            </select>
          </label>

          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={autoGainControl}
              disabled={listening}
              onChange={(e) => setAutoGainControl(e.target.checked)}
            />
            Auto mic gain (AGC)
          </label>

          <button
            type="button"
            className="ghost-btn small"
            onClick={() => handleTestAlert("HIGH")}
          >
            Test HIGH Flash/Vibrate
          </button>
          <button
            type="button"
            className="ghost-btn small"
            onClick={() => handleTestAlert("MEDIUM")}
          >
            Test MEDIUM Alert
          </button>
          {notifPerm === "default" && (
            <button type="button" className="ghost-btn small" onClick={handleEnableNotifications}>
              Enable Browser Notifications
            </button>
          )}
        </div>

        <div className="status-row">
          <span className={`pill ${wsConnected ? "ok" : reconnecting ? "warn" : "idle"}`}>
            WebSocket:{" "}
            {wsConnected ? "Connected" : reconnecting ? "Reconnecting..." : "Disconnected"}
          </span>
          <span className={`pill ${modelReady ? "ok" : "warn"}`}>
            Models:{" "}
            {switchingModel
              ? "Switching..."
              : modelReady
                ? health.model_label || "Ready"
                : health?.status === "unreachable"
                  ? "Backend offline"
                  : "Not ready"}
          </span>
          <span className={`pill ${speechActive ? "active-speech" : "idle"}`}>
            VAD: {speechActive ? `Voice detected (${Math.round(speechProb * 100)}%)` : "Quiet"}
          </span>
          <span className="pill">
            Vibration: {vibrationSupported ? "Supported" : "Visual fallback"}
          </span>
          <span className={`pill ${health?.sound_events_ready ? "ok" : "warn"}`}>
            Critical sounds:{" "}
            {health?.sound_events_ready
              ? "YAMNet ready (alarm/siren/shout/knock)"
              : health?.sound_events_error || "Loading"}
          </span>
          {audioMeta && (
            <span className="pill ok">
              Mic: {audioMeta.inputSampleRate} Hz → {audioMeta.targetSampleRate} Hz
            </span>
          )}
          {typeof health?.registered_names_count === "number" && (
            <span className="pill">
              Names: {health.registered_names_count} · Sensitivity{" "}
              {Math.round((health.sensitivity ?? 0.65) * 100)}%
            </span>
          )}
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

        {noNamesRegistered && (
          <div className="info-banner">
            <span>No names registered yet. Add your name or nickname to test matching.</span>
            <button type="button" className="ghost-btn" onClick={onOpenProfile}>
              Open Profile
            </button>
          </div>
        )}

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
          <p className="muted">Speak a phrase or call a registered name to measure latency.</p>
        ) : (
          <div className="metrics-grid">
            <div className="metric-card">
              <span className="metric-label">Last Client E2E</span>
              <strong
                className={`metric-value ${latencyStats.latest?.e2e_client_ms <= 2000 ? "good" : "slow"}`}
              >
                {latencyStats.latest?.e2e_client_ms ?? "—"} ms
              </strong>
              <span className="metric-sub">Chunk sent → Why card shown</span>
            </div>
            <div className="metric-card">
              <span className="metric-label">Last Server Total</span>
              <strong className="metric-value">
                {Math.round(latencyStats.latest?.latency?.server_total_ms ?? 0)} ms
              </strong>
              <span className="metric-sub">
                STT {Math.round(latencyStats.latest?.latency?.stt_ms ?? 0)} ms
                {latencyStats.latest?.latency?.audio_match_ms
                  ? ` · Audio ${Math.round(latencyStats.latest.latency.audio_match_ms)} ms`
                  : ""}{" "}
                · VAD {Math.round(latencyStats.latest?.latency?.vad_hangover_ms ?? 0)} ms
              </span>
            </div>
            <div className="metric-card">
              <span className="metric-label">Median E2E (last {latencyStats.last10Count}/10)</span>
              <strong
                className={`metric-value ${
                  (latencyStats.median10E2e ?? 9999) <= 2000 ? "good" : "slow"
                }`}
              >
                {latencyStats.median10E2e ?? "—"} ms
              </strong>
              <span className="metric-sub">
                Avg {latencyStats.avgE2e ?? "—"} ms · Max {latencyStats.maxE2e ?? "—"} ms · Avg STT{" "}
                {latencyStats.avgStt ?? "—"} ms
              </span>
            </div>
          </div>
        )}
      </div>

      <div className="panel transcript-panel">
        <div className="panel-title-row">
          <h3>Why Cards &amp; Feedback ({events.length})</h3>
          {events.length > 0 && (
            <button type="button" className="ghost-btn" onClick={() => setEvents([])}>
              Clear
            </button>
          )}
        </div>

        {events.length === 0 ? (
          <p className="muted">No speech segments transcribed yet.</p>
        ) : (
          <ul className="why-list">
            {events.map((item) => (
              <WhyCard
                key={item.id}
                event={item}
                profileNames={profileNames}
                onAliasLearned={() => onProfileUpdated?.()}
                onFeedbackSubmitted={() => {
                  onProfileUpdated?.();
                  onEventLogged?.();
                }}
              />
            ))}
          </ul>
        )}
      </div>
    </section>
  );
}
