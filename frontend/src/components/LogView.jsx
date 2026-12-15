import React, { useEffect, useState } from "react";

function formatTimestamp(iso) {
  try {
    return new Date(iso).toLocaleString();
  } catch {
    return iso;
  }
}

function formatDuration(seconds) {
  if (!seconds || seconds <= 0) return "0 s";
  if (seconds < 60) return `${Math.round(seconds)} s`;
  const mins = seconds / 60;
  if (mins < 60) return `${mins.toFixed(1)} min`;
  return `${(mins / 60).toFixed(2)} hr`;
}

export default function LogView({ refreshKey, onFeedbackUpdated }) {
  const [events, setEvents] = useState([]);
  const [stats, setStats] = useState(null);
  const [levelFilter, setLevelFilter] = useState("ALL");
  const [loading, setLoading] = useState(true);
  const [floorWarning, setFloorWarning] = useState("");
  const [errorMsg, setErrorMsg] = useState("");

  async function loadEvents(filter = levelFilter) {
    setLoading(true);
    setErrorMsg("");
    try {
      const qs = filter !== "ALL" ? `?level=${encodeURIComponent(filter)}` : "";
      const res = await fetch(`/api/events${qs}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      setEvents(data.events || []);
      setStats(data.stats || null);
    } catch (err) {
      setErrorMsg(`Could not load event log: ${err?.message || String(err)}`);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadEvents(levelFilter);
  }, [levelFilter, refreshKey]);

  async function handleClear() {
    setErrorMsg("");
    setFloorWarning("");
    try {
      const res = await fetch("/api/events", { method: "DELETE" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      await loadEvents(levelFilter);
    } catch (err) {
      setErrorMsg(`Failed to clear event log: ${err?.message || String(err)}`);
    }
  }

  async function handleMarkFalseAlarm(eventId) {
    setErrorMsg("");
    try {
      const res = await fetch(`/api/events/${encodeURIComponent(eventId)}/feedback`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ feedback: "not_me" }),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || `HTTP ${res.status}`);
      }
      const data = await res.json();
      setFloorWarning(data.floor_reached ? data.floor_warning || "" : "");
      await loadEvents(levelFilter);
      onFeedbackUpdated?.(data);
    } catch (err) {
      setErrorMsg(`Failed to mark false alarm: ${err?.message || String(err)}`);
    }
  }

  return (
    <section className="panel log-view">
      <div className="panel-title-row">
        <div>
          <h2>Event Log &amp; Alert Load ({events.length})</h2>
          <p className="muted">
            Metadata only (timestamp, level, confidence, feedback). No audio is stored here.
          </p>
        </div>
        <div className="btn-row">
          <a
            className="ghost-btn link-btn"
            href="/api/events/export.csv"
            download="attention_router_events.csv"
          >
            Export CSV
          </a>
          <button type="button" className="ghost-btn" onClick={() => loadEvents(levelFilter)}>
            Refresh
          </button>
          <button type="button" className="ghost-btn danger-text" onClick={handleClear}>
            Clear Log
          </button>
        </div>
      </div>

      {stats && (
        <div className="metrics-grid" aria-label="Alert load summary">
          <div className="metric-card">
            <span className="metric-label">Alerts Triggered</span>
            <strong className="metric-value">{stats.alerts_count}</strong>
            <span className="metric-sub">
              {stats.high_count} HIGH · {stats.medium_count} MEDIUM · {stats.low_count} LOW
            </span>
          </div>
          <div className="metric-card">
            <span className="metric-label">Marked as False Alarm</span>
            <strong className="metric-value">{stats.false_alarm_count}</strong>
            <span className="metric-sub">
              {stats.alerts_count > 0
                ? `${Math.round((stats.false_alarm_count / stats.alerts_count) * 100)}% of alerts`
                : "No alerts yet"}
            </span>
          </div>
          <div className="metric-card">
            <span className="metric-label">Alerts per Hour</span>
            <strong className="metric-value">
              {stats.alerts_per_hour !== null ? `${stats.alerts_per_hour}/hr` : "—"}
            </strong>
            <span className="metric-sub">
              Over {formatDuration(stats.listening_seconds)} active listening
              {stats.false_alarms_per_hour !== null
                ? ` (${stats.false_alarms_per_hour} false/hr)`
                : ""}
            </span>
          </div>
          <div className="metric-card">
            <span className="metric-label">True Positives</span>
            <strong className="metric-value good">{stats.true_positive_count}</strong>
            <span className="metric-sub">Confirmed with “Yes it was me”</span>
          </div>
        </div>
      )}

      {floorWarning && (
        <div className="debug-banner" role="alert" style={{ marginTop: "0.75rem" }}>
          <strong>Floor reached:</strong> {floorWarning}
        </div>
      )}

      <div className="filter-row">
        {["ALL", "HIGH", "MEDIUM", "LOW"].map((lvl) => (
          <button
            key={lvl}
            type="button"
            className={`ghost-btn ${levelFilter === lvl ? "active-filter" : ""}`}
            onClick={() => setLevelFilter(lvl)}
          >
            {lvl}
          </button>
        ))}
      </div>

      {errorMsg && (
        <div className="error-banner" role="alert">
          {errorMsg}
        </div>
      )}

      {loading ? (
        <p className="muted" style={{ marginTop: "0.75rem" }}>Loading event log...</p>
      ) : events.length === 0 ? (
        <p className="muted" style={{ marginTop: "0.75rem" }}>No events logged yet.</p>
      ) : (
        <div className="table-wrap">
          <table className="events-table">
            <thead>
              <tr>
                <th>Time</th>
                <th>Level</th>
                <th>Conf</th>
                <th>Matched</th>
                <th>Heard</th>
                <th>Feedback</th>
              </tr>
            </thead>
            <tbody>
              {events.map((ev) => (
                <tr key={ev.id}>
                  <td className="small muted">{formatTimestamp(ev.timestamp)}</td>
                  <td>
                    <span className={`level-badge ${ev.level}`}>{ev.level}</span>
                  </td>
                  <td>{Math.round((ev.confidence || 0) * 100)}%</td>
                  <td>{ev.matched_name || "—"}</td>
                  <td>“{ev.heard_text}”</td>
                  <td className="small">
                    {ev.feedback === "yes_me" ? (
                      <span className="ok-inline">Yes it was me</span>
                    ) : ev.feedback === "not_me" ? (
                      <span className="danger-inline">False alarm (Not me)</span>
                    ) : (
                      <button
                        type="button"
                        className="ghost-btn small"
                        onClick={() => handleMarkFalseAlarm(ev.id)}
                      >
                        Mark as false alarm
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
