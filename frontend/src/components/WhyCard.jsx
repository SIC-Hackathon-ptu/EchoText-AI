import React, { useState } from "react";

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

export default function WhyCard({
  event,
  profileNames = [],
  onAliasLearned,
  onFeedbackSubmitted,
}) {
  const why = event.why || {};
  const triage = event.triage || {};
  const level = triage.level || why.level || (why.is_match ? "MEDIUM" : "LOW");
  const confidence = triage.confidence ?? why.confidence ?? 0;
  const breakdown = triage.breakdown || [];

  const textMatched = Boolean(why.text_matched);
  const restrictedProbs = event.restricted_language_probs || {};
  const restrictedSummary = Object.entries(restrictedProbs)
    .map(([lang, prob]) => `${lang}:${Math.round(prob * 100)}%`)
    .join(" · ");

  const defaultNameId =
    why.best_name_id || (profileNames.length > 0 ? profileNames[0].id : "");
  const defaultAlias = why.best_fragment || event.text || "";
  const heardWords = (event.text || "").split(/\s+/).filter(Boolean);

  const [feedback, setFeedback] = useState(event.feedback || null);
  const [feedbackNote, setFeedbackNote] = useState("");
  const [floorWarning, setFloorWarning] = useState("");
  const [submittingFeedback, setSubmittingFeedback] = useState(false);

  const [aliasOpen, setAliasOpen] = useState(false);
  const [targetNameId, setTargetNameId] = useState(defaultNameId);
  const [aliasText, setAliasText] = useState(defaultAlias);
  const [savingAlias, setSavingAlias] = useState(false);
  const [learnedNotice, setLearnedNotice] = useState("");
  const [actionError, setActionError] = useState("");

  async function submitFeedback(kind) {
    setSubmittingFeedback(true);
    setActionError("");
    try {
      const res = await fetch(`/api/events/${encodeURIComponent(event.id)}/feedback`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ feedback: kind }),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || `HTTP ${res.status}`);
      }
      const data = await res.json();
      setFeedback(kind);
      setFeedbackNote(data.explanation || "");
      setFloorWarning(data.floor_reached ? data.floor_warning || "" : "");
      onFeedbackSubmitted?.(data);

      if (kind === "yes_me" && !textMatched && profileNames.length > 0 && !learnedNotice) {
        setTargetNameId(defaultNameId);
        setAliasText(defaultAlias);
        setAliasOpen(true);
      }
    } catch (err) {
      setActionError(err?.message || "Failed to save feedback.");
    } finally {
      setSubmittingFeedback(false);
    }
  }

  async function handleConfirmAlias(e) {
    e.preventDefault();
    if (!targetNameId || !aliasText.trim()) return;
    setSavingAlias(true);
    setActionError("");
    try {
      const res = await fetch("/api/profile/aliases", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name_id: targetNameId,
          alias: aliasText.trim(),
        }),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || `HTTP ${res.status}`);
      }
      const updatedProfile = await res.json();
      const targetName =
        profileNames.find((n) => n.id === targetNameId)?.canonical || "name";
      setLearnedNotice(`Saved alias "${aliasText.trim()}" for ${targetName}`);
      setAliasOpen(false);
      onAliasLearned?.(updatedProfile);
    } catch (err) {
      setActionError(err?.message || "Failed to save alias.");
    } finally {
      setSavingAlias(false);
    }
  }

  return (
    <li className={`why-card level-${level}`}>
      <div className="why-card-header">
        <div className="why-headline-group">
          <span className={`level-badge ${level}`}>{level}</span>
          <strong className="why-headline">
            {why.headline || `${level} (${Math.round(confidence * 100)}%)`}
          </strong>
        </div>
        <span className="why-time">{formatClockTime(event.timestamp)}</span>
      </div>

      <p className="why-heard">
        Heard: <span className="heard-quote">“{event.text || "(non-speech audio)"}”</span>
      </p>

      <div className="why-meta">
        <span>
          Confidence: <strong>{Math.round(confidence * 100)}%</strong>
          {typeof triage.high_threshold === "number"
            ? ` (HIGH ≥ ${Math.round(triage.high_threshold * 100)}%, MED ≥ ${Math.round(triage.medium_threshold * 100)}%)`
            : ""}
        </span>
        {event.language && (
          <span>
            Lang: <strong>{event.language}</strong>
            {event.language_probability ? ` (${Math.round(event.language_probability * 100)}%)` : ""}
            {restrictedSummary ? ` [${restrictedSummary}]` : ""}
          </span>
        )}
        <span>
          E2E: <strong>{event.e2e_client_ms ?? "—"} ms</strong> (STT{" "}
          {Math.round(event.latency?.stt_ms ?? 0)} ms
          {event.latency?.audio_match_ms
            ? ` · Audio ${Math.round(event.latency.audio_match_ms)} ms`
            : ""}
          {event.latency?.yamnet_ms
            ? ` · YAMNet ${Math.round(event.latency.yamnet_ms)} ms`
            : ""}
          )
        </span>
      </div>

      <div className="why-evidence">
        <div className="evidence-pills">
          <span className={`pill ${textMatched ? "ok" : ""}`}>
            Method A (Text · {why.text_match_type || "none"}):{" "}
            {Math.round((why.text_score ?? 0) * 100)}%
            {why.best_name ? ` (${why.best_name})` : ""}
          </span>
          <span className={`pill ${why.audio_matched ? "ok" : ""}`}>
            Method B (Audio · Exp):{" "}
            {why.audio_available && typeof why.audio_score === "number"
              ? `${Math.round(why.audio_score * 100)}% (${why.audio_name || ""})`
              : "No voice samples"}
          </span>
          {why.repetition_detected && (
            <span className="pill ok">Repetition x{why.repetition_count} (~5s)</span>
          )}
          {why.raised_voice && (
            <span className="pill ok">
              Raised voice (+{why.loudness_db} dB · {why.loudness_ratio}x)
            </span>
          )}
          {why.baseline_reliable === false && (
            <span className="pill warn">
              Baseline calibrating ({why.ambient_seconds ?? 0}s ambient)
            </span>
          )}
          {why.critical_sound_detected && (
            <span className="pill warn">
              YAMNet: {why.critical_sound_label} ({why.critical_sound_class})
            </span>
          )}
          {triage.capped_by_rule && (
            <span className="pill warn">Capped at MEDIUM (solo fuzzy/alias_fuzzy)</span>
          )}
        </div>

        {breakdown.length > 0 && (
          <div className="breakdown-grid" aria-label="Transparent triage score breakdown">
            {breakdown.map((comp) => (
              <div key={comp.key} className="breakdown-item">
                <span>{comp.label}</span>
                <span>
                  {Math.round(comp.raw_value * 100)}% × {comp.effective_weight.toFixed(2)} ={" "}
                  <strong>+{Math.round(comp.contribution * 100)}%</strong>
                </span>
              </div>
            ))}
          </div>
        )}

        {Array.isArray(why.reasons) && why.reasons.length > 0 && (
          <ul className="why-reasons">
            {why.reasons.map((reason, idx) => (
              <li key={idx}>{reason}</li>
            ))}
          </ul>
        )}

        <div className="feedback-row">
          <button
            type="button"
            className={`ghost-btn ${feedback === "yes_me" ? "ok-btn" : ""}`}
            disabled={submittingFeedback || feedback === "yes_me"}
            onClick={() => submitFeedback("yes_me")}
          >
            {feedback === "yes_me" ? "✓ Yes it was me" : "Yes it was me"}
          </button>
          <button
            type="button"
            className={`ghost-btn ${feedback === "not_me" ? "danger-text" : ""}`}
            disabled={submittingFeedback || feedback === "not_me"}
            onClick={() => submitFeedback("not_me")}
          >
            {feedback === "not_me" ? "✗ Not me (false alarm)" : "Not me"}
          </button>
          {profileNames.length > 0 && !aliasOpen && !learnedNotice && (
            <button
              type="button"
              className="ghost-btn"
              onClick={() => {
                setTargetNameId(defaultNameId);
                setAliasText(defaultAlias);
                setAliasOpen(true);
              }}
            >
              + Save as Alias
            </button>
          )}
        </div>

        {feedbackNote && <p className="small muted" style={{ marginTop: "0.4rem" }}>{feedbackNote}</p>}

        {floorWarning && (
          <div className="debug-banner" role="alert" style={{ marginTop: "0.5rem" }}>
            <strong>Floor reached:</strong> {floorWarning}
          </div>
        )}

        {aliasOpen && profileNames.length > 0 && (
          <form className="alias-confirm-box" onSubmit={handleConfirmAlias}>
            <span className="small">
              Pick the misheard word(s) or type the exact phrase to save as an alias:
            </span>
            {heardWords.length > 0 && (
              <div className="token-chips">
                {heardWords.map((w, idx) => (
                  <button
                    key={`${w}-${idx}`}
                    type="button"
                    className="ghost-btn small"
                    onClick={() => setAliasText(w.replace(/[.,!?]+$/g, ""))}
                  >
                    {w}
                  </button>
                ))}
                {heardWords.length >= 2 && (
                  <button
                    type="button"
                    className="ghost-btn small"
                    onClick={() =>
                      setAliasText(
                        heardWords.slice(-2).join(" ").replace(/[.,!?]+$/g, "")
                      )
                    }
                  >
                    Last 2 words: “{heardWords.slice(-2).join(" ")}”
                  </button>
                )}
              </div>
            )}
            <div className="alias-confirm-controls">
              <input
                type="text"
                value={aliasText}
                onChange={(e) => setAliasText(e.target.value)}
                placeholder="Alias phrase (e.g. I use)"
              />
              <select
                value={targetNameId}
                onChange={(e) => setTargetNameId(e.target.value)}
              >
                {profileNames.map((n) => (
                  <option key={n.id} value={n.id}>
                    For: {n.canonical}
                  </option>
                ))}
              </select>
              <button
                type="submit"
                className="ghost-btn ok-btn"
                disabled={savingAlias || !aliasText.trim()}
              >
                {savingAlias ? "Saving..." : "Confirm & Save Alias"}
              </button>
              <button
                type="button"
                className="ghost-btn"
                onClick={() => setAliasOpen(false)}
              >
                Cancel
              </button>
            </div>
          </form>
        )}

        {learnedNotice && <p className="small ok-inline">{learnedNotice}</p>}
        {actionError && <p className="small danger-inline">{actionError}</p>}

        {event.audio_stats?.debug_wav_path && (
          <p className="muted small" style={{ marginTop: "0.4rem" }}>
            Debug WAV saved: <code>{event.audio_stats.debug_wav_path}</code>
          </p>
        )}
      </div>
    </li>
  );
}
