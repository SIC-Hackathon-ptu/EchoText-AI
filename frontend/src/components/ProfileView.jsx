import React, { useEffect, useState } from "react";
import { recordEnrollmentSample } from "../audio/sampleRecorder";

function emptyNameRow() {
  return {
    id: Math.random().toString(36).slice(2, 10),
    canonical: "",
    aliasesText: "",
    scripts: [],
    transliterations: {},
    audio_samples: [],
  };
}

export default function ProfileView({ profileRevision, onProfileSaved }) {
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [recordingForId, setRecordingForId] = useState(null);
  const [recordProgress, setRecordProgress] = useState(0);
  const [errorMsg, setErrorMsg] = useState("");
  const [saveMsg, setSaveMsg] = useState("");

  const [profileId, setProfileId] = useState("default");
  const [displayName, setDisplayName] = useState("My Profile");
  const [languageMode, setLanguageMode] = useState("auto_restricted");
  const [names, setNames] = useState([]);
  const [alertStyles, setAlertStyles] = useState({
    flash: true,
    vibration: true,
    notification: true,
  });
  const [sensitivity, setSensitivity] = useState(0.65);
  const [triageThresholds, setTriageThresholds] = useState({ high: 0.75, medium: 0.4135 });
  const [floorReached, setFloorReached] = useState(false);
  const [floorWarning, setFloorWarning] = useState("");
  const [triageWeights, setTriageWeights] = useState({
    text_exact: 1.0,
    text_fuzzy: 1.0,
    audio_match: 1.0,
    repetition: 1.0,
    raised_voice: 1.0,
    critical_sound: 1.0,
  });

  function applyProfileData(data) {
    setProfileId(data.profile_id || "default");
    setDisplayName(data.display_name || "My Profile");
    setLanguageMode(data.language_mode || "auto_restricted");
    setNames(
      (data.names || []).map((n) => ({
        id: n.id,
        canonical: n.canonical,
        aliasesText: (n.aliases || []).join(", "),
        scripts: n.scripts || [],
        transliterations: n.transliterations || {},
        audio_samples: n.audio_samples || [],
      }))
    );
    setAlertStyles(data.alert_styles || { flash: true, vibration: true, notification: true });
    setSensitivity(typeof data.sensitivity === "number" ? data.sensitivity : 0.65);
    if (data.triage_thresholds) {
      setTriageThresholds(data.triage_thresholds);
    }
    if (data.triage_weights) {
      setTriageWeights(data.triage_weights);
    }
    setFloorReached(Boolean(data.feedback_floor_reached));
    setFloorWarning(data.feedback_floor_warning || "");
  }

  async function fetchProfile() {
    setLoading(true);
    setErrorMsg("");
    try {
      const res = await fetch("/api/profile");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      applyProfileData(data);
    } catch (err) {
      setErrorMsg(`Could not load profile from backend: ${err?.message || String(err)}`);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    fetchProfile();
  }, [profileRevision]);

  function updateNameRow(idx, field, value) {
    setSaveMsg("");
    setNames((prev) => prev.map((row, i) => (i === idx ? { ...row, [field]: value } : row)));
  }

  function removeNameRow(idx) {
    setSaveMsg("");
    setNames((prev) => prev.filter((_, i) => i !== idx));
  }

  function addExampleGurpreet() {
    setSaveMsg("");
    setNames((prev) => [
      ...prev,
      {
        id: Math.random().toString(36).slice(2, 10),
        canonical: "Gurpreet",
        aliasesText: "Preet, गुरप्रीत, ਗੁਰਪ੍ਰੀਤ",
        scripts: ["Latin", "Devanagari", "Gurmukhi"],
        transliterations: {},
        audio_samples: [],
      },
    ]);
  }

  async function persistProfile() {
    const payload = {
      profile_id: profileId,
      display_name: displayName.trim() || "My Profile",
      language_mode: languageMode,
      names: names
        .filter((n) => n.canonical.trim().length > 0)
        .map((n) => ({
          id: n.id,
          canonical: n.canonical.trim(),
          aliases: n.aliasesText
            .split(",")
            .map((a) => a.trim())
            .filter(Boolean),
          scripts: [],
          audio_samples: n.audio_samples || [],
        })),
      alert_styles: alertStyles,
      sensitivity: Number(sensitivity),
      triage_weights: triageWeights,
    };

    const res = await fetch("/api/profile", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(body.detail || `HTTP ${res.status}`);
    }
    const saved = await res.json();
    applyProfileData(saved);
    return saved;
  }

  async function handleSave(e) {
    e.preventDefault();
    setSaving(true);
    setErrorMsg("");
    setSaveMsg("");
    try {
      const saved = await persistProfile();
      setSaveMsg(`Saved locally to data/profiles/${saved.profile_id}.json`);
      onProfileSaved?.(saved);
    } catch (err) {
      setErrorMsg(`Failed to save profile: ${err?.message || String(err)}`);
    } finally {
      setSaving(false);
    }
  }

  async function handleResetWeights() {
    setErrorMsg("");
    setSaveMsg("");
    try {
      const res = await fetch(`/api/profile/reset-weights?profile_id=${encodeURIComponent(profileId)}`, {
        method: "POST",
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const saved = await res.json();
      applyProfileData(saved);
      setSaveMsg("Reset adaptive triage weight multipliers to 1.00x.");
      onProfileSaved?.(saved);
    } catch (err) {
      setErrorMsg(`Failed to reset weights: ${err?.message || String(err)}`);
    }
  }

  async function handleRemoveAlias(rowIdx, aliasToRemove) {
    const row = names[rowIdx];
    const updatedAliases = row.aliasesText
      .split(",")
      .map((a) => a.trim())
      .filter((a) => a && a !== aliasToRemove);
    updateNameRow(rowIdx, "aliasesText", updatedAliases.join(", "));

    try {
      const res = await fetch("/api/profile/aliases/remove", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name_id: row.id,
          alias: aliasToRemove,
          profile_id: profileId,
        }),
      });
      if (res.ok) {
        const saved = await res.json();
        applyProfileData(saved);
        onProfileSaved?.(saved);
      }
    } catch {
      // Local state already updated; Save Profile will persist too.
    }
  }

  async function handleRecordSample(row) {
    if (!row.canonical.trim()) {
      setErrorMsg("Enter a primary name before recording a voice sample.");
      return;
    }
    setErrorMsg("");
    setSaveMsg("");
    setRecordingForId(row.id);
    setRecordProgress(0);

    try {
      await persistProfile();
      const recorded = await recordEnrollmentSample({
        durationMs: 2000,
        onProgress: (p) => setRecordProgress(p),
      });

      const res = await fetch("/api/profile/samples", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name_id: row.id,
          pcm_base64: recorded.pcmBase64,
          sample_rate: recorded.sampleRate,
          profile_id: profileId,
        }),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || `HTTP ${res.status}`);
      }
      const saved = await res.json();
      applyProfileData(saved);
      setSaveMsg(`Saved voice sample (${recorded.durationMs} ms) for "${row.canonical}".`);
      onProfileSaved?.(saved);
    } catch (err) {
      setErrorMsg(`Voice sample recording failed: ${err?.message || String(err)}`);
    } finally {
      setRecordingForId(null);
      setRecordProgress(0);
    }
  }

  async function handleDeleteSample(nameId, sampleId) {
    setErrorMsg("");
    try {
      const res = await fetch(
        `/api/profile/samples/${encodeURIComponent(nameId)}/${encodeURIComponent(sampleId)}?profile_id=${encodeURIComponent(profileId)}`,
        { method: "DELETE" }
      );
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || `HTTP ${res.status}`);
      }
      const saved = await res.json();
      applyProfileData(saved);
      onProfileSaved?.(saved);
    } catch (err) {
      setErrorMsg(`Failed to delete voice sample: ${err?.message || String(err)}`);
    }
  }

  if (loading) {
    return (
      <section className="panel">
        <p className="muted">Loading local profile...</p>
      </section>
    );
  }

  return (
    <form className="profile-view" onSubmit={handleSave}>
      <div className="panel">
        <div className="panel-title-row">
          <div>
            <h2>User Profile &amp; Names</h2>
            <p className="muted">
              Saved locally as JSON in <code>data/profiles/{profileId}.json</code>. No cloud sync.
            </p>
          </div>
          <button type="submit" className="primary-btn start" disabled={saving}>
            {saving ? "Saving..." : "Save Profile"}
          </button>
        </div>

        {errorMsg && (
          <div className="error-banner" role="alert">
            <strong>Attention:</strong> {errorMsg}
          </div>
        )}
        {floorReached && floorWarning && (
          <div className="debug-banner" role="alert" style={{ marginTop: "0.75rem" }}>
            <strong>Feedback floor reached:</strong> {floorWarning}
          </div>
        )}
        {saveMsg && <div className="success-banner">{saveMsg}</div>}

        <div className="two-col" style={{ marginTop: "0.75rem" }}>
          <div className="field-group" style={{ marginTop: 0 }}>
            <label htmlFor="displayName">Profile label</label>
            <input
              id="displayName"
              type="text"
              value={displayName}
              onChange={(e) => setDisplayName(e.target.value)}
              placeholder="e.g. Ayush (Classroom)"
            />
          </div>

          <div className="field-group" style={{ marginTop: 0 }}>
            <label htmlFor="languageMode">Speech language setting</label>
            <select
              id="languageMode"
              value={languageMode}
              onChange={(e) => {
                setSaveMsg("");
                setLanguageMode(e.target.value);
              }}
            >
              <option value="auto_restricted">Auto (restricted: English, Hindi, Punjabi)</option>
              <option value="en">English only (en) — fastest &amp; best for Hinglish names</option>
              <option value="hi">Hindi only (hi)</option>
              <option value="pa">Punjabi only (pa)</option>
            </select>
          </div>
        </div>
      </div>

      <div className="panel">
        <div className="panel-title-row">
          <div>
            <h3>Registered Names, Aliases &amp; Voice Samples</h3>
            <p className="muted">
              Type names in Latin, Devanagari (देवनागरी), or Gurmukhi (ਗੁਰਮੁਖੀ). Learned aliases
              from Why cards appear below and can be deleted anytime.
            </p>
          </div>
          <div className="btn-row">
            <button type="button" className="ghost-btn" onClick={addExampleGurpreet}>
              + Sample (Gurpreet)
            </button>
            <button
              type="button"
              className="ghost-btn"
              onClick={() => setNames((prev) => [...prev, emptyNameRow()])}
            >
              + Add Name
            </button>
          </div>
        </div>

        {names.length === 0 ? (
          <p className="muted" style={{ marginTop: "0.75rem" }}>
            No names registered yet. Click <strong>+ Add Name</strong> or{" "}
            <strong>+ Sample (Gurpreet)</strong>, then save.
          </p>
        ) : (
          <div className="names-list">
            {names.map((row, idx) => {
              const aliasChips = row.aliasesText
                .split(",")
                .map((a) => a.trim())
                .filter(Boolean);
              const isRecordingThis = recordingForId === row.id;

              return (
                <div key={row.id} className="name-card">
                  <div className="name-card-grid">
                    <div className="field-group">
                      <label>Primary name</label>
                      <input
                        type="text"
                        value={row.canonical}
                        onChange={(e) => updateNameRow(idx, "canonical", e.target.value)}
                        placeholder="e.g. Ayush, Gurpreet, आयुष, ਗੁਰਪ੍ਰੀਤ"
                      />
                    </div>
                    <div className="field-group">
                      <label>Aliases / nicknames / scripts (comma-separated)</label>
                      <input
                        type="text"
                        value={row.aliasesText}
                        onChange={(e) => updateNameRow(idx, "aliasesText", e.target.value)}
                        placeholder="e.g. I use, आयुष"
                      />
                    </div>
                    <button
                      type="button"
                      className="ghost-btn danger-text"
                      onClick={() => removeNameRow(idx)}
                    >
                      Remove
                    </button>
                  </div>

                  {aliasChips.length > 0 && (
                    <div className="alias-chips-row">
                      <span className="small muted">Saved aliases:</span>
                      {aliasChips.map((alias) => (
                        <span key={alias} className="alias-chip">
                          {alias}
                          <button
                            type="button"
                            className="chip-del-btn"
                            aria-label={`Delete alias ${alias}`}
                            onClick={() => handleRemoveAlias(idx, alias)}
                          >
                            ×
                          </button>
                        </span>
                      ))}
                    </div>
                  )}

                  {(row.scripts?.length > 0 ||
                    Object.keys(row.transliterations || {}).length > 0) && (
                    <div className="translit-preview">
                      {row.scripts?.map((s) => (
                        <span key={s} className="pill ok">
                          {s}
                        </span>
                      ))}
                      {Object.entries(row.transliterations || {}).map(([orig, latin]) =>
                        orig.toLowerCase() !== latin.toLowerCase() ? (
                          <span key={orig} className="pill">
                            {orig} → {latin}
                          </span>
                        ) : null
                      )}
                    </div>
                  )}

                  <div className="enrollment-box">
                    <div className="enrollment-header">
                      <div>
                        <span className="exp-badge">EXPERIMENTAL</span>{" "}
                        <strong>Method B: Voice Samples ({row.audio_samples?.length || 0}/5)</strong>
                        <p className="muted small">
                          Record 3–5 samples saying this name (2 s each). Uses Wav2Vec2 embeddings +
                          DTW. Speaker-dependent and weaker in background noise.
                        </p>
                      </div>
                      <button
                        type="button"
                        className="ghost-btn"
                        disabled={
                          recordingForId !== null || (row.audio_samples?.length || 0) >= 5
                        }
                        onClick={() => handleRecordSample(row)}
                      >
                        {isRecordingThis
                          ? `Recording... ${Math.round(recordProgress * 100)}%`
                          : "Record Sample (2s)"}
                      </button>
                    </div>

                    {row.audio_samples?.length > 0 && (
                      <ul className="sample-list">
                        {row.audio_samples.map((s, sIdx) => (
                          <li key={s.id} className="sample-item">
                            <span className="small">
                              Sample {sIdx + 1} ({Math.round(s.duration_ms)} ms)
                            </span>
                            <audio
                              controls
                              preload="none"
                              src={`/api/profile/samples/${encodeURIComponent(row.id)}/${encodeURIComponent(s.filename)}?profile_id=${encodeURIComponent(profileId)}`}
                            />
                            <button
                              type="button"
                              className="ghost-btn danger-text"
                              onClick={() => handleDeleteSample(row.id, s.id)}
                            >
                              Delete
                            </button>
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      <div className="panel two-col">
        <div>
          <h3>Alert Preferences</h3>
          <p className="muted">HIGH triggers flash + vibration + notification; MEDIUM triggers notification; LOW logs quietly.</p>
          <div className="checkbox-stack">
            <label className="checkbox-row">
              <input
                type="checkbox"
                checked={alertStyles.flash}
                onChange={(e) =>
                  setAlertStyles((s) => ({ ...s, flash: e.target.checked }))
                }
              />
              Full-screen visual flash (HIGH)
            </label>
            <label className="checkbox-row">
              <input
                type="checkbox"
                checked={alertStyles.vibration}
                onChange={(e) =>
                  setAlertStyles((s) => ({ ...s, vibration: e.target.checked }))
                }
              />
              Vibration (where browser/device supports navigator.vibrate)
            </label>
            <label className="checkbox-row">
              <input
                type="checkbox"
                checked={alertStyles.notification}
                onChange={(e) =>
                  setAlertStyles((s) => ({ ...s, notification: e.target.checked }))
                }
              />
              Notification-style alert (HIGH &amp; MEDIUM)
            </label>
          </div>
        </div>

        <div>
          <h3>Sensitivity ({Math.round(sensitivity * 100)}%)</h3>
          <p className="muted">
            Default (65%) leans toward alerting because a missed call is worse than a false alert.
            Feedback buttons adjust sensitivity &amp; weights automatically.
          </p>
          <input
            type="range"
            min="0"
            max="1"
            step="0.05"
            value={sensitivity}
            onChange={(e) => setSensitivity(parseFloat(e.target.value))}
            className="slider"
          />
          <div className="slider-labels">
            <span>Fewer false alerts</span>
            <span>
              HIGH ≥ {Math.round(triageThresholds.high * 100)}% · MED ≥{" "}
              {Math.round(triageThresholds.medium * 100)}%
            </span>
            <span>Catch more calls</span>
          </div>

          <div className="adaptive-weights-box">
            <div className="panel-title-row">
              <span className="small muted">Adaptive feedback multipliers:</span>
              <button type="button" className="ghost-btn small" onClick={handleResetWeights}>
                Reset Weights (1.0x)
              </button>
            </div>
            <div className="evidence-pills" style={{ marginTop: "0.4rem" }}>
              {Object.entries(triageWeights).map(([k, v]) => (
                <span key={k} className="pill">
                  {k}: {Number(v).toFixed(2)}x
                </span>
              ))}
            </div>
          </div>
        </div>
      </div>
    </form>
  );
}
