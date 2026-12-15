import React, { useEffect } from "react";

export function triggerDeviceAlert(event) {
  const triage = event?.triage;
  const why = event?.why;
  if (!triage || triage.level === "LOW") return;

  const styles = why?.alert_styles || { flash: true, vibration: true, notification: true };
  const isHigh = triage.level === "HIGH";

  if (styles.vibration && typeof navigator !== "undefined" && typeof navigator.vibrate === "function") {
    try {
      navigator.vibrate(isHigh ? [260, 100, 260, 100, 360] : [130]);
    } catch {
      // Ignore vibration errors on unsupported platforms.
    }
  }

  if (
    styles.notification &&
    typeof window !== "undefined" &&
    "Notification" in window &&
    window.Notification.permission === "granted"
  ) {
    try {
      const title = isHigh
        ? `HIGH Attention Alert: ${why?.best_name || "Call"}`
        : `Possible Attention: ${why?.best_name || "Speech"}`;
      const body = `Heard: "${event.text}" (${Math.round(triage.confidence * 100)}%)`;
      new window.Notification(title, { body, tag: `ar-${event.id}` });
    } catch {
      // Ignore Notification errors in restricted contexts.
    }
  }
}

export default function AlertOverlay({ activeAlert, onDismiss }) {
  useEffect(() => {
    if (!activeAlert) return undefined;
    const timeoutMs = activeAlert.level === "HIGH" ? 6500 : 4500;
    const timer = window.setTimeout(() => {
      onDismiss?.();
    }, timeoutMs);
    return () => window.clearTimeout(timer);
  }, [activeAlert, onDismiss]);

  if (!activeAlert) return null;

  const isHigh = activeAlert.level === "HIGH";
  const showFlash = isHigh && activeAlert.flashEnabled;

  return (
    <>
      {showFlash && (
        <div
          className="screen-flash-overlay"
          role="alertdialog"
          aria-live="assertive"
          aria-label="High priority attention alert"
          onClick={onDismiss}
        >
          <div className="flash-card" onClick={(e) => e.stopPropagation()}>
            <span className="level-badge HIGH">HIGH PRIORITY</span>
            <h2>{activeAlert.headline}</h2>
            <p className="flash-heard">Heard: “{activeAlert.heardText}”</p>
            <p className="muted">Confidence: {Math.round(activeAlert.confidence * 100)}%</p>
            <button type="button" className="primary-btn start" onClick={onDismiss}>
              Dismiss Alert
            </button>
          </div>
        </div>
      )}

      {!showFlash && (
        <div
          className={`toast-alert ${activeAlert.level}`}
          role="status"
          aria-live="polite"
        >
          <div>
            <span className={`level-badge ${activeAlert.level}`}>{activeAlert.level}</span>{" "}
            <strong>{activeAlert.headline}</strong>
            <div className="small muted">Heard: “{activeAlert.heardText}”</div>
          </div>
          <button type="button" className="ghost-btn" onClick={onDismiss}>
            Dismiss
          </button>
        </div>
      )}
    </>
  );
}
