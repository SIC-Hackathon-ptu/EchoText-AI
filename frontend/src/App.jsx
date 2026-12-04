import React from "react";
import ListenView from "./components/ListenView";

export default function App() {
  return (
    <div className="app-shell">
      <header className="app-header">
        <div>
          <h1>Attention Router</h1>
          <p className="subtitle">
            Deciding what deserves interrupting you, how, and showing why.
          </p>
        </div>
        <span className="phase-badge">Phase 1 · Live Audio + VAD + STT</span>
      </header>

      <aside className="safety-banner" aria-label="Safety and privacy notice">
        <strong>Privacy &amp; Safety Notice:</strong> Live audio stays in a short in-memory ring
        buffer and is never written to disk. This prototype is <strong>not</strong> a safety alarm
        replacement, does not replace sign language interpreters, and accuracy drops in noisy rooms
        (especially on short names).
      </aside>

      <main>
        <ListenView />
      </main>
    </div>
  );
}
