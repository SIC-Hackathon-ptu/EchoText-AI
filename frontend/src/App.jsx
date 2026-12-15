import React, { useState } from "react";
import ListenView from "./components/ListenView";
import LogView from "./components/LogView";
import ProfileView from "./components/ProfileView";

export default function App() {
  const [activeTab, setActiveTab] = useState("listen");
  const [profileRevision, setProfileRevision] = useState(0);
  const [logRevision, setLogRevision] = useState(0);

  return (
    <div className="app-shell">
      <header className="app-header">
        <div>
          <h1>Attention Router</h1>
          <p className="subtitle">
            Deciding what deserves interrupting you, how, and showing why.
          </p>
        </div>
        <span className="phase-badge">
          Phase 4 · Repetition + Loudness + YAMNet + Triage
        </span>
      </header>

      <aside className="safety-banner" aria-label="Safety and privacy notice">
        <strong>Privacy &amp; Safety Notice:</strong> Live audio stays in a short in-memory ring
        buffer and is never written to disk (only optional enrollment recordings you save in
        Profile). This prototype is <strong>not</strong> a safety alarm replacement, does not
        replace sign language interpreters, and accuracy drops in noisy rooms.
      </aside>

      <nav className="tab-bar" aria-label="Primary views">
        <button
          type="button"
          className={`tab-btn ${activeTab === "listen" ? "active" : ""}`}
          onClick={() => setActiveTab("listen")}
        >
          Listen &amp; Why Cards
        </button>
        <button
          type="button"
          className={`tab-btn ${activeTab === "profile" ? "active" : ""}`}
          onClick={() => setActiveTab("profile")}
        >
          Profile &amp; Enrollment
        </button>
        <button
          type="button"
          className={`tab-btn ${activeTab === "log" ? "active" : ""}`}
          onClick={() => setActiveTab("log")}
        >
          Event Log &amp; CSV
        </button>
      </nav>

      <main>
        <div hidden={activeTab !== "listen"}>
          <ListenView
            onOpenProfile={() => setActiveTab("profile")}
            onProfileUpdated={() => setProfileRevision((r) => r + 1)}
            onEventLogged={() => setLogRevision((r) => r + 1)}
            profileRevision={profileRevision}
          />
        </div>
        {activeTab === "profile" && (
          <ProfileView
            profileRevision={profileRevision}
            onProfileSaved={() => setProfileRevision((r) => r + 1)}
          />
        )}
        {activeTab === "log" && (
          <LogView
            refreshKey={logRevision}
            onFeedbackUpdated={() => setProfileRevision((r) => r + 1)}
          />
        )}
      </main>
    </div>
  );
}
