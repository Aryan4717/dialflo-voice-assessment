import type { NavSection } from "../types/analysis";

interface SidebarProps {
  activeSection: NavSection;
  onSelectSection: (section: NavSection) => void;
  backendOnline: boolean | null;
  modelReady: boolean;
  isOpen: boolean;
  onClose: () => void;
}

export function Sidebar({
  activeSection,
  onSelectSection,
  backendOnline,
  modelReady,
  isOpen,
  onClose,
}: SidebarProps) {
  const statusDotClass =
    backendOnline === null
      ? "status-dot status-dot--degraded"
      : backendOnline && modelReady
        ? "status-dot status-dot--ready"
        : backendOnline
          ? "status-dot status-dot--degraded"
          : "status-dot status-dot--offline";

  const statusLabel =
    backendOnline === null
      ? "Checking API status..."
      : backendOnline && modelReady
        ? "API Online · Model Ready"
        : backendOnline
          ? "API Online · Model Loading"
          : "API Unreachable";

  const handleNav = (section: NavSection) => {
    onSelectSection(section);
    onClose();
  };

  return (
    <>
      {isOpen && (
        <div
          className="sidebar-backdrop sidebar-backdrop--open"
          onClick={onClose}
          aria-hidden="true"
        />
      )}
      <aside className={`sidebar ${isOpen ? "sidebar--open" : ""}`} aria-label="Primary navigation">
        <div className="sidebar-top">
          <div className="brand">
            <div className="brand-identity">
              <div className="brand-orb" aria-hidden="true" />
              <div>
                <p className="brand-title">Atrium Voice AI</p>
                <p className="brand-subtitle">Caller Attribute Engine</p>
              </div>
            </div>
            <button
              type="button"
              className="sidebar-close"
              onClick={onClose}
              aria-label="Close navigation menu"
            >
              ✕
            </button>
          </div>

          <nav className="nav-list">
            <button
              type="button"
              className={`nav-item ${activeSection === "analyze" ? "nav-item--active" : ""}`}
              onClick={() => handleNav("analyze")}
            >
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
                <path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z" />
                <path d="M19 10v2a7 7 0 0 1-14 0v-2" />
                <line x1="12" y1="19" x2="12" y2="22" />
              </svg>
              Voice Analysis
            </button>

            <button
              type="button"
              className={`nav-item ${activeSection === "architecture" ? "nav-item--active" : ""}`}
              onClick={() => handleNav("architecture")}
            >
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
                <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" />
              </svg>
              Pipeline &amp; Privacy
            </button>
          </nav>
        </div>

        <div className="sidebar-footer">
          <div className="status-card">
            <div className="status-row">
              <span className={statusDotClass} aria-hidden="true" />
              <span>{statusLabel}</span>
            </div>
            <p className="status-meta">
              Endpoint: <code>POST /analyze</code> · VoxLingua107 + ECAPA Gender
            </p>
          </div>

          <div className="privacy-card">
            <p className="privacy-title">
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
                <rect x="3" y="11" width="18" height="11" rx="2" ry="2" />
                <path d="M7 11V7a5 5 0 0 1 10 0v4" />
              </svg>
              In-Memory Processing
            </p>
            <p className="privacy-copy">
              Audio is processed strictly in memory for the active request and is never persisted on disk or in browser storage.
            </p>
          </div>
        </div>
      </aside>
    </>
  );
}
