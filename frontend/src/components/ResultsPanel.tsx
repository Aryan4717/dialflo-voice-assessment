import type { AnalysisStatus, AnalyzeResponse } from "../types/analysis";
import {
  formatAttributeLabel,
  formatConfidencePercent,
  formatLanguageLabel,
} from "../utils/format";

interface ResultsPanelProps {
  status: AnalysisStatus;
  result: AnalyzeResponse | null;
  errorMessage: string | null;
  onRetry?: () => void;
}

export function ResultsPanel({ status, result, errorMessage, onRetry }: ResultsPanelProps) {
  if (status === "loading") {
    return (
      <section className="card" aria-label="Analysis results">
        <div className="card-header">
          <div>
            <h2 className="card-title">Attribute Inference</h2>
            <p className="card-subtitle">Processing request via POST /analyze</p>
          </div>
          <span className="pill-badge pill-badge--peach">Running</span>
        </div>

        <div className="loading-panel" role="status" aria-live="polite">
          <strong>Extracting caller attributes...</strong>
          <div className="progress-bar-track" aria-hidden="true">
            <div className="progress-bar-indeterminate" />
          </div>
          <p className="card-subtitle">
            Decoding audio to 16 kHz mono, checking acoustic quality, and running language inference.
          </p>
        </div>
      </section>
    );
  }

  if (status === "error" && errorMessage) {
    return (
      <section className="card" aria-label="Analysis results">
        <div className="card-header">
          <div>
            <h2 className="card-title">Attribute Inference</h2>
            <p className="card-subtitle">Request failed</p>
          </div>
          <span className="pill-badge pill-badge--insufficient">Error</span>
        </div>

        <div className="alert-banner alert-banner--error" role="alert">
          {errorMessage}
        </div>

        {onRetry && (
          <div style={{ marginTop: "14px" }}>
            <button type="button" className="btn btn-secondary" onClick={onRetry}>
              Retry Analysis
            </button>
          </div>
        )}
      </section>
    );
  }

  if (status === "success" && result) {
    const qualityClass =
      result.audio_quality === "good"
        ? "pill-badge--good"
        : result.audio_quality === "degraded"
          ? "pill-badge--degraded"
          : "pill-badge--insufficient";

    const langIsUnknown = result.language.prediction.toLowerCase() === "unknown";
    const genderIsUnknown = result.gender.prediction.toLowerCase() === "unknown";
    const ageIsUnknown = result.age_bracket.prediction.toLowerCase() === "unknown";

    return (
      <section className="card" aria-label="Analysis results">
        <div className="card-header">
          <div>
            <h2 className="card-title">Attribute Inference</h2>
            <p className="card-subtitle">Live response from backend service</p>
          </div>
          <span className={`pill-badge ${qualityClass}`}>
            Quality: {result.audio_quality}
          </span>
        </div>

        <div className="results-stack">
          {result.audio_quality === "insufficient" && (
            <div className="alert-banner alert-banner--warning" role="status">
              Audio quality was flagged as <strong>insufficient</strong> (silent, too short, noisy, or unreadable). Predictions remain <code>unknown</code> to avoid unreliable guesses.
            </div>
          )}

          <div className="telemetry-grid">
            <div className="telemetry-item">
              <p className="telemetry-label">Processing Time</p>
              <p className="telemetry-value">{result.processing_ms} ms</p>
            </div>
            <div className="telemetry-item">
              <p className="telemetry-label">Audio Quality</p>
              <p className="telemetry-value">{formatAttributeLabel(result.audio_quality)}</p>
            </div>
          </div>

          <article className="attribute-card attribute-card--primary">
            <div className="attribute-header">
              <p className="attribute-label">Spoken Language</p>
              <span className="pill-badge pill-badge--peach">
                {langIsUnknown ? "unknown" : `ISO: ${result.language.prediction}`}
              </span>
            </div>
            <div className="attribute-value-row">
              <p className="attribute-value">{formatLanguageLabel(result.language.prediction)}</p>
              <p className="attribute-confidence">
                {formatConfidencePercent(result.language.confidence)}
              </p>
            </div>
            <div className="confidence-track" aria-hidden="true">
              <div
                className="confidence-fill"
                style={{ width: `${Math.min(100, Math.max(0, result.language.confidence * 100))}%` }}
              />
            </div>
            <p className="attribute-footnote">
              {langIsUnknown
                ? "Returned unknown when audio is unusable, confidence is below threshold, or language is ambiguous."
                : "Uncalibrated softmax posterior score from SpeechBrain VoxLingua107."}
            </p>
          </article>

          <article className="attribute-card">
            <div className="attribute-header">
              <p className="attribute-label">Speaker Gender</p>
              <span className="pill-badge pill-badge--indigo">
                {genderIsUnknown ? "unknown" : result.gender.prediction}
              </span>
            </div>
            <div className="attribute-value-row">
              <p className="attribute-value">{formatAttributeLabel(result.gender.prediction)}</p>
              <p className="attribute-confidence">
                {formatConfidencePercent(result.gender.confidence)}
              </p>
            </div>
            <div className="confidence-track" aria-hidden="true">
              <div
                className="confidence-fill confidence-fill--secondary"
                style={{ width: `${Math.min(100, Math.max(0, result.gender.confidence * 100))}%` }}
              />
            </div>
            {genderIsUnknown && (
              <p className="attribute-footnote">
                Not yet enabled on the backend; returns contract default &ldquo;unknown&rdquo;.
              </p>
            )}
          </article>

          <article className="attribute-card">
            <div className="attribute-header">
              <p className="attribute-label">Age Bracket</p>
              <span className="pill-badge pill-badge--neutral">
                {ageIsUnknown ? "unknown" : result.age_bracket.prediction}
              </span>
            </div>
            <div className="attribute-value-row">
              <p className="attribute-value">{formatAttributeLabel(result.age_bracket.prediction)}</p>
              <p className="attribute-confidence">
                {formatConfidencePercent(result.age_bracket.confidence)}
              </p>
            </div>
            <div className="confidence-track" aria-hidden="true">
              <div
                className="confidence-fill confidence-fill--secondary"
                style={{ width: `${Math.min(100, Math.max(0, result.age_bracket.confidence * 100))}%` }}
              />
            </div>
            {ageIsUnknown && (
              <p className="attribute-footnote">
                Not active in this service; returns contract default &ldquo;unknown&rdquo;.
              </p>
            )}
          </article>

          <div className="contact-id-footer">
            <span>Contact ID</span>
            <code className="contact-id-code">{result.contact_id}</code>
          </div>
        </div>
      </section>
    );
  }

  return (
    <section className="card" aria-label="Analysis results">
      <div className="card-header">
        <div>
          <h2 className="card-title">Attribute Inference</h2>
          <p className="card-subtitle">Awaiting recording</p>
        </div>
        <span className="pill-badge pill-badge--neutral">Idle</span>
      </div>

      <div className="empty-state">
        <p className="empty-state-title">No analysis results yet</p>
        <p className="empty-state-copy">
          Select an audio clip on the left and run analysis to inspect spoken language, confidence score, audio quality, and backend processing latency.
        </p>
      </div>
    </section>
  );
}
