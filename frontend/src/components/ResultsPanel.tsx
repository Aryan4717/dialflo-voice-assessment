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
  onReset?: () => void;
}

export function ResultsPanel({
  status,
  result,
  errorMessage,
  onRetry,
  onReset,
}: ResultsPanelProps) {
  if (status === "loading") {
    return (
      <section className="results-panel" aria-label="Analysis results">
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
      <section className="results-panel" aria-label="Analysis results">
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

        <div className="results-actions">
          {onRetry && (
            <button type="button" className="btn btn-secondary" onClick={onRetry}>
              Retry Analysis
            </button>
          )}
          {onReset && (
            <button type="button" className="btn btn-ghost" onClick={onReset}>
              Analyze Another Recording
            </button>
          )}
        </div>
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

    const langIsUnknown = result.language.prediction.trim().toLowerCase() === "unknown";
    const genderIsUnknown = result.gender.prediction.trim().toLowerCase() === "unknown";
    const ageIsUnknown = result.age_bracket.prediction.trim().toLowerCase() === "unknown";

    return (
      <section className="results-panel" aria-label="Analysis results">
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

          <article
            className={`attribute-card ${
              langIsUnknown ? "attribute-card--unknown" : "attribute-card--primary"
            }`}
            aria-label="Spoken language result"
          >
            <div className="attribute-header">
              <p className="attribute-label">Spoken Language</p>
              <span className={`pill-badge ${langIsUnknown ? "pill-badge--neutral" : "pill-badge--peach"}`}>
                {langIsUnknown ? "Not Classified" : `ISO: ${result.language.prediction}`}
              </span>
            </div>

            {langIsUnknown ? (
              <>
                <div className="attribute-value-row">
                  <p className="attribute-value attribute-value--muted">
                    Unknown (Not Identified)
                  </p>
                  <p className="attribute-confidence attribute-confidence--muted">
                    No confident match
                  </p>
                </div>
                <p className="attribute-footnote">
                  {result.audio_quality === "insufficient"
                    ? "Inference was skipped because audio quality was insufficient."
                    : "Model confidence fell below threshold, or the spoken language was ambiguous or unsupported."}
                </p>
              </>
            ) : (
              <>
                <div className="attribute-value-row">
                  <p className="attribute-value">{formatLanguageLabel(result.language.prediction)}</p>
                  <p className="attribute-confidence">
                    {formatConfidencePercent(result.language.confidence)}
                  </p>
                </div>
                <div className="confidence-track" aria-hidden="true">
                  <div
                    className="confidence-fill"
                    style={{
                      transform: `scaleX(${Math.min(1, Math.max(0, result.language.confidence))})`,
                    }}
                  />
                </div>
                <p className="attribute-footnote">
                  Uncalibrated softmax posterior score from SpeechBrain VoxLingua107.
                </p>
              </>
            )}
          </article>

          <article
            className={`attribute-card ${genderIsUnknown ? "attribute-card--unknown" : ""}`}
            aria-label="Speaker gender result"
          >
            <div className="attribute-header">
              <p className="attribute-label">Speaker Gender</p>
              <span className={`pill-badge ${genderIsUnknown ? "pill-badge--neutral" : "pill-badge--indigo"}`}>
                {genderIsUnknown ? "Unavailable" : "Classified"}
              </span>
            </div>

            {genderIsUnknown ? (
              <>
                <div className="attribute-value-row">
                  <p className="attribute-value attribute-value--muted">Unknown</p>
                  <p className="attribute-confidence attribute-confidence--muted">
                    Not available
                  </p>
                </div>
                <p className="attribute-footnote">
                  Gender classification is not active or returned unknown for this recording.
                </p>
              </>
            ) : (
              <>
                <div className="attribute-value-row">
                  <p className="attribute-value">{formatAttributeLabel(result.gender.prediction)}</p>
                  <p className="attribute-confidence">
                    {formatConfidencePercent(result.gender.confidence)}
                  </p>
                </div>
                <div className="confidence-track" aria-hidden="true">
                  <div
                    className="confidence-fill confidence-fill--secondary"
                    style={{
                      transform: `scaleX(${Math.min(1, Math.max(0, result.gender.confidence))})`,
                    }}
                  />
                </div>
                <p className="attribute-footnote">
                  Estimated perceived vocal gender category (uncalibrated ECAPA softmax score).
                </p>
              </>
            )}
          </article>

          {!ageIsUnknown && (
            <article className="attribute-card" aria-label="Age bracket result">
              <div className="attribute-header">
                <p className="attribute-label">Age Bracket</p>
                <span className="pill-badge pill-badge--indigo">Classified</span>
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
                  style={{
                    transform: `scaleX(${Math.min(1, Math.max(0, result.age_bracket.confidence))})`,
                  }}
                />
              </div>
            </article>
          )}

          <div className="contact-id-footer">
            <span>Contact ID</span>
            <code className="contact-id-code">{result.contact_id}</code>
          </div>

          {onReset && (
            <div className="results-actions">
              <button type="button" className="btn btn-secondary" onClick={onReset}>
                Analyze Another Recording
              </button>
            </div>
          )}
        </div>
      </section>
    );
  }

  return (
    <section className="results-panel" aria-label="Analysis results">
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
          Select an audio clip or record from your microphone on the left to inspect spoken language, confidence score, audio quality, and processing time.
        </p>
      </div>
    </section>
  );
}
