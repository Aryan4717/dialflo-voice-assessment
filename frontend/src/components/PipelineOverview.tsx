export function PipelineOverview() {
  return (
    <section className="pipeline-panel" aria-label="Pipeline and privacy architecture">
      <div className="card-header">
        <div>
          <h2 className="card-title">Audio Processing Pipeline &amp; Privacy</h2>
          <p className="card-subtitle">
            Actual backend stages executed for each <code>POST /analyze</code> request
          </p>
        </div>
        <span className="pill-badge pill-badge--indigo">In-Memory Only</span>
      </div>

      <div className="pipeline-grid">
        <div className="pipeline-step">
          <h3>1. Multipart Validation</h3>
          <p>
            Reads uploaded bytes in bounded chunks (25 MB limit) and validates content headers rather than trusting file extensions.
          </p>
        </div>
        <div className="pipeline-step">
          <h3>2. FFmpeg Standardization</h3>
          <p>
            Decodes WAV, MP3, M4A, WebM, OGG, and FLAC to a 16 kHz mono float32 waveform without writing permanent audio files.
          </p>
        </div>
        <div className="pipeline-step">
          <h3>3. Signal Quality Gate</h3>
          <p>
            Checks duration, silence/RMS, clipping, spectral flatness, SNR, and 80–4000 Hz speech energy before running model inference.
          </p>
        </div>
        <div className="pipeline-step">
          <h3>4. Whisper Language Inference</h3>
          <p>
            Runs faster-whisper language detection on once-loaded CPU weights and gates uncertain or ambiguous predictions to <code>unknown</code>.
          </p>
        </div>
      </div>

      <div className="alert-banner alert-banner--warning pipeline-privacy">
        <strong>Privacy Guarantee:</strong> Neither the frontend nor the backend persists audio to browser storage, databases, or permanent disk storage.
      </div>
    </section>
  );
}
