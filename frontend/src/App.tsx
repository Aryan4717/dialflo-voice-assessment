import { useEffect, useRef, useState } from "react";

import { AudioDropzone } from "./components/AudioDropzone";
import { PipelineOverview } from "./components/PipelineOverview";
import { ResultsPanel } from "./components/ResultsPanel";
import { Sidebar } from "./components/Sidebar";
import { VoiceOrbStage } from "./components/VoiceOrbStage";
import { probeAudioDuration, validateAudioFile } from "./config/audio";
import { analyzeAudio, ApiRequestError, checkBackendStatus } from "./services/analyzeApi";
import type {
  AnalysisStatus,
  AnalyzeResponse,
  NavSection,
  SelectedAudioMeta,
} from "./types/analysis";

export function App() {
  const [activeSection, setActiveSection] = useState<NavSection>("analyze");
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const [selectedFile, setSelectedFile] = useState<SelectedAudioMeta | null>(null);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [status, setStatus] = useState<AnalysisStatus>("idle");
  const [result, setResult] = useState<AnalyzeResponse | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);
  const [modelReady, setModelReady] = useState(false);

  const selectionSeqRef = useRef(0);
  const requestAbortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    void checkBackendStatus(controller.signal).then(({ online, ready }) => {
      if (!controller.signal.aborted) {
        setBackendOnline(online);
        setModelReady(ready);
      }
    });
    return () => {
      controller.abort();
      requestAbortRef.current?.abort();
    };
  }, []);

  const handleSelectFile = (file: File) => {
    if (status === "loading") return;

    const seq = ++selectionSeqRef.current;
    setResult(null);
    setErrorMessage(null);

    const error = validateAudioFile(file);
    if (error) {
      setSelectedFile(null);
      setValidationError(error);
      setStatus("idle");
      return;
    }

    setValidationError(null);
    setSelectedFile({
      file,
      name: file.name,
      sizeBytes: file.size,
      durationSec: null,
    });
    setStatus("selected");

    void probeAudioDuration(file).then((durationSec) => {
      if (selectionSeqRef.current !== seq) return;
      setSelectedFile((prev) => (prev ? { ...prev, durationSec } : prev));
    });
  };

  const handleClearFile = () => {
    if (status === "loading") return;
    selectionSeqRef.current += 1;
    setSelectedFile(null);
    setValidationError(null);
    setResult(null);
    setErrorMessage(null);
    setStatus("idle");
  };

  const handleAnalyze = async () => {
    if (status === "loading" || !selectedFile || validationError) {
      return;
    }

    requestAbortRef.current?.abort();
    const controller = new AbortController();
    requestAbortRef.current = controller;

    setStatus("loading");
    setErrorMessage(null);

    try {
      const response = await analyzeAudio(selectedFile.file, controller.signal);
      if (controller.signal.aborted) return;
      setResult(response);
      setStatus("success");
      setBackendOnline(true);
    } catch (err) {
      if (controller.signal.aborted) return;
      const message =
        err instanceof ApiRequestError
          ? err.message
          : "Unexpected error occurred while analyzing the audio recording.";
      setErrorMessage(message);
      setResult(null);
      setStatus("error");
    } finally {
      if (requestAbortRef.current === controller) {
        requestAbortRef.current = null;
      }
    }
  };

  return (
    <div className="app-shell">
      <Sidebar
        activeSection={activeSection}
        onSelectSection={setActiveSection}
        backendOnline={backendOnline}
        modelReady={modelReady}
        isOpen={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
      />

      <main className="main-area">
        <header className="main-header">
          <div className="header-left">
            <button
              type="button"
              className="menu-toggle"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open navigation menu"
            >
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
                <line x1="3" y1="6" x2="21" y2="6" />
                <line x1="3" y1="12" x2="21" y2="12" />
                <line x1="3" y1="18" x2="21" y2="18" />
              </svg>
            </button>

            <div>
              <span className="page-eyebrow">Caller Voice Intelligence</span>
              <h1 className="page-title">
                {activeSection === "analyze"
                  ? "Caller Attribute Analysis"
                  : "Pipeline & Privacy Architecture"}
              </h1>
              <p className="page-description">
                {activeSection === "analyze"
                  ? "Upload a voice recording to assess signal usability and infer spoken language using our SpeechBrain VoxLingua107 pipeline."
                  : "End-to-end audio ingestion, signal quality gating, and ephemeral in-memory execution details."}
              </p>
            </div>
          </div>
        </header>

        {activeSection === "analyze" ? (
          <div className="workspace-grid">
            <section className="card" aria-label="Voice upload and analysis controls">
              <div className="card-header">
                <div>
                  <h2 className="card-title">Voice Input</h2>
                  <p className="card-subtitle">Select or drop an audio clip for analysis</p>
                </div>
                <span className="pill-badge pill-badge--neutral">16 kHz Mono Target</span>
              </div>

              <VoiceOrbStage status={status} />

              <AudioDropzone
                selectedFile={selectedFile}
                validationError={validationError}
                isLoading={status === "loading"}
                onSelectFile={handleSelectFile}
                onClearFile={handleClearFile}
                onAnalyze={() => void handleAnalyze()}
              />
            </section>

            <ResultsPanel
              status={status}
              result={result}
              errorMessage={errorMessage}
              onRetry={selectedFile && !validationError ? () => void handleAnalyze() : undefined}
            />
          </div>
        ) : (
          <PipelineOverview />
        )}
      </main>
    </div>
  );
}

export default App;
