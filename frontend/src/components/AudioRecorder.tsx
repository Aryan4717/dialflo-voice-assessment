import type { RecordingStatus } from "../types/analysis";
import { formatFileSize } from "../utils/format";

interface AudioRecorderProps {
  recordingStatus: RecordingStatus;
  durationSec: number;
  recordedFile: File | null;
  previewUrl: string | null;
  recorderError: string | null;
  isAnalyzing: boolean;
  onStartRecording: () => void;
  onStopRecording: () => void;
  onDiscardRecording: () => void;
  onRecordAgain: () => void;
  onAnalyzeRecording: () => void;
}

function formatTimer(seconds: number): string {
  const total = Math.max(0, Math.floor(seconds));
  const mins = Math.floor(total / 60);
  const secs = total % 60;
  return `${mins.toString().padStart(2, "0")}:${secs.toString().padStart(2, "0")}`;
}

const STATUS_BADGE: Record<RecordingStatus, { label: string; className: string }> = {
  idle: { label: "Ready", className: "pill-badge pill-badge--neutral" },
  requesting: { label: "Requesting Mic...", className: "pill-badge pill-badge--indigo" },
  recording: { label: "Recording", className: "pill-badge pill-badge--insufficient" },
  recorded: { label: "Recorded", className: "pill-badge pill-badge--good" },
  error: { label: "Mic Error", className: "pill-badge pill-badge--insufficient" },
};

export function AudioRecorder({
  recordingStatus,
  durationSec,
  recordedFile,
  previewUrl,
  recorderError,
  isAnalyzing,
  onStartRecording,
  onStopRecording,
  onDiscardRecording,
  onRecordAgain,
  onAnalyzeRecording,
}: AudioRecorderProps) {
  const badge = STATUS_BADGE[recordingStatus];
  const isRecording = recordingStatus === "recording";
  const isRequesting = recordingStatus === "requesting";
  const hasRecording = recordingStatus === "recorded" && Boolean(recordedFile);

  return (
    <div className="recorder-panel session-panel" role="region" aria-label="Microphone recorder">
      <div className="recorder-status-bar">
        <div className="recorder-status-left">
          <span className={badge.className}>
            {isRecording && <span className="rec-live-dot" aria-hidden="true" />}
            {badge.label}
          </span>
          <span className="recorder-timer" role="timer" aria-label="Recording duration">
            {formatTimer(durationSec)}
          </span>
        </div>

        <span className="recorder-hint">Browser MediaRecorder · In-Memory</span>
      </div>

      <div className="recorder-controls">
        {!isRecording && !hasRecording && (
          <button
            type="button"
            className="btn btn-accent"
            onClick={onStartRecording}
            disabled={isRequesting || isAnalyzing}
          >
            {isRequesting ? "Waiting for Microphone..." : "Start Recording"}
          </button>
        )}

        {isRecording && (
          <button
            type="button"
            className="btn btn-danger"
            onClick={onStopRecording}
          >
            Stop Recording
          </button>
        )}
      </div>

      {recorderError && (
        <div className="alert-banner alert-banner--error" role="alert">
          {recorderError}
        </div>
      )}

      {hasRecording && recordedFile && (
        <div className="recorded-preview-card" aria-label="Recorded audio preview">
          <div className="file-info-main">
            <p className="file-name">{recordedFile.name}</p>
            <div className="file-meta-row">
              <span>Size: {formatFileSize(recordedFile.size)}</span>
              <span>Duration: {durationSec.toFixed(1)}s</span>
            </div>
          </div>

          {previewUrl && (
            <audio
              className="audio-preview-player"
              controls
              src={previewUrl}
              aria-label="Recorded audio playback"
            />
          )}

          <div className="recorder-preview-actions">
            <button
              type="button"
              className="btn btn-secondary"
              onClick={onRecordAgain}
              disabled={isAnalyzing}
            >
              Record Again
            </button>
            <button
              type="button"
              className="btn btn-ghost"
              onClick={onDiscardRecording}
              disabled={isAnalyzing}
            >
              Discard
            </button>
          </div>
        </div>
      )}

      <div className="analyze-footer">
        <button
          type="button"
          className="btn btn-primary"
          onClick={onAnalyzeRecording}
          disabled={!hasRecording || isAnalyzing || Boolean(recorderError)}
        >
          {isAnalyzing ? "Analyzing Recording..." : "Analyze Recording"}
        </button>
        <p className="privacy-inline">
          Microphone stream is stopped immediately after capture; audio stays in memory only.
        </p>
      </div>
    </div>
  );
}
