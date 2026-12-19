import { useRef, useState } from "react";
import type { ChangeEvent, DragEvent } from "react";

import { AUDIO_INPUT_ACCEPT } from "../config/audio";
import type { SelectedAudioMeta } from "../types/analysis";
import { formatDuration, formatFileSize } from "../utils/format";

interface AudioDropzoneProps {
  selectedFile: SelectedAudioMeta | null;
  validationError: string | null;
  isLoading: boolean;
  onSelectFile: (file: File) => void;
  onClearFile: () => void;
  onAnalyze: () => void;
}

export function AudioDropzone({
  selectedFile,
  validationError,
  isLoading,
  onSelectFile,
  onClearFile,
  onAnalyze,
}: AudioDropzoneProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [isDragOver, setIsDragOver] = useState(false);

  const openPicker = () => {
    if (!isLoading) {
      inputRef.current?.click();
    }
  };

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (file) {
      onSelectFile(file);
    }
    // Reset input value so re-selecting the exact same file triggers onChange
    event.target.value = "";
  };

  const handleDragOver = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    if (!isLoading) {
      setIsDragOver(true);
    }
  };

  const handleDragLeave = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragOver(false);
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragOver(false);
    if (isLoading) return;
    const file = event.dataTransfer.files?.[0];
    if (file) {
      onSelectFile(file);
    }
  };

  const canAnalyze = Boolean(selectedFile) && !validationError && !isLoading;

  return (
    <div>
      <div
        className={`dropzone ${isDragOver ? "dropzone--active" : ""} ${isLoading ? "dropzone--disabled" : ""}`}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        role="region"
        aria-label="Audio file upload area"
      >
        <input
          ref={inputRef}
          type="file"
          accept={AUDIO_INPUT_ACCEPT}
          onChange={handleFileChange}
          className="sr-only-input"
          aria-label="Select audio file"
          disabled={isLoading}
        />

        <div className="dropzone-icon" aria-hidden="true">
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
            <polyline points="17 8 12 3 7 8" />
            <line x1="12" y1="3" x2="12" y2="15" />
          </svg>
        </div>

        <p className="dropzone-title">Drag and drop a voice recording here</p>
        <p className="dropzone-hint">
          Supports WAV, MP3, M4A, WebM, OGG, and FLAC · Max 25 MB
        </p>
        <button
          type="button"
          className="btn btn-secondary"
          onClick={openPicker}
          disabled={isLoading}
        >
          {selectedFile ? "Choose Different File" : "Browse Audio File"}
        </button>
      </div>

      {validationError && (
        <div className="alert-banner alert-banner--error" role="alert">
          {validationError}
        </div>
      )}

      {selectedFile && (
        <div className="file-info-card" aria-label="Selected file information">
          <div className="file-info-main">
            <p className="file-name" title={selectedFile.name}>
              {selectedFile.name}
            </p>
            <div className="file-meta-row">
              <span>Size: {formatFileSize(selectedFile.sizeBytes)}</span>
              <span>Duration: {formatDuration(selectedFile.durationSec)}</span>
            </div>
          </div>

          <div className="file-actions">
            <button
              type="button"
              className="btn btn-ghost"
              onClick={openPicker}
              disabled={isLoading}
            >
              Replace
            </button>
            <button
              type="button"
              className="btn btn-ghost"
              onClick={onClearFile}
              disabled={isLoading}
            >
              Remove
            </button>
          </div>
        </div>
      )}

      <div className="analyze-footer">
        <button
          type="button"
          className="btn btn-primary"
          onClick={onAnalyze}
          disabled={!canAnalyze}
        >
          {isLoading ? "Analyzing Recording..." : "Analyze Recording"}
        </button>
        <p className="privacy-inline">
          Transient upload: recordings are never saved to local storage or permanent disk.
        </p>
      </div>
    </div>
  );
}
