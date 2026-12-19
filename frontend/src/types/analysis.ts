export type AudioQuality = "good" | "degraded" | "insufficient";

export interface AttributePrediction {
  prediction: string;
  confidence: number;
}

export interface AnalyzeResponse {
  contact_id: string;
  gender: AttributePrediction;
  age_bracket: AttributePrediction;
  language: AttributePrediction;
  processing_ms: number;
  audio_quality: AudioQuality;
}

export interface ReadinessResponse {
  ready: boolean;
  models: Record<string, "ready" | "unavailable">;
}

export interface SelectedAudioMeta {
  file: File;
  name: string;
  sizeBytes: number;
  durationSec: number | null;
}

export type AnalysisStatus = "idle" | "selected" | "loading" | "success" | "error";

export type InputMode = "upload" | "record";

export type RecordingStatus =
  | "idle"
  | "requesting"
  | "recording"
  | "recorded"
  | "error";

export type NavSection = "analyze" | "architecture";
