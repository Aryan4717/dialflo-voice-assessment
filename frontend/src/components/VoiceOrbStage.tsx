import type { AnalysisStatus, RecordingStatus } from "../types/analysis";

interface VoiceOrbStageProps {
  status: AnalysisStatus;
  recordingStatus?: RecordingStatus;
}

const STATUS_COPY: Record<AnalysisStatus, { title: string; subtitle: string }> = {
  idle: {
    title: "Ready for voice input",
    subtitle: "Upload a recording or record from your microphone to infer caller attributes.",
  },
  selected: {
    title: "Recording staged in memory",
    subtitle: "Click Analyze Recording to decode to 16 kHz mono and run inference.",
  },
  loading: {
    title: "Analyzing voice attributes...",
    subtitle: "Decoding stream, scoring signal quality, and running VoxLingua107 ECAPA.",
  },
  success: {
    title: "Analysis complete",
    subtitle: "Showing live attributes returned by the FastAPI inference service.",
  },
  error: {
    title: "Unable to analyze audio",
    subtitle: "Review the message below and try another recording.",
  },
};

export function VoiceOrbStage({ status, recordingStatus = "idle" }: VoiceOrbStageProps) {
  const isLiveRecording = recordingStatus === "recording";
  const copy = isLiveRecording
    ? {
        title: "Listening via microphone...",
        subtitle: "Speak clearly; click Stop Recording when finished to preview and submit.",
      }
    : STATUS_COPY[status];

  const isActivePulse = status === "loading" || isLiveRecording;
  const orbModifier = isActivePulse
    ? "voice-orb--loading"
    : status === "error" || recordingStatus === "error"
      ? "voice-orb--error"
      : status === "success"
        ? "voice-orb--success"
        : "";

  return (
    <div className="orb-stage" aria-live="polite">
      <div className="voice-orb-wrap" aria-hidden="true">
        <div className={`voice-orb-ring ${isActivePulse ? "voice-orb-ring--loading" : ""}`} />
        <div className={`voice-orb ${orbModifier}`} />
      </div>
      <p className="orb-caption">{copy.title}</p>
      <p className="orb-subcaption">{copy.subtitle}</p>
    </div>
  );
}
