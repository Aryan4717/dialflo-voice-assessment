import type { AnalysisStatus } from "../types/analysis";

interface VoiceOrbStageProps {
  status: AnalysisStatus;
}

const STATUS_COPY: Record<AnalysisStatus, { title: string; subtitle: string }> = {
  idle: {
    title: "Ready for voice input",
    subtitle: "Drop or select a caller recording to detect audio quality and spoken language.",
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
    subtitle: "Review the message below and select or upload another recording.",
  },
};

export function VoiceOrbStage({ status }: VoiceOrbStageProps) {
  const copy = STATUS_COPY[status];
  const orbModifier =
    status === "loading"
      ? "voice-orb--loading"
      : status === "error"
        ? "voice-orb--error"
        : status === "success"
          ? "voice-orb--success"
          : "";

  return (
    <div className="orb-stage" aria-live="polite">
      <div className="voice-orb-wrap" aria-hidden="true">
        <div className={`voice-orb-ring ${status === "loading" ? "voice-orb-ring--loading" : ""}`} />
        <div className={`voice-orb ${orbModifier}`} />
      </div>
      <p className="orb-caption">{copy.title}</p>
      <p className="orb-subcaption">{copy.subtitle}</p>
    </div>
  );
}
