import { useEffect, useRef } from "react";

import { useVoiceLevel } from "../hooks/useVoiceLevel";
import type { AnalysisStatus, RecordingStatus } from "../types/analysis";

interface VoiceOrbStageProps {
  status: AnalysisStatus;
  recordingStatus?: RecordingStatus;
  mediaStream?: MediaStream | null;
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
    subtitle: "Decoding stream, scoring signal quality, and running Whisper language detection.",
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

function prefersReducedMotion(): boolean {
  return (
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );
}

export function VoiceOrbStage({
  status,
  recordingStatus = "idle",
  mediaStream = null,
}: VoiceOrbStageProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const isLiveRecording = recordingStatus === "recording";
  const voice = useVoiceLevel(mediaStream, isLiveRecording);
  const copy = isLiveRecording
    ? {
        title: "Listening via microphone...",
        subtitle: "Speak clearly; click Stop Recording when finished to preview and submit.",
      }
    : recordingStatus === "requesting"
      ? {
          title: "Waiting for microphone...",
          subtitle: "Allow microphone access to start the live voice session.",
        }
      : STATUS_COPY[status];

  const visualState = isLiveRecording
    ? "listening"
    : recordingStatus === "requesting" || status === "loading"
      ? "analyzing"
      : status === "error" || recordingStatus === "error"
        ? "error"
        : status === "success"
          ? "success"
          : "idle";
  const voiceRef = useRef(voice);
  voiceRef.current = voice;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    let ctx: CanvasRenderingContext2D | null = null;
    try {
      ctx = canvas.getContext("2d");
    } catch {
      return;
    }
    if (!ctx) return;

    const reduced = prefersReducedMotion();
    let frame = 0;
    let raf = 0;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    const draw = () => {
      const size = canvas.clientWidth || 280;
      if (canvas.width !== size * dpr || canvas.height !== size * dpr) {
        canvas.width = size * dpr;
        canvas.height = size * dpr;
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, size, size);

      const cx = size / 2;
      const cy = size / 2;
      const t = reduced ? 0 : frame / 60;
      const idlePulse = 0.5 + Math.sin(t * 1.4) * 0.5;
      const live = visualState === "listening" ? voiceRef.current.level : 0;
      const radius =
        visualState === "listening"
          ? 62 + live * 22
          : visualState === "analyzing"
            ? 64 + idlePulse * 6
            : 66 + idlePulse * 3;

      const glow = ctx.createRadialGradient(cx, cy, radius * 0.2, cx, cy, radius * 1.8);
      glow.addColorStop(0, `rgba(255, 255, 255, ${0.12 + live * 0.22})`);
      glow.addColorStop(1, "rgba(255, 255, 255, 0)");
      ctx.fillStyle = glow;
      ctx.beginPath();
      ctx.arc(cx, cy, radius * 1.8, 0, Math.PI * 2);
      ctx.fill();

      const bars = visualState === "listening" ? voiceRef.current.bars : null;
      const barCount = bars?.length ?? 48;
      for (let i = 0; i < barCount; i += 1) {
        const angle = (i / barCount) * Math.PI * 2 - Math.PI / 2;
        const magnitude =
          visualState === "listening"
            ? (bars?.[i] ?? 0.08)
            : visualState === "analyzing"
              ? 0.18 + Math.abs(Math.sin(t * 3 + i * 0.35)) * 0.28
              : 0.1 + Math.abs(Math.sin(t * 0.8 + i * 0.2)) * 0.06;
        const inner = radius + 14;
        const outer = inner + 10 + magnitude * 28;
        ctx.strokeStyle =
          visualState === "error"
            ? `rgba(255, 255, 255, ${0.18 + magnitude * 0.35})`
            : `rgba(255, 255, 255, ${0.22 + magnitude * 0.7})`;
        ctx.lineWidth = 2;
        ctx.lineCap = "round";
        ctx.beginPath();
        ctx.moveTo(cx + Math.cos(angle) * inner, cy + Math.sin(angle) * inner);
        ctx.lineTo(cx + Math.cos(angle) * outer, cy + Math.sin(angle) * outer);
        ctx.stroke();
      }

      const orb = ctx.createRadialGradient(cx - 16, cy - 18, 8, cx, cy, radius);
      if (visualState === "error") {
        orb.addColorStop(0, "#f5f5f5");
        orb.addColorStop(0.45, "#a3a3a3");
        orb.addColorStop(1, "#404040");
      } else if (visualState === "success") {
        orb.addColorStop(0, "#ffffff");
        orb.addColorStop(0.42, "#e5e5e5");
        orb.addColorStop(1, "#525252");
      } else {
        orb.addColorStop(0, "#ffffff");
        orb.addColorStop(0.38, "#d4d4d4");
        orb.addColorStop(1, "#404040");
      }
      ctx.fillStyle = orb;
      ctx.beginPath();
      ctx.arc(cx, cy, radius, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = "rgba(231, 238, 241, 0.18)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(cx, cy, radius + 8, 0, Math.PI * 2);
      ctx.stroke();

      if (!reduced) {
        frame += 1;
        raf = window.requestAnimationFrame(draw);
      }
    };

    draw();
    return () => {
      if (raf) window.cancelAnimationFrame(raf);
    };
  }, [visualState]);

  return (
    <div className={`orb-stage orb-stage--${visualState}`} aria-live="polite">
      <div className="voice-orb-wrap" aria-hidden="true">
        <canvas ref={canvasRef} className="voice-orb-canvas" />
      </div>
      <p className="orb-caption">{copy.title}</p>
      <p className="orb-subcaption">{copy.subtitle}</p>
    </div>
  );
}
