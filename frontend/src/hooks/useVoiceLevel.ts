import { useEffect, useRef, useState } from "react";

const BAR_COUNT = 48;

export interface VoiceLevel {
  level: number;
  bars: number[];
}

const SILENT: VoiceLevel = {
  level: 0,
  bars: Array.from({ length: BAR_COUNT }, () => 0.08),
};

export function useVoiceLevel(stream: MediaStream | null, active: boolean): VoiceLevel {
  const [voice, setVoice] = useState<VoiceLevel>(SILENT);
  const frameRef = useRef<number | null>(null);

  useEffect(() => {
    if (!active || !stream) {
      setVoice(SILENT);
      return;
    }

    const AudioContextCtor =
      window.AudioContext ||
      (window as Window & { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AudioContextCtor) {
      return;
    }

    let context: AudioContext;
    try {
      context = new AudioContextCtor();
    } catch {
      return;
    }

    const source = context.createMediaStreamSource(stream);
    const analyser = context.createAnalyser();
    analyser.fftSize = 128;
    analyser.smoothingTimeConstant = 0.72;
    source.connect(analyser);

    const freq = new Uint8Array(analyser.frequencyBinCount);
    const time = new Uint8Array(analyser.fftSize);

    const tick = () => {
      analyser.getByteFrequencyData(freq);
      analyser.getByteTimeDomainData(time);

      let sum = 0;
      for (let i = 0; i < time.length; i += 1) {
        const centered = (time[i] - 128) / 128;
        sum += centered * centered;
      }
      const rms = Math.min(1, Math.sqrt(sum / time.length) * 2.4);

      const bars = Array.from({ length: BAR_COUNT }, (_, index) => {
        const sample = freq[Math.floor((index / BAR_COUNT) * freq.length)] ?? 0;
        return Math.max(0.08, sample / 255);
      });

      setVoice({ level: rms, bars });
      frameRef.current = window.requestAnimationFrame(tick);
    };

    void context.resume().catch(() => undefined);
    frameRef.current = window.requestAnimationFrame(tick);

    return () => {
      if (frameRef.current !== null) {
        window.cancelAnimationFrame(frameRef.current);
      }
      source.disconnect();
      analyser.disconnect();
      void context.close().catch(() => undefined);
      setVoice(SILENT);
    };
  }, [active, stream]);

  return voice;
}
