import { useCallback, useEffect, useRef, useState } from "react";

import { validateAudioFile } from "../config/audio";
import type { RecordingStatus } from "../types/analysis";

const CANDIDATE_MIME_TYPES = [
  "audio/webm;codecs=opus",
  "audio/webm",
  "audio/ogg;codecs=opus",
  "audio/ogg",
  "audio/mp4",
] as const;

function resolveExtensionFromMime(mimeType: string): string {
  const base = mimeType.toLowerCase().split(";")[0].trim();
  if (base === "audio/ogg" || base === "application/ogg") return "ogg";
  if (base === "audio/mp4" || base === "audio/x-m4a" || base === "audio/m4a") return "m4a";
  if (base === "audio/wav" || base === "audio/x-wav") return "wav";
  return "webm";
}

export function negotiateRecorderMimeType(): string | null {
  if (typeof MediaRecorder === "undefined") {
    return null;
  }
  if (typeof MediaRecorder.isTypeSupported !== "function") {
    return "";
  }
  for (const mime of CANDIDATE_MIME_TYPES) {
    if (MediaRecorder.isTypeSupported(mime)) {
      return mime;
    }
  }
  return null;
}

function mapGetUserMediaError(err: unknown): string {
  if (err && typeof err === "object" && "name" in err) {
    const name = String((err as { name: string }).name);
    switch (name) {
      case "NotAllowedError":
      case "PermissionDeniedError":
        return "Microphone permission was denied. Please enable microphone access in your browser settings or upload an audio file.";
      case "NotFoundError":
      case "DevicesNotFoundError":
        return "No microphone device was detected. Connect a microphone or switch to Upload File.";
      case "NotReadableError":
      case "TrackStartError":
        return "Unable to access the microphone because it is busy or unavailable at the OS level.";
      case "SecurityError":
        return "Microphone recording is blocked by browser security rules or requires an HTTPS / localhost context.";
      case "OverconstrainedError":
        return "The attached microphone does not satisfy the required audio constraints.";
      case "NotSupportedError":
        return "Your browser does not support a compatible audio recording format.";
      default:
        break;
    }
  }
  if (err instanceof Error && err.message) {
    return err.message;
  }
  return "Unable to initialize microphone recording.";
}

export interface UseAudioRecorderResult {
  recordingStatus: RecordingStatus;
  durationSec: number;
  recordedFile: File | null;
  previewUrl: string | null;
  recorderError: string | null;
  mediaStream: MediaStream | null;
  startRecording: () => Promise<void>;
  stopRecording: () => void;
  discardRecording: () => void;
}

export function useAudioRecorder(): UseAudioRecorderResult {
  const [recordingStatus, setRecordingStatus] = useState<RecordingStatus>("idle");
  const [durationSec, setDurationSec] = useState(0);
  const [recordedFile, setRecordedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [recorderError, setRecorderError] = useState<string | null>(null);
  const [mediaStream, setMediaStream] = useState<MediaStream | null>(null);

  const streamRef = useRef<MediaStream | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const timerRef = useRef<number | null>(null);
  const startTimeRef = useRef<number>(0);
  const previewUrlRef = useRef<string | null>(null);
  const discardedRef = useRef(false);

  const stopTimer = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  const releaseStream = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => {
        try {
          track.stop();
        } catch {
          // Ignore track stop errors during cleanup
        }
      });
      streamRef.current = null;
    }
    setMediaStream(null);
  }, []);

  const revokePreview = useCallback(() => {
    if (previewUrlRef.current) {
      if (typeof URL !== "undefined" && typeof URL.revokeObjectURL === "function") {
        URL.revokeObjectURL(previewUrlRef.current);
      }
      previewUrlRef.current = null;
    }
    setPreviewUrl(null);
  }, []);

  const cleanupActiveSession = useCallback(() => {
    stopTimer();
    if (recorderRef.current && recorderRef.current.state !== "inactive") {
      try {
        recorderRef.current.stop();
      } catch {
        // Ignore stop error if already stopping
      }
    }
    recorderRef.current = null;
    chunksRef.current = [];
    releaseStream();
  }, [releaseStream, stopTimer]);

  useEffect(() => {
    return () => {
      discardedRef.current = true;
      cleanupActiveSession();
      revokePreview();
    };
  }, [cleanupActiveSession, revokePreview]);

  const discardRecording = useCallback(() => {
    discardedRef.current = true;
    cleanupActiveSession();
    revokePreview();
    setRecordedFile(null);
    setDurationSec(0);
    setRecorderError(null);
    setRecordingStatus("idle");
  }, [cleanupActiveSession, revokePreview]);

  const stopRecording = useCallback(() => {
    stopTimer();
    const recorder = recorderRef.current;
    if (recorder && recorder.state !== "inactive") {
      try {
        recorder.stop();
      } catch {
        releaseStream();
        setRecordingStatus("error");
        setRecorderError("Failed to stop recording cleanly.");
      }
    } else {
      releaseStream();
    }
  }, [releaseStream, stopTimer]);

  const startRecording = useCallback(async () => {
    if (recordingStatus === "requesting" || recordingStatus === "recording") {
      return;
    }

    // Check browser compatibility and secure context
    if (
      typeof navigator === "undefined" ||
      !navigator.mediaDevices ||
      typeof navigator.mediaDevices.getUserMedia !== "function"
    ) {
      setRecordingStatus("error");
      setRecorderError(
        "Microphone recording is unavailable in this browser or requires a secure HTTPS / localhost connection.",
      );
      return;
    }

    if (typeof MediaRecorder === "undefined") {
      setRecordingStatus("error");
      setRecorderError(
        "Your browser does not support MediaRecorder. Please upload an audio file instead.",
      );
      return;
    }

    const negotiatedMime = negotiateRecorderMimeType();
    if (negotiatedMime === null) {
      setRecordingStatus("error");
      setRecorderError(
        "No supported audio recording format (WebM/Opus, OGG, or MP4) is available in this browser.",
      );
      return;
    }

    discardedRef.current = false;
    cleanupActiveSession();
    revokePreview();
    setRecordedFile(null);
    setDurationSec(0);
    setRecorderError(null);
    setRecordingStatus("requesting");

    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (err) {
      setRecordingStatus("error");
      setRecorderError(mapGetUserMediaError(err));
      return;
    }

    if (discardedRef.current) {
      stream.getTracks().forEach((t) => t.stop());
      return;
    }

    streamRef.current = stream;
    setMediaStream(stream);

    let recorder: MediaRecorder;
    try {
      recorder = negotiatedMime
        ? new MediaRecorder(stream, { mimeType: negotiatedMime })
        : new MediaRecorder(stream);
    } catch (err) {
      releaseStream();
      setRecordingStatus("error");
      setRecorderError(mapGetUserMediaError(err));
      return;
    }

    recorderRef.current = recorder;
    chunksRef.current = [];

    recorder.ondataavailable = (event: BlobEvent) => {
      if (event.data && event.data.size > 0) {
        chunksRef.current.push(event.data);
      }
    };

    recorder.onerror = (event: Event) => {
      stopTimer();
      releaseStream();
      recorderRef.current = null;
      chunksRef.current = [];
      const recErr = (event as Event & { error?: DOMException }).error;
      setRecorderError(
        recErr?.message
          ? `Recording error: ${recErr.message}`
          : "An unexpected recording error occurred. Please try again.",
      );
      setRecordingStatus("error");
    };

    recorder.onstop = () => {
      stopTimer();
      releaseStream();
      recorderRef.current = null;

      if (discardedRef.current) {
        chunksRef.current = [];
        return;
      }

      const elapsedSec = Math.max(0.1, (Date.now() - startTimeRef.current) / 1000);
      const effectiveMime = recorder.mimeType || negotiatedMime || "audio/webm";
      const blob = new Blob(chunksRef.current, { type: effectiveMime });
      chunksRef.current = [];

      if (blob.size === 0) {
        setRecordedFile(null);
        setDurationSec(0);
        setRecorderError("No audio was captured. Please verify your microphone and record again.");
        setRecordingStatus("error");
        return;
      }

      const ext = resolveExtensionFromMime(effectiveMime);
      const file = new File([blob], `mic-recording.${ext}`, { type: effectiveMime });
      const validationErr = validateAudioFile(file);
      if (validationErr) {
        setRecordedFile(null);
        setDurationSec(0);
        setRecorderError(validationErr);
        setRecordingStatus("error");
        return;
      }

      const nextUrl =
        typeof URL !== "undefined" && typeof URL.createObjectURL === "function"
          ? URL.createObjectURL(blob)
          : null;
      previewUrlRef.current = nextUrl;
      setPreviewUrl(nextUrl);
      setRecordedFile(file);
      setDurationSec(elapsedSec);
      setRecorderError(null);
      setRecordingStatus("recorded");
    };

    try {
      startTimeRef.current = Date.now();
      recorder.start(250);
      setRecordingStatus("recording");
      timerRef.current = window.setInterval(() => {
        setDurationSec((Date.now() - startTimeRef.current) / 1000);
      }, 200);
    } catch (err) {
      releaseStream();
      recorderRef.current = null;
      setRecordingStatus("error");
      setRecorderError(mapGetUserMediaError(err));
    }
  }, [cleanupActiveSession, recordingStatus, releaseStream, revokePreview, stopTimer]);

  return {
    recordingStatus,
    durationSec,
    recordedFile,
    previewUrl,
    recorderError,
    mediaStream,
    startRecording,
    stopRecording,
    discardRecording,
  };
}
