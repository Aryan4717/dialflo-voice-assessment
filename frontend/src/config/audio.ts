// Matches backend MAX_AUDIO_BYTES default (25 MB) in app/audio.py
export const MAX_AUDIO_BYTES = 25 * 1024 * 1024;

// Formats supported by our FFmpeg pipeline and app/audio.py
export const ACCEPTED_AUDIO_EXTENSIONS = [".wav", ".mp3", ".m4a", ".webm", ".ogg", ".flac"] as const;

export const ACCEPTED_AUDIO_MIME_TYPES = new Set<string>([
  "audio/wav",
  "audio/x-wav",
  "audio/wave",
  "audio/vnd.wave",
  "audio/mpeg",
  "audio/mp3",
  "audio/mp4",
  "audio/x-m4a",
  "audio/m4a",
  "audio/aac",
  "audio/webm",
  "video/webm",
  "audio/ogg",
  "application/ogg",
  "audio/flac",
  "audio/x-flac",
]);

export const AUDIO_INPUT_ACCEPT = [
  ...ACCEPTED_AUDIO_EXTENSIONS,
  "audio/wav",
  "audio/mpeg",
  "audio/mp4",
  "audio/x-m4a",
  "audio/webm",
  "audio/ogg",
  "audio/flac",
].join(",");

function getFileExtension(filename: string): string {
  const dotIdx = filename.lastIndexOf(".");
  return dotIdx >= 0 ? filename.slice(dotIdx).toLowerCase() : "";
}

export function validateAudioFile(file: File): string | null {
  if (!file) {
    return "Please select an audio file to analyze.";
  }
  if (file.size <= 0) {
    return "The selected file is empty (0 bytes). Please choose a valid recording.";
  }
  if (file.size > MAX_AUDIO_BYTES) {
    return "File exceeds the 25 MB maximum upload size enforced by the API.";
  }

  const ext = getFileExtension(file.name);
  const mime = (file.type || "").toLowerCase().split(";")[0].trim();

  const hasValidExt = (ACCEPTED_AUDIO_EXTENSIONS as readonly string[]).includes(ext);
  const hasValidMime = mime !== "" && ACCEPTED_AUDIO_MIME_TYPES.has(mime);

  // Reject explicitly non-audio MIME types even if renamed with an audio extension
  if (mime !== "" && !hasValidMime && !mime.startsWith("audio/") && mime !== "application/octet-stream") {
    return `Unsupported content type (${mime}). Accepted formats: WAV, MP3, M4A, WebM, OGG, FLAC.`;
  }

  if (!hasValidExt && !hasValidMime) {
    return "Unsupported audio format. Accepted formats: WAV, MP3, M4A, WebM, OGG, FLAC.";
  }

  return null;
}

/**
 * Probe local audio duration transiently in memory without storing any data.
 * Always revokes the temporary object URL immediately after metadata loads or errors.
 */
export function probeAudioDuration(file: File): Promise<number | null> {
  if (typeof URL === "undefined" || typeof URL.createObjectURL !== "function") {
    return Promise.resolve(null);
  }

  return new Promise((resolve) => {
    let settled = false;
    let objectUrl: string | null = null;
    const audio = new Audio();
    audio.preload = "metadata";

    const cleanup = () => {
      audio.removeEventListener("loadedmetadata", onLoaded);
      audio.removeEventListener("error", onError);
      audio.src = "";
      if (objectUrl) {
        URL.revokeObjectURL(objectUrl);
        objectUrl = null;
      }
    };

    const finish = (duration: number | null) => {
      if (settled) return;
      settled = true;
      window.clearTimeout(timer);
      cleanup();
      resolve(duration);
    };

    const onLoaded = () => {
      const dur = audio.duration;
      finish(Number.isFinite(dur) && dur > 0 ? dur : null);
    };

    const onError = () => finish(null);

    const timer = window.setTimeout(() => finish(null), 2000);

    try {
      objectUrl = URL.createObjectURL(file);
      audio.addEventListener("loadedmetadata", onLoaded);
      audio.addEventListener("error", onError);
      audio.src = objectUrl;
    } catch {
      finish(null);
    }
  });
}
