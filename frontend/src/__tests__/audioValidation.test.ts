import { describe, expect, it } from "vitest";

import { MAX_AUDIO_BYTES, validateAudioFile } from "../config/audio";
import { formatConfidencePercent, formatDuration, formatFileSize, formatLanguageLabel } from "../utils/format";

describe("validateAudioFile", () => {
  it("accepts backend-supported audio formats within size limit", () => {
    const wav = new File([new Uint8Array(128)], "sample.wav", { type: "audio/wav" });
    const mp3 = new File([new Uint8Array(128)], "sample.mp3", { type: "audio/mpeg" });
    const m4a = new File([new Uint8Array(128)], "sample.m4a", { type: "audio/mp4" });
    const webm = new File([new Uint8Array(128)], "clip.webm", { type: "audio/webm" });

    expect(validateAudioFile(wav)).toBeNull();
    expect(validateAudioFile(mp3)).toBeNull();
    expect(validateAudioFile(m4a)).toBeNull();
    expect(validateAudioFile(webm)).toBeNull();
  });

  it("rejects empty files", () => {
    const empty = new File([], "empty.wav", { type: "audio/wav" });
    expect(validateAudioFile(empty)).toMatch(/empty/i);
  });

  it("rejects files larger than 25 MB", () => {
    const oversized = new File([new Uint8Array(16)], "huge.wav", { type: "audio/wav" });
    Object.defineProperty(oversized, "size", { value: MAX_AUDIO_BYTES + 1 });
    expect(validateAudioFile(oversized)).toMatch(/25 MB/);
  });

  it("rejects unsupported extensions and non-audio MIME types", () => {
    const textFile = new File(["hello"], "notes.txt", { type: "text/plain" });
    const spoofedPng = new File([new Uint8Array(32)], "fake.wav", { type: "image/png" });

    expect(validateAudioFile(textFile)).toMatch(/Unsupported/i);
    expect(validateAudioFile(spoofedPng)).toMatch(/Unsupported/i);
  });
});

describe("format utilities", () => {
  it("formats sizes, durations, confidence, and language codes", () => {
    expect(formatFileSize(512)).toBe("512 B");
    expect(formatFileSize(2048)).toBe("2.0 KB");
    expect(formatDuration(4.26)).toBe("4.3s");
    expect(formatDuration(null)).toBe("Duration detected on decode");
    expect(formatConfidencePercent(0.873)).toBe("87.3%");
    expect(formatLanguageLabel("en")).toBe("English");
    expect(formatLanguageLabel("unknown")).toBe("Unknown");
  });
});
