import { act, cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import App from "../App";

class FakeMediaRecorder {
  static supportedTypes = new Set<string>(["audio/webm;codecs=opus", "audio/webm"]);
  static instances: FakeMediaRecorder[] = [];
  static throwOnConstruct = false;

  static isTypeSupported(mime: string): boolean {
    return FakeMediaRecorder.supportedTypes.has(mime);
  }

  readonly stream: MediaStream;
  readonly mimeType: string;
  state: "inactive" | "recording" = "inactive";
  ondataavailable: ((ev: BlobEvent) => void) | null = null;
  onstop: (() => void) | null = null;
  onerror: ((ev: Event) => void) | null = null;

  constructor(stream: MediaStream, options?: { mimeType?: string }) {
    if (FakeMediaRecorder.throwOnConstruct) {
      throw new DOMException("Format not supported", "NotSupportedError");
    }
    this.stream = stream;
    this.mimeType = options?.mimeType || "audio/webm";
    FakeMediaRecorder.instances.push(this);
  }

  start(): void {
    this.state = "recording";
  }

  stop(): void {
    if (this.state === "inactive") return;
    this.state = "inactive";
    this.ondataavailable?.({
      data: new Blob([new Uint8Array(1024)], { type: this.mimeType }),
    } as BlobEvent);
    this.onstop?.();
  }

  triggerError(message = "Hardware encoder failed"): void {
    this.state = "inactive";
    this.onerror?.({
      error: new DOMException(message, "UnknownError"),
    } as unknown as Event);
  }
}

function createFakeStream() {
  const track = { stop: vi.fn(), kind: "audio" };
  return {
    track,
    stream: {
      getTracks: () => [track],
    } as unknown as MediaStream,
  };
}

function mockBaseFetch(extraHandler?: (url: string, init?: RequestInit) => Promise<Response> | Response) {
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url.endsWith("/healthz")) {
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }
    if (url.endsWith("/readyz")) {
      return new Response(JSON.stringify({ ready: true, models: { language: "ready" } }), {
        status: 200,
      });
    }
    if (extraHandler) {
      return extraHandler(url, init);
    }
    return new Response(null, { status: 404 });
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

describe("Microphone Recording Workflow", () => {
  const origMediaDevices = navigator.mediaDevices;
  const origCreateObjectURL = URL.createObjectURL;
  const origRevokeObjectURL = URL.revokeObjectURL;

  beforeEach(() => {
    FakeMediaRecorder.instances = [];
    FakeMediaRecorder.supportedTypes = new Set(["audio/webm;codecs=opus", "audio/webm"]);
    FakeMediaRecorder.throwOnConstruct = false;

    vi.stubGlobal("MediaRecorder", FakeMediaRecorder);
    URL.createObjectURL = vi.fn().mockReturnValue("blob:mock-audio-preview");
    URL.revokeObjectURL = vi.fn();
  });

  afterEach(() => {
    cleanup();
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: origMediaDevices,
    });
    URL.createObjectURL = origCreateObjectURL;
    URL.revokeObjectURL = origRevokeObjectURL;
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("records audio, stops mic tracks, previews playback, and submits to POST /analyze", async () => {
    const { track, stream } = createFakeStream();
    const getUserMedia = vi.fn().mockResolvedValue(stream);
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: { getUserMedia },
    });

    const fetchMock = mockBaseFetch(async (url, init) => {
      if (url.endsWith("/analyze")) {
        const fd = init?.body as FormData;
        const uploaded = fd.get("audio") as File;
        expect(uploaded).toBeInstanceOf(File);
        expect(uploaded.name).toBe("mic-recording.webm");
        return new Response(
          JSON.stringify({
            contact_id: "550e8400-e29b-41d4-a716-446655440000",
            gender: { prediction: "unknown", confidence: 0.0 },
            age_bracket: { prediction: "unknown", confidence: 0.0 },
            language: { prediction: "en", confidence: 0.93 },
            processing_ms: 95,
            audio_quality: "good",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(null, { status: 404 });
    });

    render(<App />);
    await userEvent.click(screen.getByRole("tab", { name: /Record Mic/i }));

    expect(screen.getByRole("button", { name: /Analyze Recording/i })).toBeDisabled();
    await userEvent.click(screen.getByRole("button", { name: /Start Recording/i }));

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /Stop Recording/i })).toBeInTheDocument();
    });
    expect(getUserMedia).toHaveBeenCalledWith({ audio: true });

    await userEvent.click(screen.getByRole("button", { name: /Stop Recording/i }));

    expect(track.stop).toHaveBeenCalledTimes(1);
    const audioPlayer = screen.getByLabelText(/Recorded audio playback/i) as HTMLAudioElement;
    expect(audioPlayer).toHaveAttribute("src", "blob:mock-audio-preview");
    expect(screen.getByRole("button", { name: /Record Again/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Discard/i })).toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: /Analyze Recording/i }));

    await waitFor(() => {
      expect(screen.getByText("English")).toBeInTheDocument();
    });
    expect(screen.getByText("93.0%")).toBeInTheDocument();
    expect(fetchMock).toHaveBeenCalled();
  });

  it("supports discarding and recording again while revoking preview URLs", async () => {
    const first = createFakeStream();
    const second = createFakeStream();
    const getUserMedia = vi
      .fn()
      .mockResolvedValueOnce(first.stream)
      .mockResolvedValueOnce(second.stream);
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: { getUserMedia },
    });
    mockBaseFetch();

    render(<App />);
    await userEvent.click(screen.getByRole("tab", { name: /Record Mic/i }));

    await userEvent.click(screen.getByRole("button", { name: /Start Recording/i }));
    await waitFor(() => expect(screen.getByRole("button", { name: /Stop Recording/i })).toBeInTheDocument());
    await userEvent.click(screen.getByRole("button", { name: /Stop Recording/i }));

    await userEvent.click(screen.getByRole("button", { name: /Discard/i }));
    expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:mock-audio-preview");
    expect(screen.queryByLabelText(/Recorded audio playback/i)).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Start Recording/i })).toBeInTheDocument();

    // Record -> Record Again immediately starts a fresh session
    await userEvent.click(screen.getByRole("button", { name: /Start Recording/i }));
    await waitFor(() => expect(screen.getByRole("button", { name: /Stop Recording/i })).toBeInTheDocument());
    expect(first.track.stop).toHaveBeenCalled();
  });

  it("handles permission denial and missing microphone devices", async () => {
    const getUserMedia = vi
      .fn()
      .mockRejectedValueOnce(new DOMException("Denied", "NotAllowedError"))
      .mockRejectedValueOnce(new DOMException("No mic", "NotFoundError"));
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: { getUserMedia },
    });
    mockBaseFetch();

    render(<App />);
    await userEvent.click(screen.getByRole("tab", { name: /Record Mic/i }));

    await userEvent.click(screen.getByRole("button", { name: /Start Recording/i }));
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/permission was denied/i);
    });

    await userEvent.click(screen.getByRole("button", { name: /Start Recording/i }));
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/No microphone device was detected/i);
    });
  });

  it("handles unsupported recording formats, missing browser APIs, and recording errors", async () => {
    FakeMediaRecorder.supportedTypes = new Set();
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: { getUserMedia: vi.fn() },
    });
    mockBaseFetch();

    render(<App />);
    await userEvent.click(screen.getByRole("tab", { name: /Record Mic/i }));
    await userEvent.click(screen.getByRole("button", { name: /Start Recording/i }));
    expect(screen.getByRole("alert")).toHaveTextContent(/No supported audio recording format/i);

    // Now simulate valid format + runtime MediaRecorder error
    FakeMediaRecorder.supportedTypes = new Set(["audio/webm"]);
    const { track, stream } = createFakeStream();
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: { getUserMedia: vi.fn().mockResolvedValue(stream) },
    });

    await userEvent.click(screen.getByRole("button", { name: /Start Recording/i }));
    await waitFor(() => expect(screen.getByRole("button", { name: /Stop Recording/i })).toBeInTheDocument());

    act(() => {
      FakeMediaRecorder.instances[0].triggerError("Device disconnected");
    });

    expect(track.stop).toHaveBeenCalledTimes(1);
    expect(screen.getByRole("alert")).toHaveTextContent(/Device disconnected/i);

    // Simulate missing navigator.mediaDevices
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: undefined,
    });
    await userEvent.click(screen.getByRole("button", { name: /Start Recording/i }));
    expect(screen.getByRole("alert")).toHaveTextContent(/unavailable in this browser/i);
  });

  it("stops active microphone stream tracks when component unmounts", async () => {
    const { track, stream } = createFakeStream();
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: { getUserMedia: vi.fn().mockResolvedValue(stream) },
    });
    mockBaseFetch();

    const { unmount } = render(<App />);
    await userEvent.click(screen.getByRole("tab", { name: /Record Mic/i }));
    await userEvent.click(screen.getByRole("button", { name: /Start Recording/i }));
    await waitFor(() => expect(screen.getByRole("button", { name: /Stop Recording/i })).toBeInTheDocument());

    unmount();
    expect(track.stop).toHaveBeenCalled();
  });
});
