import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import App from "../App";
import * as audioConfig from "../config/audio";

function mockHealthAndReadyFetch(fetchSpy: ReturnType<typeof vi.fn>) {
  fetchSpy.mockImplementation(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.endsWith("/healthz")) {
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }
    if (url.endsWith("/readyz")) {
      return new Response(JSON.stringify({ ready: true, models: { language: "ready" } }), {
        status: 200,
      });
    }
    return new Response(JSON.stringify({ detail: "Not found" }), { status: 404 });
  });
}

describe("Atrium Voice Attribute Dashboard", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.spyOn(audioConfig, "probeAudioDuration").mockResolvedValue(4.2);
  });

  it("renders initial idle state with Analyze button disabled", async () => {
    const fetchMock = vi.fn();
    mockHealthAndReadyFetch(fetchMock);
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    expect(screen.getByRole("heading", { name: /Caller Attribute Analysis/i })).toBeInTheDocument();
    expect(screen.getByText(/No analysis results yet/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Analyze Recording/i })).toBeDisabled();

    await waitFor(() => {
      expect(screen.getByText(/API Online · Model Ready/i)).toBeInTheDocument();
    });
  });

  it("validates invalid dropped files and displays file metadata for valid uploads", async () => {
    const fetchMock = vi.fn();
    mockHealthAndReadyFetch(fetchMock);
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    const dropzone = screen.getByRole("region", { name: /Audio file upload area/i });
    const badFile = new File(["not audio"], "notes.txt", { type: "text/plain" });
    fireEvent.drop(dropzone, { dataTransfer: { files: [badFile] } });

    expect(screen.getByRole("alert")).toHaveTextContent(/Unsupported/i);
    expect(screen.getByRole("button", { name: /Analyze Recording/i })).toBeDisabled();

    const goodFile = new File([new Uint8Array(2048)], "caller_clip.wav", { type: "audio/wav" });
    fireEvent.drop(dropzone, { dataTransfer: { files: [goodFile] } });

    expect(screen.getByText("caller_clip.wav")).toBeInTheDocument();
    expect(screen.getByText(/2\.0 KB/)).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.getByText(/4\.2s/)).toBeInTheDocument();
    });
    expect(screen.getByRole("button", { name: /Analyze Recording/i })).toBeEnabled();

    await userEvent.click(screen.getByRole("button", { name: /Remove/i }));
    expect(screen.queryByText("caller_clip.wav")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Analyze Recording/i })).toBeDisabled();
  });

  it("submits FormData audio field via Fetch, prevents duplicate clicks, and renders backend response", async () => {
    let resolveAnalyze!: (res: Response) => void;
    const analyzePromise = new Promise<Response>((resolve) => {
      resolveAnalyze = resolve;
    });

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
      if (url.endsWith("/analyze")) {
        expect(init?.method).toBe("POST");
        expect(init?.body).toBeInstanceOf(FormData);
        const fd = init?.body as FormData;
        expect(fd.get("audio")).toBeInstanceOf(File);
        expect(init?.headers).toBeUndefined();
        return analyzePromise;
      }
      return new Response(null, { status: 404 });
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);
    const input = screen.getByLabelText(/Select audio file/i);
    const wavFile = new File([new Uint8Array(4096)], "english_call.wav", { type: "audio/wav" });
    await userEvent.upload(input, wavFile);

    const analyzeBtn = screen.getByRole("button", { name: /Analyze Recording/i });
    await userEvent.click(analyzeBtn);

    // Loading state prevents duplicate submissions
    expect(screen.getByRole("button", { name: /Analyzing Recording/i })).toBeDisabled();
    expect(screen.getByText(/Extracting caller attributes/i)).toBeInTheDocument();

    resolveAnalyze(
      new Response(
        JSON.stringify({
          contact_id: "550e8400-e29b-41d4-a716-446655440000",
          gender: { prediction: "female", confidence: 0.885 },
          age_bracket: { prediction: "unknown", confidence: 0.0 },
          language: { prediction: "en", confidence: 0.914 },
          processing_ms: 118,
          audio_quality: "good",
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );

    await waitFor(() => {
      expect(screen.getByText("English")).toBeInTheDocument();
    });
    expect(screen.getByText("91.4%")).toBeInTheDocument();
    expect(screen.getByText("Female")).toBeInTheDocument();
    expect(screen.getByText("88.5%")).toBeInTheDocument();
    expect(screen.getByText("118 ms")).toBeInTheDocument();
    expect(screen.getByText(/Quality: good/i)).toBeInTheDocument();
    expect(screen.getByText("550e8400-e29b-41d4-a716-446655440000")).toBeInTheDocument();

    const analyzeCalls = fetchMock.mock.calls.filter(([url]) => String(url).endsWith("/analyze"));
    expect(analyzeCalls).toHaveLength(1);
  });

  it("displays clear error state when backend returns an HTTP error", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/healthz")) {
        return new Response(JSON.stringify({ ok: true }), { status: 200 });
      }
      if (url.endsWith("/readyz")) {
        return new Response(JSON.stringify({ ready: true, models: { language: "ready" } }), {
          status: 200,
        });
      }
      if (url.endsWith("/analyze")) {
        return new Response(JSON.stringify({ detail: "Audio processing timed out" }), { status: 504 });
      }
      return new Response(null, { status: 404 });
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);
    const input = screen.getByLabelText(/Select audio file/i);
    await userEvent.upload(input, new File([new Uint8Array(1024)], "clip.mp3", { type: "audio/mpeg" }));
    await userEvent.click(screen.getByRole("button", { name: /Analyze Recording/i }));

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/Audio processing timed out/i);
    });
    expect(screen.getByRole("button", { name: /Retry Analysis/i })).toBeInTheDocument();
  });

  it("navigates to Pipeline & Privacy section cleanly", async () => {
    const fetchMock = vi.fn();
    mockHealthAndReadyFetch(fetchMock);
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);
    await userEvent.click(screen.getByRole("button", { name: /Pipeline & Privacy/i }));

    expect(screen.getByRole("heading", { name: /Pipeline & Privacy Architecture/i })).toBeInTheDocument();
    expect(screen.getByText(/FFmpeg Standardization/i)).toBeInTheDocument();
    expect(screen.getByText(/Privacy Guarantee/i)).toBeInTheDocument();
  });

  it("handles unknown language predictions distinctly, shows gender when available, and supports Analyze Another Recording", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/healthz")) {
        return new Response(JSON.stringify({ ok: true }), { status: 200 });
      }
      if (url.endsWith("/readyz")) {
        return new Response(JSON.stringify({ ready: true, models: { language: "ready" } }), {
          status: 200,
        });
      }
      if (url.endsWith("/analyze")) {
        return new Response(
          JSON.stringify({
            contact_id: "11111111-2222-4333-8444-555555555555",
            gender: { prediction: "female", confidence: 0.892 },
            age_bracket: { prediction: "unknown", confidence: 0.0 },
            language: { prediction: "unknown", confidence: 0.0 },
            processing_ms: 84,
            audio_quality: "insufficient",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(null, { status: 404 });
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);
    const input = screen.getByLabelText(/Select audio file/i);
    await userEvent.upload(input, new File([new Uint8Array(1024)], "quiet.wav", { type: "audio/wav" }));
    await userEvent.click(screen.getByRole("button", { name: /Analyze Recording/i }));

    await waitFor(() => {
      expect(screen.getByText(/Unknown \(Not Identified\)/i)).toBeInTheDocument();
    });
    expect(screen.getByText("Not Classified")).toBeInTheDocument();
    expect(screen.getByText(/No confident match/i)).toBeInTheDocument();
    expect(screen.getByText(/Quality: insufficient/i)).toBeInTheDocument();
    expect(screen.getByText("Female")).toBeInTheDocument();
    expect(screen.getByText("89.2%")).toBeInTheDocument();
    expect(screen.getByText("84 ms")).toBeInTheDocument();
    expect(screen.getByText("11111111-2222-4333-8444-555555555555")).toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: /Analyze Another Recording/i }));
    expect(screen.getByText(/No analysis results yet/i)).toBeInTheDocument();
    expect(screen.queryByText("quiet.wav")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Analyze Recording/i })).toBeDisabled();
  });
});
