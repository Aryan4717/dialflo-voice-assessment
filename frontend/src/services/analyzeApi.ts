import { buildApiUrl } from "../config/env";
import type { AnalyzeResponse, ReadinessResponse } from "../types/analysis";

export class ApiRequestError extends Error {
  readonly status: number | null;

  constructor(message: string, status: number | null = null) {
    super(message);
    this.name = "ApiRequestError";
    this.status = status;
  }
}

function isValidAttribute(value: unknown): boolean {
  if (!value || typeof value !== "object") return false;
  const record = value as Record<string, unknown>;
  return (
    typeof record.prediction === "string" &&
    typeof record.confidence === "number" &&
    Number.isFinite(record.confidence)
  );
}

function isValidAnalyzeResponse(data: unknown): data is AnalyzeResponse {
  if (!data || typeof data !== "object") return false;
  const r = data as Record<string, unknown>;
  return (
    typeof r.contact_id === "string" &&
    isValidAttribute(r.gender) &&
    isValidAttribute(r.age_bracket) &&
    isValidAttribute(r.language) &&
    typeof r.processing_ms === "number" &&
    Number.isFinite(r.processing_ms) &&
    (r.audio_quality === "good" || r.audio_quality === "degraded" || r.audio_quality === "insufficient")
  );
}

async function extractErrorDetail(response: Response): Promise<string> {
  try {
    const payload = (await response.json()) as { detail?: unknown };
    if (typeof payload?.detail === "string" && payload.detail.trim()) {
      return payload.detail;
    }
  } catch {
    // Ignore JSON parse failures on non-JSON error bodies
  }

  if (response.status === 413) {
    return "Uploaded audio exceeds the maximum 25 MB limit.";
  }
  if (response.status === 504) {
    return "Audio analysis timed out on the server. Please try a shorter clip.";
  }
  return `Analysis request failed (HTTP ${response.status}).`;
}

export async function analyzeAudio(file: File, signal?: AbortSignal): Promise<AnalyzeResponse> {
  const formData = new FormData();
  // Exact multipart field name expected by FastAPI POST /analyze
  formData.append("audio", file);

  let response: Response;
  try {
    // Let the browser automatically attach multipart/form-data boundary headers
    response = await fetch(buildApiUrl("/analyze"), {
      method: "POST",
      body: formData,
      signal,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new ApiRequestError("Analysis request was cancelled.", null);
    }
    throw new ApiRequestError(
      "Unable to reach the analysis backend. Verify the API server is running and VITE_API_BASE_URL is configured.",
      null,
    );
  }

  if (!response.ok) {
    const detail = await extractErrorDetail(response);
    throw new ApiRequestError(detail, response.status);
  }

  const json: unknown = await response.json();
  if (!isValidAnalyzeResponse(json)) {
    throw new ApiRequestError("Received an unexpected response format from the analysis API.", response.status);
  }

  return json;
}

export async function checkBackendStatus(signal?: AbortSignal): Promise<{
  online: boolean;
  ready: boolean;
}> {
  try {
    const healthRes = await fetch(buildApiUrl("/healthz"), { method: "GET", signal });
    if (!healthRes.ok) {
      return { online: false, ready: false };
    }
    const readyRes = await fetch(buildApiUrl("/readyz"), { method: "GET", signal });
    if (readyRes.ok) {
      const readyJson = (await readyRes.json()) as Partial<ReadinessResponse>;
      return { online: true, ready: Boolean(readyJson.ready) };
    }
    return { online: true, ready: false };
  } catch {
    return { online: false, ready: false };
  }
}
