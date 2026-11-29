import { getToken } from "../auth";
import type {
  HealthResponse,
  ResearchJobResponse,
  ResearchReport,
  ResearchRunHistoryResponse,
} from "../types/research";

const configuredApiUrl = import.meta.env.VITE_API_BASE_URL?.trim();
const deployedApiUrl = "https://multi-agent-ai-researcher-api-sqzqrybfbq-uc.a.run.app";
const API_BASE_URL = (configuredApiUrl || (import.meta.env.DEV ? "http://localhost:8000" : deployedApiUrl))
  .trim()
  .replace(/\/+$/, "");

class ResearchApiError extends Error {
  constructor(message: string, readonly status?: number) {
    super(message);
    this.name = "ResearchApiError";
  }
}

async function readError(response: Response): Promise<string> {
  try {
    const payload: unknown = await response.json();
    if (typeof payload === "object" && payload !== null && "detail" in payload) {
      const detail = (payload as { detail?: unknown }).detail;
      if (typeof detail === "string") return detail;
      if (detail !== undefined) return JSON.stringify(detail);
    }
  } catch {
    // The API may return an empty body or a non-JSON gateway response.
  }

  return `The research service returned HTTP ${response.status}.`;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  if (!API_BASE_URL) {
    throw new Error(
      "The research API has not been connected to this deployment yet. Set VITE_API_BASE_URL in the Netlify environment variables if you need to override the default deployed API URL.",
    );
  }

  const token = await getToken();
  let response: Response;

  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      headers: {
        Accept: "application/json",
        ...(init?.body ? { "Content-Type": "application/json" } : {}),
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
        ...init?.headers,
      },
    });
  } catch {
    throw new ResearchApiError(
      `Could not reach the research API at ${API_BASE_URL}. Check that the backend is running and VITE_API_BASE_URL is correct.`,
    );
  }

  if (!response.ok) {
    throw new ResearchApiError(await readError(response), response.status);
  }

  return (await response.json()) as T;
}

function pause(milliseconds: number): Promise<void> {
  return new Promise((resolve) => window.setTimeout(resolve, milliseconds));
}

async function pollResearchJob(
  jobId: string,
  onProgress?: (job: ResearchJobResponse) => void,
): Promise<ResearchJobResponse> {
  for (let attempt = 0; ; attempt += 1) {
    try {
      return await request<ResearchJobResponse>(
        `/research/jobs/${encodeURIComponent(jobId)}`,
      );
    } catch (error) {
      const status = error instanceof ResearchApiError ? error.status : undefined;
      const retryable =
        status === undefined ||
        status === 408 ||
        status === 425 ||
        status === 429 ||
        status === 503 ||
        status === 504;

      // A temporary status-check failure must not be mistaken for a failed
      // GPU job. Retry with bounded backoff while preserving the job ID.
      if (!retryable || attempt >= 6) throw error;

      onProgress?.({
        job_id: jobId,
        status: "running",
        stage: "Reconnecting to the research service to check progress",
      });
      await pause(Math.min(1000 * 2 ** attempt, 8000));
    }
  }
}

export async function runResearch(
  question: string,
  onProgress?: (job: ResearchJobResponse) => void,
): Promise<ResearchReport> {
  const started = await request<ResearchJobResponse | ResearchReport>("/research", {
    method: "POST",
    body: JSON.stringify({ question }),
  });

  // Local development may still run the local graph synchronously.
  if ("answer" in started) return started;

  let current = started;
  onProgress?.(current);

  while (current.status === "starting" || current.status === "queued" || current.status === "running") {
    await pause(2000);
    current = await pollResearchJob(started.job_id, onProgress);
    onProgress?.(current);
  }

  if (current.status === "failed") {
    throw new Error(current.error || "The research job failed. Please try again.");
  }
  if (!current.report) {
    throw new Error("The research job completed without returning a report.");
  }

  return current.report;
}

export function getResearchRun(runId: number): Promise<ResearchReport> {
  return request<ResearchReport>(`/runs/${runId}`);
}

export function listResearchRuns(limit = 50): Promise<ResearchRunHistoryResponse> {
  const boundedLimit = Math.max(1, Math.min(Math.trunc(limit), 100));
  return request<ResearchRunHistoryResponse>(`/runs?limit=${boundedLimit}`);
}

export function getHealth(): Promise<HealthResponse> {
  return request<HealthResponse>("/health");
}

export const apiBaseUrl = API_BASE_URL;
