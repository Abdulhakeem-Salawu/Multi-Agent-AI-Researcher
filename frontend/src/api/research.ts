import type { HealthResponse, ResearchReport } from "../types/research";

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "http://localhost:8000")
  .trim()
  .replace(/\/+$/, "");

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
  let response: Response;

  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      headers: {
        Accept: "application/json",
        ...(init?.body ? { "Content-Type": "application/json" } : {}),
        ...init?.headers,
      },
    });
  } catch {
    throw new Error(
      `Could not reach the research API at ${API_BASE_URL}. Check that the backend is running and VITE_API_BASE_URL is correct.`,
    );
  }

  if (!response.ok) {
    throw new Error(await readError(response));
  }

  return (await response.json()) as T;
}

export function runResearch(question: string): Promise<ResearchReport> {
  return request<ResearchReport>("/research", {
    method: "POST",
    body: JSON.stringify({ question }),
  });
}

export function getResearchRun(runId: number): Promise<ResearchReport> {
  return request<ResearchReport>(`/runs/${runId}`);
}

export function getHealth(): Promise<HealthResponse> {
  return request<HealthResponse>("/health");
}

export const apiBaseUrl = API_BASE_URL;
