import { getToken } from "../auth";
import type { HealthResponse, ResearchReport } from "../types/research";

const configuredApiUrl = import.meta.env.VITE_API_BASE_URL?.trim();
const deployedApiUrl = "https://multi-agent-ai-researcher-api-sqzqrybfbq-uc.a.run.app";
const API_BASE_URL = (configuredApiUrl || (import.meta.env.DEV ? "http://localhost:8000" : deployedApiUrl))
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
