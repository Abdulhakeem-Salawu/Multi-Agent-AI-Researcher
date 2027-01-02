# LangChain Academy: Improving Agents with Evals — local setup

This lab uses the upstream course repository and your existing Qwen-backed Cloud Run gateway. It does **not** require a VM, a Cloud Run JupyterLab instance, or a new always-on GCP service.

## 1. Clone the course repository

Run these commands in PowerShell:

```powershell
git clone https://github.com/langchain-ai/lca-evals.git
cd lca-evals/travel-assistant
uv sync
```

The course expects Python 3.12 or newer and installs its dependencies with `uv`.

## 2. Configure the Qwen-compatible OpenAI endpoint

The course currently names its model `openai:gpt-5.5` in both the travel agent and several evaluator examples. The gateway preserves that model alias but routes requests to `axteam/Qwen3.5-4B-AWQ-4bit` on the dedicated Modal L4 worker.

Create your local `.env` file in `travel-assistant` using `.env.example` as the starting point, then set:

```dotenv
OPENAI_API_KEY=PASTE_THE_COURSE_GATEWAY_KEY_HERE
OPENAI_API_BASE=https://langchain-academy-qwen-gateway-sqzqrybfbq-uc.a.run.app/v1
OPENAI_BASE_URL=https://langchain-academy-qwen-gateway-sqzqrybfbq-uc.a.run.app/v1

LANGSMITH_API_KEY=PASTE_YOUR_LANGSMITH_API_KEY_HERE
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=travel-assistant

TRAVEL_MODEL=openai:gpt-5.5
```

Get the gateway key from Secret Manager in PowerShell (the command prints the key only in your local terminal):

```powershell
gcloud secrets versions access latest --secret=course-gateway-api-key --project=pioneering-axe-233302
```

Paste that value into `OPENAI_API_KEY`. Do not commit `.env` or share the key. Keep your own LangSmith API key in the local `.env` file; it is not the same as the gateway key.

Both `OPENAI_API_BASE` and `OPENAI_BASE_URL` are set deliberately: current LangChain OpenAI integrations prefer the former, while the underlying OpenAI SDK also recognizes the latter. The gateway base URL ends in `/v1`.

## 3. Run the first agent request

From `travel-assistant`:

```powershell
uv run python run.py "Find three family-friendly hotels in Lisbon and compare their main trade-offs."
```

The request should appear in the LangSmith project `travel-assistant`.

## 4. Open the course notebooks locally

You do not need JupyterLab hosted on Cloud Run. To use the notebooks, start the notebook server on your own computer:

```powershell
uv run --with notebook jupyter notebook notebooks/
```

Alternatively, use VS Code's Jupyter extension with the environment created by `uv sync`. In a notebook, ensure the variables from `.env` are loaded before creating LangChain models; where necessary, run:

```python
%load_ext dotenv
%dotenv
```

## 5. Important compatibility notes

- The gateway exposes the OpenAI Chat Completions shape, model alias `gpt-5.5`, and authenticated access using the gateway key.
- Non-streaming chat completions, tool calls and image input are the target compatibility surface. Streaming is not enabled in the current gateway implementation.
- Modal may return HTTP 303 for requests that run longer than its HTTP idle window. The Cloud Run gateway now follows these continuation redirects only when they remain on the configured Modal host, while retaining proxy authentication. This prevents a long cold start from being surfaced as a non-JSON 502 response.
- The same endpoint configuration applies to the travel agent and course LLM judges, including code that calls `init_chat_model("openai:gpt-5.5")`.
- Keep the notebooks and working tree local. The course uses LangSmith for tracing and evaluation artifacts; no Cloud Storage notebook mount is required for this workflow.

## 6. Cost and scaling

The Cloud Run gateway is request-based with no minimum instances and a maximum of one gateway container. The Modal GPU worker is configured with zero minimum containers, a maximum of one L4, no buffer container, and a 60-second idle scale-down window. Model files remain in a separate Modal volume, so the weights can be cached without keeping the GPU alive.

Modal's Starter plan includes $30/month of compute credit, shared by every app in the workspace. At the published L4 GPU rate of $0.000206/second, the GPU component alone is $0.7416 per active hour; CPU and memory are additional. The course worker's 60-second scale-down window reduces idle GPU billing, but scale-to-zero is not itself a monthly spend cap.

For a hard free-allowance guardrail, open Modal **Settings → Usage & Billing** and set:
- **Workspace usage limit: $30/month** (caps total workspace usage before credits).
- **Workspace spend limit: $0/month** (prevents out-of-pocket charges after credits).

These limits apply to the entire Modal workspace, including your existing Multi-Agent AI Researcher app. The usage limit can stop that production app as well once the shared cap is reached. Starter does not offer per-environment budgets, so there is no separate course-only hard cap at this plan level. Modal Volumes may still incur storage charges above the included 1 TiB allowance; this course's model cache is small relative to that allowance.
