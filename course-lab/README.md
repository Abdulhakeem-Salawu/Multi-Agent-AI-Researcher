# LangChain Academy evaluation course with Qwen

This lab keeps the upstream course intact and routes its OpenAI-compatible model calls to the isolated Qwen3.5-4B inference app on Modal through a small Cloud Run gateway.

## Architecture

- **Course code and notebooks:** upstream `langchain-ai/lca-evals`, cloned locally.
- **Notebook runtime:** your local Python 3.12 + `uv` environment. No JupyterLab VM or Cloud Run notebook is deployed.
- **Model runtime:** a separate Modal app named `langchain-academy-evals-qwen`, using `axteam/Qwen3.5-4B-AWQ-4bit` on one L4.
- **OpenAI-compatible URL:** the Cloud Run service `langchain-academy-qwen-gateway`, protected by a generated API key. The gateway authenticates to Modal with a dedicated Modal proxy token held in Secret Manager.
- **Tracing and evaluation:** LangSmith, using your own `LANGSMITH_API_KEY`.

The course uses the model name `openai:gpt-5.5` in its agent and several evaluator notebooks. The gateway advertises that alias but serves Qwen3.5-4B; it is an API-compatibility alias, not a claim that the underlying model is GPT-5.5.

## Local prerequisites

Install:
- Python 3.12
- `uv`
- Git
- Google Cloud CLI, authenticated to project `pioneering-axe-233302` with permission to read the course API key from Secret Manager

Run from the root of this repository:

```bash
bash course-lab/setup.sh
```

The script clones the upstream course to `~/langchain-academy-evals` by default, installs the `travel-assistant` dependencies, retrieves the gateway API key from Secret Manager, discovers the Cloud Run URL, and writes a private `.env` file. Set `LANGSMITH_API_KEY` in your shell before running it if you want the script to configure tracing automatically.

To choose another local course directory:

```bash
LANGCHAIN_EVALS_WORKDIR="$HOME/course-work/lca-evals" bash course-lab/setup.sh
```

## Run the course

```bash
cd ~/langchain-academy-evals/travel-assistant
uv run python run.py "Find a family-friendly three-day itinerary in Lisbon."
```

Start the notebooks:

```bash
cd ~/langchain-academy-evals/travel-assistant
uv run --with notebook jupyter notebook notebooks/
```

The Jupyter server here runs on your own computer only. It does not run in GCP.

## Run and test the gateway

The deployed gateway provides:
- `GET /health` — unauthenticated health check
- `GET /v1/models` — requires the course API key
- `POST /v1/chat/completions` — requires the course API key; non-streaming chat completions, tool calls and multimodal image messages are supported by the deployed Qwen worker

The gateway currently rejects streaming requests. Course agent and evaluator calls should use non-streaming completions.

## LangSmith

The setup script writes:
- `LANGSMITH_TRACING=true`
- `LANGSMITH_PROJECT=travel-assistant-qwen`

It uses `LANGSMITH_API_KEY` from the environment if present. Otherwise, add your key to the generated `.env` file yourself. Do not commit `.env`.

## Deployment

The GitHub Actions workflow `.github/workflows/deploy-langchain-evals-gateway.yml` is restricted to branch `feature/langchain-evals-lab`. It deploys the isolated Modal worker, runs generation/tool/image smoke tests, builds the gateway image in GitHub Actions, and deploys the Cloud Run service with zero minimum instances and a maximum of one instance.

It does not deploy or modify `multi-agent-ai-researcher-api`, the production Modal research app, or the Vue frontend branch.

## Cost and free-tier controls

The Modal Starter plan currently includes $30/month in compute credits for the **whole workspace**, not for each app. The GPU, CPU, and memory used by all Modal apps share those credits. On Starter, environment-level budgets are not available; the workspace budget is the hard cap across every app.

The course GPU worker is configured with:
- one L4 maximum
- zero minimum containers
- zero buffer containers
- a 5-minute scale-down window
- 4 physical CPU cores and 16 GiB memory
- no explicit region override

At published base rates, the worker's requested GPU + CPU + memory cost is approximately $1.06 per active hour at base rates, before idle tail and small web-function overhead, before any regional multiplier and excluding the small Modal API function. Model loading and the 15-second post-request idle tail are billable. Actual usable course hours are lower if other Modal apps have already used part of the shared $30 allowance.

**To prevent out-of-pocket Modal compute charges:** open Modal's Usage & Billing page and set a Workspace usage limit of $30 and a Workspace spend limit of $0. This is a workspace-wide hard cap and can stop the production research app as well as the course when the combined workspace reaches the limit. Choose a lower spend/usage cap only if you deliberately want to reserve credits for other workloads. Review the official [Modal budgets guide](https://modal.com/docs/guide/budgets) before applying the shared cap.

Cloud Run is configured with minimum instances set to zero, CPU throttling enabled, and a maximum of one instance. Its usage is separate from Modal and is expected to fit within Google Cloud's request-based free tier for light course use; GCP quotas are shared with your other services and are not a hard spending cap.
