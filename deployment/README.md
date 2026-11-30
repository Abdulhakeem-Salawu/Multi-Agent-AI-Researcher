# Observability deployment notes

## Install the optional integrations

```bash
pip install -e ".[observability]"
```

Langfuse Python SDK v5 is installed only on Python 3.11+. Python 3.10 deployments can still use Prometheus and OpenTelemetry; their Langfuse prompt-management calls fall back to checked-in prompts until the runtime is upgraded to Python 3.11+.

## Langfuse

Create a Langfuse project and add its public and secret keys to the environment. Set LANGFUSE_BASE_URL to an absolute URL including the scheme, for example https://cloud.langfuse.com (or your Langfuse region/self-hosted URL). The application automatically prefixes https:// when only a hostname is supplied. For GitHub Actions, store LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY under Settings → Secrets and variables → Actions → Repository secrets. LANGFUSE_BASE_URL and LANGFUSE_TRACE_CONTENT can also be stored as repository variables. Create text prompts using the names below and promote the version you intend to run to the production label (or set LANGFUSE_PROMPT_LABEL to a label you maintain).

| Prompt name | Purpose |
|---|---|
| research-planner | Initial search-query generation |
| research-writer | Evidence-grounded report synthesis |
| atomic-claim-extractor | Atomic factual-claim extraction |
| claim-verifier | Claim-to-evidence verification |
| knowledge-gap-planner | Follow-up query planning |
| report-reviewer | Whole-report quality review |

Each prompt should contain the corresponding system instructions currently present in research_agent/graph.py. Start by copying those instructions exactly; prompt changes should then be versioned and evaluated before promotion.

Prompt management is disabled by default. Enable it with LANGFUSE_PROMPT_MANAGEMENT_ENABLED=true. If a prompt cannot be fetched, the graph falls back to the checked-in system prompt and records the prompt source in observation metadata.

By default, full content capture is enabled. Langfuse receives graph-node input state and output updates, system/user prompts, LLM responses, web-search queries, and complete returned search-hit records (including retrieved passages and raw content when the provider supplies it). The `telemetry.content_capture_enabled` metadata attribute makes the setting visible on each observation. Set `LANGFUSE_TRACE_CONTENT=false` to disable content capture and keep operational metadata only. Full capture may send user-provided information and source text to your Langfuse project; review project access, retention and source/data usage restrictions before deploying.

## OpenTelemetry

Set OTEL_EXPORTER_OTLP_ENDPOINT to an OTLP/HTTP collector endpoint, such as http://otel-collector:4318. The service creates spans for each graph node and LLM/search call. Use OTEL_SERVICE_NAME to name this service in your backend.

## Prometheus and Grafana

The API exposes Prometheus metrics on /metrics when prometheus-client is installed. Start Prometheus with prometheus.yml in this folder, changing the target to the address of the API service on your deployment network.

The metrics include:
- run counts and run duration by entrypoint/outcome;
- node counts and node durations;
- web-search calls and latency;
- LLM calls and latency by model/outcome;
- claim-verification outcomes.

Import a dashboard into Grafana and build panels from those series. Keep labels low-cardinality: do not add user IDs, run IDs, full queries, URLs or claim text as metric labels.

## Evaluation

Run deterministic offline scoring against a saved report:

```bash
research-eval path/to/report.json \\
  --relevant-source-url https://example.org/primary-source
```

Relevant-source URLs must be human-labelled. A high citation-integrity or reviewer score is not proof that the report is factually correct; use adjudicated claim/evidence labels for that evaluation.


## GitHub Actions connectivity check

The `.github/workflows/langfuse-smoke.yml` workflow uses the repository secret names above. Run **Actions → Langfuse connectivity → Run workflow** on `feature/langgraph-foundation`, or let it run when its workflow/script files are pushed to that branch.

It calls the SDK's `auth_check()`, sends one synthetic observation, and flushes it. It does not include a real research question or source content. The workflow is not attached to pull-request events, so credentials are not passed to untrusted fork PR jobs.


## Modal interactive research service

The interactive GPU service is deployed separately from `evaluation/external/modal_app.py`, which remains dedicated to benchmark jobs.

### Deploy the Modal service

From the repository root, install the cloud and observability extras and authenticate the Modal CLI:

```bash
pip install -e '.[cloud,observability]'
modal setup
```

Configure these values in the deployment shell or project `.env` file before deployment:

- `TAVILY_KEY` (or `TAVILY_API_KEY`) for live search.
- `HF_TOKEN` if Hugging Face requires authentication for the selected model.
- `MODAL_RESEARCH_MODEL_ID=axteam/Qwen3.5-4B-AWQ-4bit` (the default AWQ INT4 checkpoint).
- `MODAL_RESEARCH_MODEL_REVISION=main` (resolved to an immutable Hugging Face commit before launch).
- Optional serving limits: `MODAL_RESEARCH_MAX_MODEL_LEN=32768`, `MODAL_RESEARCH_MAX_NUM_SEQS=8`, `MODAL_RESEARCH_GPU_MEMORY_UTILIZATION=0.88`, `MODAL_RESEARCH_SPECULATIVE_TOKENS=1`, `MODAL_RESEARCH_MAX_NEW_TOKENS=4096`.
- Langfuse keys and URL, `LANGFUSE_TRACE_CONTENT=true`, and OTLP exporter settings when observability is enabled.

Deploy:

```bash
modal deploy deployment/modal_research_app.py
```

The app is named `multi-agent-ai-researcher`. Its `research_api` function runs the existing LangGraph graph. Each L4 GPU worker starts a local vLLM 0.32.0 server with the AWQ INT4 Qwen3.5-4B checkpoint, BF16 MTP head, Qwen3.5 MTP speculative decoding, and text-only model loading. The graph calls that local server through the existing OpenAI-compatible model adapter; the public Modal API remains `/health` plus the existing research job endpoints. The shared Hugging Face cache volume stores model files between containers. Modal scales to at most two GPU containers in this initial configuration. Model loading and a real completion smoke test happen during worker startup, so the first request to a cold container has additional latency. See [Qwen3.5 vLLM runtime notes](QWEN35_VLLM.md) for the exact runtime settings and compatibility details.

### Create a dedicated proxy token

The Modal ASGI endpoint has `requires_proxy_auth=True`. Create a dedicated proxy token for the GCP backend:

```bash
modal workspace proxy-tokens create --name gcp-multi-agent-researcher
```

Store the one-time displayed token ID and secret in GCP Secret Manager. These are **proxy tokens** (ID prefix `wk-`, secret prefix `ws-`), not Modal API tokens (ID prefix `ak-`, secret prefix `as-`). The GCP API sends them as `Modal-Key` and `Modal-Secret` headers. Do not use GitHub Actions' `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` for this runtime connection.

### Configure the GCP Cloud Run API

Set the following Cloud Run environment variables:

| Variable | Value |
|---|---|
| `RESEARCH_EXECUTION_BACKEND` | `modal` |
| `MODAL_RESEARCH_URL` | The deployed Modal `research_api` HTTPS URL |
| `MODAL_PROXY_TOKEN_ID` | Secret Manager reference to `modal-proxy-token-id` |
| `MODAL_PROXY_TOKEN_SECRET` | Secret Manager reference to `modal-proxy-token-secret` |
| `MODAL_RESEARCH_TIMEOUT_SECONDS` | `900` initially; tune to the graph's maximum expected runtime |
| `RESEARCH_DB_PATH` | Durable GCP database path/configuration (do not use local container disk for production history) |

The FastAPI API retains local graph execution when `RESEARCH_EXECUTION_BACKEND=local`. With `modal`, it sends the question and a correlation ID to Modal, validates the returned `ResearchReport`, then stores the report in the GCP backend's configured run store. This milestone's SQLite store is suitable for local development only; Cloud Run production requires the PostgreSQL/Cloud SQL persistence milestone.

### Security and operations

- Keep Modal proxy credentials, Hugging Face credentials and Tavily credentials out of Netlify and browser code.
- Keep the Modal function private behind proxy authentication; do not enable unauthenticated access.
- Use a dedicated proxy token and rotate/revoke it through `modal workspace proxy-tokens` if exposed.
- GCP's timeout must exceed the expected research execution time. The GCP client deliberately does not automatically retry a timed-out request because the original GPU job may still be running.
- The first implementation is synchronous request/response. Durable asynchronous jobs, callback delivery, and streaming node progress are subsequent work.
- The initial Modal function allows up to two GPU containers; increase only after observing latency, concurrency and GPU cost.
- Langfuse content capture is enabled by default in the Modal container. Set `LANGFUSE_TRACE_CONTENT=false` when full prompt/source content should not be retained.


## GCP persistence selection

For the GCP API, set `RESEARCH_STORAGE_BACKEND=firestore`. The existing project database is the Firestore Native Standard `(default)` database in `us-central1`; keep Cloud Run in `us-central1` to avoid cross-region Firestore traffic. The GCP runtime service account needs `roles/datastore.user`. The `gcp` optional dependency installs `google-cloud-firestore`.

The free quota currently includes 1 GiB stored data, 50,000 reads/day, 20,000 writes/day, 20,000 deletes/day and 10 GiB monthly outbound transfer. Usage above these allowances may be billed. TTL, PITR, backups, restore and clone operations do not have free usage. Do not enable these features in the initial deployment.
