#!/usr/bin/env bash
set -euo pipefail

PROJECT_ID="${GCP_PROJECT_ID:-pioneering-axe-233302}"
REGION="${GCP_REGION:-us-central1}"
SERVICE_NAME="${COURSE_GATEWAY_SERVICE:-langchain-academy-qwen-gateway}"
WORKDIR="${LANGCHAIN_EVALS_WORKDIR:-$HOME/langchain-academy-evals}"
COURSE_REPO="https://github.com/langchain-ai/lca-evals.git"

for cmd in git uv gcloud python3; do
  command -v "$cmd" >/dev/null 2>&1 || {
    echo "Missing required command: $cmd" >&2
    exit 1
  }
done

python3 - <<'PY'
import sys
if sys.version_info < (3, 12):
    raise SystemExit("Python 3.12 or newer is required for the course.")
PY

gcloud auth print-access-token >/dev/null
GATEWAY_URL="$(gcloud run services describe "$SERVICE_NAME" \
  --project="$PROJECT_ID" --region="$REGION" --format='value(status.url)')"
if [[ -z "$GATEWAY_URL" ]]; then
  echo "Could not resolve Cloud Run service URL. Deploy the gateway first." >&2
  exit 1
fi

API_KEY="$(gcloud secrets versions access latest \
  --secret=course-gateway-api-key --project="$PROJECT_ID")"
if [[ -z "$API_KEY" ]]; then
  echo "The course gateway API key is empty or unavailable in Secret Manager." >&2
  exit 1
fi

if [[ -d "$WORKDIR/.git" ]]; then
  git -C "$WORKDIR" remote get-url origin >/dev/null
  echo "Using existing course clone at $WORKDIR"
else
  mkdir -p "$(dirname "$WORKDIR")"
  git clone "$COURSE_REPO" "$WORKDIR"
fi

if [[ ! -f "$WORKDIR/travel-assistant/pyproject.toml" ]]; then
  echo "The upstream repository does not contain travel-assistant/pyproject.toml." >&2
  exit 1
fi

uv sync --project "$WORKDIR/travel-assistant"

export COURSE_GATEWAY_URL="$GATEWAY_URL"
export COURSE_OPENAI_KEY="$API_KEY"
export COURSE_LANGSMITH_KEY="${LANGSMITH_API_KEY:-}"

python3 - "$WORKDIR/travel-assistant/.env" <<'PY'
import os
import sys
from pathlib import Path

path = Path(sys.argv[1])
existing = {}
if path.exists():
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        existing[key.strip()] = value.strip().strip('"').strip("'")

base = os.environ["COURSE_GATEWAY_URL"].rstrip("/") + "/v1"
values = {
    "OPENAI_API_KEY": os.environ["COURSE_OPENAI_KEY"],
    "OPENAI_BASE_URL": base,
    "OPENAI_API_BASE": base,
    "TRAVEL_MODEL": "openai:gpt-5.5",
    "LANGSMITH_TRACING": "true",
    "LANGSMITH_PROJECT": "travel-assistant-qwen",
}
langsmith_key = os.environ.get("COURSE_LANGSMITH_KEY", "").strip()
if langsmith_key:
    values["LANGSMITH_API_KEY"] = langsmith_key
elif existing.get("LANGSMITH_API_KEY"):
    values["LANGSMITH_API_KEY"] = existing["LANGSMITH_API_KEY"]

existing.update(values)
body = "\n".join(f"{key}={value}" for key, value in existing.items()) + "\n"
path.write_text(body, encoding="utf-8")
path.chmod(0o600)
print(f"Configured {path} (secrets not printed).")
PY

unset API_KEY
echo
echo "Course setup completed."
echo "Workspace: $WORKDIR"
echo "OpenAI base URL: $GATEWAY_URL/v1"
echo "Model alias: gpt-5.5 (served by Qwen3.5-4B-AWQ-4bit)"
echo
echo "Run:"
echo "  cd \"$WORKDIR/travel-assistant\""
echo "  uv run python run.py \"Find a family-friendly three-day itinerary in Lisbon.\""
echo
echo "For notebooks:"
echo "  uv run --with notebook jupyter notebook notebooks/"
