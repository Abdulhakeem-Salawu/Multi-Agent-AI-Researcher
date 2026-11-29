#!/usr/bin/env bash
set -euo pipefail

PROJECT_ID="pioneering-axe-233302"
PROJECT_NUMBER="676702284459"
DEPLOY_SA="research-api-deployer@pioneering-axe-233302.iam.gserviceaccount.com"
BUILD_SA="676702284459-compute@developer.gserviceaccount.com"
RUNTIME_SA="research-api-runtime@pioneering-axe-233302.iam.gserviceaccount.com"
WIF_MEMBER="principalSet://iam.googleapis.com/projects/676702284459/locations/global/workloadIdentityPools/github-actions/attribute.repository/Abdulhakeem-Salawu/Multi-Agent-AI-Researcher"

ensure_service_account() {
  local account="$1"
  local display_name="$2"
  if ! gcloud iam service-accounts describe "$account" --project="$PROJECT_ID" >/dev/null 2>&1; then
    gcloud iam service-accounts create "${account%@*}" \
      --display-name="$display_name" \
      --project="$PROJECT_ID"
  fi
}

ensure_service_account "$DEPLOY_SA" "GitHub Actions deployer for Multi-Agent AI Researcher"
ensure_service_account "$RUNTIME_SA" "Multi-Agent AI Researcher Cloud Run runtime"

for role in \
  roles/run.admin \
  roles/run.sourceDeveloper \
  roles/cloudbuild.builds.editor \
  roles/artifactregistry.writer \
  roles/serviceusage.serviceUsageConsumer \
  roles/secretmanager.admin; do
  gcloud projects add-iam-policy-binding "$PROJECT_ID" \
    --member="serviceAccount:$DEPLOY_SA" \
    --role="$role" \
    --condition=None \
    --quiet
done

gcloud iam service-accounts add-iam-policy-binding "$RUNTIME_SA" \
  --project="$PROJECT_ID" \
  --member="serviceAccount:$DEPLOY_SA" \
  --role=roles/iam.serviceAccountUser \
  --quiet

# Cloud Run source deployments use the project's Compute Engine default
# service account as the Cloud Build identity unless explicitly configured.
gcloud projects add-iam-policy-binding "$PROJECT_ID" \\
  --member="serviceAccount:$BUILD_SA" \\
  --role=roles/run.builder \\
  --condition=None \\
  --quiet

for role in roles/datastore.user roles/logging.logWriter roles/monitoring.metricWriter; do
  gcloud projects add-iam-policy-binding "$PROJECT_ID" \
    --member="serviceAccount:$RUNTIME_SA" \
    --role="$role" \
    --condition=None \
    --quiet
done

gcloud iam service-accounts add-iam-policy-binding "$DEPLOY_SA" \
  --project="$PROJECT_ID" \
  --member="$WIF_MEMBER" \
  --role=roles/iam.workloadIdentityUser \
  --quiet

echo "Created/verified dedicated service accounts and IAM bindings."
echo "WIF provider: projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/github-actions/providers/github-provider"
