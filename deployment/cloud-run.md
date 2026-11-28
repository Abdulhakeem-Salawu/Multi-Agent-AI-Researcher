# Cloud Run deployment

The API is deployed as a private Cloud Run service in `us-central1`, colocated with the existing Firestore database. It uses the existing default Firestore database and its Standard free quota; it does not create Cloud SQL.

## Runtime

- Service: `multi-agent-ai-researcher-api`
- Runtime service account: `research-api-runtime@pioneering-axe-233302.iam.gserviceaccount.com`
- Storage: Firestore (`RESEARCH_STORAGE_BACKEND=firestore`)
- Compute: 1 vCPU / 1 GiB, min instances 0, max instances 3
- Request timeout: 900 seconds
- Authentication: Cloud Run IAM required (private). Do not enable unauthenticated access until a user-authentication/rate-limiting layer is in place.

## Deploy

The GitHub Actions workflow `.github/workflows/deploy-gcp-api.yml` uses Workload Identity Federation; no long-lived service-account JSON key is needed. It expects the GCP Workload Identity pool/provider and deployer/runtime service accounts named in the workflow to exist, with permissions granted as described in the operations runbook.

Before deploying the Modal-backed API, create Secret Manager secrets `modal-proxy-token-id` and `modal-proxy-token-secret` and configure Cloud Run with `MODAL_RESEARCH_URL`, `MODAL_PROXY_TOKEN_ID`, and `MODAL_PROXY_TOKEN_SECRET` secret references. The first deployment can be used to build the service image, but research requests will return a configuration error until the Modal URL and proxy credentials are set.

## Cost controls

- Cloud Run scales to zero and has a maximum of three instances.
- Firestore uses the existing `(default)` database in `us-central1`; do not create another database.
- The workflow intentionally does not enable Cloud SQL, Firestore backups, point-in-time recovery, TTL deletes, or minimum Cloud Run instances.
- Free-tier quotas are not a hard spending cap on a billing-enabled project. Configure a Cloud Billing budget and usage alerts.


## One-time IAM bootstrap

The GitHub Actions Workload Identity pool and provider have already been created in project `pioneering-axe-233302`:

- Pool: `github-actions`
- Provider: `github-provider`
- Provider is restricted to repository `Abdulhakeem-Salawu/Multi-Agent-AI-Researcher` and branch `feature/langgraph-foundation`.
- Provider resource: `projects/676702284459/locations/global/workloadIdentityPools/github-actions/providers/github-provider`

The GCP execution connection does not permit creating service accounts through its command runner, so create these two dedicated accounts once in Cloud Shell (or the IAM console):

```bash
gcloud iam service-accounts create research-api-deployer \
  --display-name="GitHub Actions deployer for Multi-Agent AI Researcher" \
  --project=pioneering-axe-233302

gcloud iam service-accounts create research-api-runtime \
  --display-name="Multi-Agent AI Researcher Cloud Run runtime" \
  --project=pioneering-axe-233302
```

Grant the deployer the required build/deploy/secret-management roles:

```bash
for role in roles/run.admin roles/cloudbuild.builds.editor roles/artifactregistry.writer roles/serviceusage.serviceUsageConsumer roles/secretmanager.admin; do
  gcloud projects add-iam-policy-binding pioneering-axe-233302 \
    --member="serviceAccount:research-api-deployer@pioneering-axe-233302.iam.gserviceaccount.com" \
    --role="$role"
done

gcloud iam service-accounts add-iam-policy-binding \
  research-api-runtime@pioneering-axe-233302.iam.gserviceaccount.com \
  --project=pioneering-axe-233302 \
  --member="serviceAccount:research-api-deployer@pioneering-axe-233302.iam.gserviceaccount.com" \
  --role=roles/iam.serviceAccountUser
```

Grant the runtime service account only the required runtime permissions:

```bash
for role in roles/datastore.user roles/logging.logWriter roles/monitoring.metricWriter; do
  gcloud projects add-iam-policy-binding pioneering-axe-233302 \
    --member="serviceAccount:research-api-runtime@pioneering-axe-233302.iam.gserviceaccount.com" \
    --role="$role"
done
```

Allow only this repository to impersonate the deployer identity:

```bash
gcloud iam service-accounts add-iam-policy-binding \
  research-api-deployer@pioneering-axe-233302.iam.gserviceaccount.com \
  --project=pioneering-axe-233302 \
  --member="principalSet://iam.googleapis.com/projects/676702284459/locations/global/workloadIdentityPools/github-actions/attribute.repository/Abdulhakeem-Salawu/Multi-Agent-AI-Researcher" \
  --role=roles/iam.workloadIdentityUser
```

## One-time Modal-to-GCP connection

After the Modal deployment workflow succeeds, create a dedicated Modal proxy token (not a Modal API token):

```bash
modal workspace proxy-tokens create --name gcp-multi-agent-researcher --json
```

Copy its proxy-token ID and secret into GitHub repository Actions secrets:

- `MODAL_PROXY_TOKEN_ID`
- `MODAL_PROXY_TOKEN_SECRET`

Set the repository Actions variable `MODAL_RESEARCH_URL` to the Modal `research_api` URL printed by the Modal deployment.

Then run the GitHub Actions workflow **Deploy GCP research API** manually. It writes the proxy credentials into GCP Secret Manager and deploys the private Cloud Run service. Do not share the proxy-token secret in chat or commit it to the repository.
