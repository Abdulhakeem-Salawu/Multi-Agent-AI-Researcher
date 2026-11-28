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
