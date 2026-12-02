# Cloud Run deployment

The API is deployed as a private Cloud Run service in `us-central1`, colocated with the existing Firestore database. It uses the existing default Firestore database and its Standard free quota; it does not create Cloud SQL.

## Runtime

- Service: `multi-agent-ai-researcher-api`
- Runtime service account: `research-api-runtime@pioneering-axe-233302.iam.gserviceaccount.com`
- Storage: Firestore (`RESEARCH_STORAGE_BACKEND=firestore`)
- Compute: 1 vCPU / 1 GiB, min instances 0, max instances 3
- Request timeout: 900 seconds
- Authentication: Cloud Run accepts HTTP with application-level Google ID-token authentication on research routes; health remains public.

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

The GCP execution connection does not permit creating service accounts through its command runner. The WIF pool/provider are already created. From the repository root in Google Cloud Shell, run the bootstrap script once:

```bash
bash deployment/bootstrap_gcp_iam.sh
```

It creates the dedicated deployer and runtime service accounts, grants least-purpose deployment/runtime roles, and binds the deployer to the branch-restricted GitHub Workload Identity provider. It does not create a database, VM, or Cloud Run service.

## One-time Modal-to-GCP connection

The Modal research service is deployed at:

`https://hakeemsalawu3--multi-agent-ai-researcher-research-api.us-east.modal.run`

The **Deploy GCP research API** workflow creates a dedicated Modal proxy token on the first run using the existing GitHub Actions `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET` credentials, stores the proxy token in GCP Secret Manager, grants the runtime service account access, and deploys the private Cloud Run API. It reuses the Secret Manager token on later runs. Do not print or commit the generated token.

After running the IAM bootstrap script, open GitHub Actions and manually run **Deploy GCP research API**. The resulting Cloud Run service is HTTP-accessible at the platform level, but research endpoints require valid Google OAuth ID tokens. Health remains public. Configure budget alerts and consider abuse/rate limits before public launch.

If the Modal app or function is renamed, update `MODAL_RESEARCH_URL` in `.github/workflows/deploy-gcp-api.yml` before deploying.
