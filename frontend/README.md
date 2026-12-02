# Vue research workspace

Vue 3 + TypeScript + Vite frontend for the Multi-Agent AI Researcher API.

## Requirements

- Node.js 22.12 or newer (Vite 8 requirement)
- npm
- The FastAPI backend running locally or at a configured API URL

## Run locally

From the repository root:

```bash
cd frontend
cp .env.example .env.local
npm install
npm run dev
```

Open http://localhost:5173. The development app expects the backend at http://localhost:8000 unless `VITE_API_BASE_URL` is changed in `.env.local`.

Start the API in another terminal from the repository root:

```bash
pip install -e '.[dev,observability]'
cp .env.example .env
# Configure TAVILY_API_KEY and your model endpoint in .env
uvicorn research_agent.api:app --reload --port 8000
```

The backend defaults `FRONTEND_ORIGINS` to `http://localhost:5173,http://127.0.0.1:5173`. For deployment, set it to the exact comma-separated frontend origins. Do not use a wildcard when serving a real frontend.

## Scripts

- `npm run dev`: start Vite on port 5173
- `npm run type-check`: run Vue/TypeScript static checks
- `npm run build`: type-check and build production assets
- `npm run preview`: preview the production build

## Current UI scope

- API health indicator
- Research question submission through `POST /research`
- Research summary and source list
- Claim verification statuses and evidence snippets
- Report reviewer assessment and caveats
- Run ID display for completed reports

The backend currently executes a research request synchronously and returns the completed report. The loading state is therefore request-level, not a live stream of LangGraph node progress. Run history, streaming updates, and user feedback are future milestones. Google sign-in uses Google Identity Services; set `VITE_GOOGLE_OAUTH_CLIENT_ID` when configuring deployment.

The frontend only talks to the FastAPI service. Keep Tavily, model-provider, Modal, and Langfuse credentials on the backend; never expose them through `VITE_*` variables.


## Deploy to Netlify

The repository root contains a `netlify.toml` with the exact Vite build settings. When importing the GitHub repository into Netlify, choose **Configure manually** rather than asking a setup agent to modify the repository.

The frontend is in a monorepo subdirectory, so the Netlify configuration sets:

- Base directory: `frontend`
- Build command: `npm run build`
- Publish directory: `dist` (relative to `frontend`)
- Node.js: `22.12.0`
- SPA fallback: serve `index.html` for client-side routes

The pull request that contains the frontend is still on `feature/langgraph-foundation`; it is not merged into `main`. During initial Netlify setup, select `feature/langgraph-foundation` as the production branch so Netlify builds the committed frontend. You can switch the production branch to `main` after the PR is merged.

Do not set a made-up API URL or put credentials in Netlify. A production build without `VITE_API_BASE_URL` renders the frontend and reports that the backend is not connected. Set `VITE_API_BASE_URL` only when the secure GCP API access endpoint is ready. The current GCP Cloud Run backend is private and must not be called directly from browser code without an authenticated gateway.

## Google OAuth deployment variables

Set `VITE_GOOGLE_OAUTH_CLIENT_ID` in the Netlify site's production, deploy-preview and branch-deploy build contexts. It is the public OAuth Web client ID used by Google Identity Services. After changing it, trigger a new deploy because environment-variable changes are only applied to subsequent builds. Set `VITE_API_BASE_URL` only after the GCP API URL has been deployed and verified.
