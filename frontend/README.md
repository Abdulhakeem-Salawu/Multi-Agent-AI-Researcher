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

The backend currently executes a research request synchronously and returns the completed report. The loading state is therefore request-level, not a live stream of LangGraph node progress. Run history, streaming updates, authentication, and user feedback are future milestones.

The frontend only talks to the FastAPI service. Keep Tavily, model-provider, Modal, and Langfuse credentials on the backend; never expose them through `VITE_*` variables.
