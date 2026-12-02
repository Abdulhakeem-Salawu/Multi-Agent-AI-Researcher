# Researcher — Frontend

This branch contains only the Vue/Vite frontend for the Multi-Agent AI Researcher application.

## Build

```bash
cd frontend
npm install
npm run build
```

## Deployment

Netlify builds from the `frontend/` directory using the repository-root `netlify.toml`.

Backend services, Python tests, Modal workers and Google Cloud deployment workflows are maintained on the backend branch and are not part of this branch.
