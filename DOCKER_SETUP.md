# Single-container setup

Open Docker Desktop and a PowerShell terminal in this project root.

```powershell
docker build -t square-one-deals:local .
docker run -d --name square-one-deals -p 127.0.0.1:8080:8000 -v square-one-data:/data square-one-deals:local
```

Open http://localhost:8080 (UI), http://localhost:8080/docs (API docs), or http://localhost:8080/health (health). React is compiled during the image build; FastAPI serves its static files and API from one process. Node is not included in the final image. The named volume starts with a fresh SQLite database and persists interactions across container replacements. No Compose or Nginx is needed.

```powershell
docker logs -f square-one-deals
docker stop square-one-deals
docker start square-one-deals
```

To rebuild, stop and remove the old container, rebuild the image, and repeat the run command. Do not delete the named volume if you want to keep interactions. Test the For You page, view/save/simulated purchase, refresh and restart persistence. Docker build and browser testing must be verified locally before reporting success. Azure deployment is not included.
