FROM node:22-alpine AS frontend-build
WORKDIR /frontend
COPY square-one-deals/package*.json ./
RUN npm ci
COPY square-one-deals/ ./
RUN npm run build

FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 DATABASE_PATH=/data/demo_interactions.db
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt && pip install --no-cache-dir torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
COPY api.py production.py recommend.py train_history_recommender.py users.csv stores.csv promotions_with_categories.csv interactions.csv ./
COPY prepared_data/feature_mappings.json prepared_data/feature_mappings.json
COPY model_artifacts/history_recommender.pt model_artifacts/history_recommender.pt
COPY --from=frontend-build /frontend/dist /app/frontend_dist
RUN mkdir -p /data
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["python", "-m", "uvicorn", "production:app", "--host", "0.0.0.0", "--port", "8000"]
