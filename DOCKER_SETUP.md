# Docker Setup

The Retail Promotion Recommender application is packaged into a single Docker container containing the React frontend, FastAPI backend, PyTorch recommendation model, and SQLite database integration.

## 1. Build the Docker Image

Open Docker Desktop and run the following command from the project root:

```powershell
docker build -t square-one-deals:adaptive .
```

## 2. Run the Container

```powershell
docker run -d --name square-one-adaptive -p 8083:8000 -v square-one-adaptive-data:/data square-one-deals:adaptive
```

## 3. Access the Application

- Web Application: http://localhost:8083
- API Documentation: http://localhost:8083/docs
- Health Check: http://localhost:8083/health

## 4. Container Management

Start an existing container:

```powershell
docker start square-one-adaptive
```

Stop the container:

```powershell
docker stop square-one-adaptive
```

View container logs:

```powershell
docker logs -f square-one-adaptive
```

## 5. Rebuild After Code Changes

```powershell
docker stop square-one-adaptive
docker rm square-one-adaptive
docker build -t square-one-deals:adaptive .
docker run -d --name square-one-adaptive -p 8083:8000 -v square-one-adaptive-data:/data square-one-deals:adaptive
```

## 6. Data Persistence

The named Docker volume preserves SQLite interaction records and simulated purchase history across container restarts and replacements.

Demonstration activity can be cleared through the Reset Demo functionality on the application's profile page without modifying the historical datasets or trained model.

## 7. Container Architecture

The Dockerfile uses a multi-stage build to compile the React frontend and package it alongside the FastAPI backend. Both components are served within a single container, eliminating the need for Docker Compose or Nginx.

The application is configured for local deployment. Cloud deployment to Microsoft Azure remains a future enhancement.