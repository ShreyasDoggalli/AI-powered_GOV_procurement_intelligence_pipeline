# 🐳 Docker Guide

## The Core Problem Docker Solves

> "It works on my machine" → Docker guarantees it works on **every** machine.

Your pipeline depends on Python 3.11, pandas, SQLAlchemy, psycopg2, PostgreSQL, etc. Docker packages everything into a single portable unit — no local setup needed.

---

## Key Concepts

### 1. 🖼️ Docker Image — *The Blueprint*

A **read-only template** containing your app, dependencies, and OS libraries.

```
┌─────────────────────────────────────┐
│         Docker Image                │
│  ┌───────────────────────────────┐  │
│  │ Layer 4: Your Python code     │  │  ← COPY . /app
│  ├───────────────────────────────┤  │
│  │ Layer 3: pip install pandas…  │  │  ← RUN pip install
│  ├───────────────────────────────┤  │
│  │ Layer 2: Python 3.11          │  │  ← FROM python:3.11
│  ├───────────────────────────────┤  │
│  │ Layer 1: Debian Linux         │  │  ← base OS
│  └───────────────────────────────┘  │
└─────────────────────────────────────┘
```

Images are built in **layers**. Each Dockerfile instruction creates a layer. Layers are cached — change only your code (Layer 4) and Docker reuses Layers 1-3.

**In this project:** The image contains Python 3.11 + all `requirements.txt` packages + pipeline code.

---

### 2. 📦 Container — *A Running Instance*

A container is a **live, running instance** of an image.

```
     Image (blueprint)
          │
    ┌─────┼─────┐
    ▼     ▼     ▼
  Container  Container  Container
  (running)  (running)  (stopped)
```

- **Isolated** — own filesystem, network, processes
- **Ephemeral** — can be destroyed and recreated from the image
- **Communicable** — containers talk to each other over Docker networks

**In this project:** 2 containers — `pipeline` (Python ETL) and `postgres` (PostgreSQL database).

---

### 3. 📝 Dockerfile — *The Recipe File*

Instructions to **build** an image:

```dockerfile
FROM python:3.11-slim          # Base image
WORKDIR /app                   # Working directory
COPY requirements.txt .        # Copy deps first (caching!)
RUN pip install -r requirements.txt  # Install deps
COPY . .                       # Copy code
CMD ["python", "main.py"]      # Default command
```

> **💡 Tip:** Copy `requirements.txt` separately so the `pip install` layer is cached independently of code changes.

---

### 4. 💾 Volumes — *Persistent Storage*

Containers are ephemeral — volumes persist data **outside** the container.

```
┌──────────────┐     ┌──────────────────┐
│  PostgreSQL  │────▶│  Docker Volume    │
│  Container   │     │  (pgdata)        │
│  (ephemeral) │     │  (PERMANENT)     │
└──────────────┘     └──────────────────┘
```

**In this project:** PostgreSQL data stored in `pgdata` volume — survives container restarts.

---

### 5. 🌐 Networks — *Container Communication*

Docker networks let containers talk by **service name**:

```
┌─ Docker Network ─────────────────────────────┐
│  ┌──────────┐          ┌──────────────────┐   │
│  │ pipeline │──────────│    postgres      │   │
│  │          │ DB_HOST= │                  │   │
│  │          │"postgres"│                  │   │
│  └──────────┘          └──────────────────┘   │
└───────────────────────────────────────────────┘
```

Instead of `DB_HOST=localhost`, the pipeline uses `DB_HOST=postgres` (the service name).

---

### 6. 🎼 Docker Compose — *The Orchestrator*

Manages **multi-container** apps with a single YAML file:

```yaml
services:
  postgres:
    image: postgres:15
  pipeline:
    build: .
    depends_on:
      - postgres
```

---

## Quick Reference

| Concept | Analogy | In This Project |
|---|---|---|
| **Image** | Recipe | Python 3.11 + code + packages |
| **Container** | Cooked dish | `pipeline` and `postgres` |
| **Dockerfile** | Recipe steps | How to build the pipeline image |
| **Volume** | External drive | PostgreSQL data persists |
| **Network** | Private LAN | pipeline↔postgres by name |
| **Compose** | Kitchen manager | One command starts everything |

---

## Commands for This Project

```bash
# Start everything
docker compose up -d

# Watch pipeline logs
docker compose logs -f pipeline

# Run a specific step
docker compose run pipeline python main.py --step ingest

# Run tests
docker compose run pipeline pytest tests/ -v

# Open SQL shell
docker exec procurement_db psql -U postgres -d procurement_db

# Stop everything
docker compose down
```
