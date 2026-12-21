FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1

WORKDIR /app

# Installation de uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Installation déterministe des dépendances sans les outils de dev/test
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

# Copie du code applicatif, du modèle ML et du dataset de référence
COPY app ./app
COPY models_ml ./models_ml
COPY scripts ./scripts
COPY data/Z_final.csv ./data/Z_final.csv

EXPOSE 8000

# Crée les tables PostgreSQL, importe les collaborateurs (si vide) et lance l'API
CMD ["sh", "-c", "uv run python scripts/init_db.py && uv run uvicorn app.main:app --host 0.0.0.0 --port 8000"]