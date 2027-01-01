FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Install dependencies first for better Docker layer caching
COPY pyproject.toml ./
RUN uv sync --no-dev --no-install-project --no-cache \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    --index-strategy unsafe-best-match

# Copy application source
COPY src/ ./src/

EXPOSE 8000

CMD ["uv", "run", "--no-sync", "uvicorn", "src.inference.api:app", "--host", "0.0.0.0", "--port", "8000"]
