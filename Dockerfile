# ---- Base image ----
FROM python:3.12-slim-bookworm

# ---- Install system dependencies ----
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates && \
    rm -rf /var/lib/apt/lists/*

# ---- Install uv ----
ADD https://astral.sh/uv/install.sh /uv-installer.sh
RUN sh /uv-installer.sh && rm /uv-installer.sh
ENV PATH="/root/.local/bin/:$PATH"

# ---- Set working directory ----
WORKDIR /code

# ---- Copy dependency files first (for cache) ----
COPY pyproject.toml uv.lock /code/

# ---- Install dependencies ----
RUN uv sync --frozen

# ---- Copy full project files ----
# Includes app/, helper_lib/, saved_models/, notebook, etc.
COPY . /code

# ---- Expose FastAPI port ----
EXPOSE 8000

# ---- Run FastAPI app ----
# Use uv to ensure env consistency; app runs on port 8000
CMD ["uv", "run", "fastapi", "run", "app/main.py", "--host", "0.0.0.0", "--port", "8000"]

