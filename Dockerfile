# Pharmacast — portable image (Hugging Face Spaces, Fly, Render, a VPS…). CPU only.
FROM python:3.15-slim
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /uvx /bin/
# git: timestral is installed from its GitHub repo
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

# HF Spaces runs as uid 1000; keep everything under a writable home.
RUN useradd -m -u 1000 app
USER app
ENV HOME=/home/app HF_HOME=/home/app/.cache/huggingface \
    UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PATH=/home/app/app/.venv/bin:$PATH
WORKDIR /home/app/app

# deps first (cached layer), then code
COPY --chown=app pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY --chown=app src ./src
COPY --chown=app .streamlit ./.streamlit
RUN uv sync --frozen --no-dev

# bake Timestral weights into the image → no 800 MB download on cold start
ARG TIMESTRAL_MODEL=mistralai/Timestral-209M
ENV TIMESTRAL_MODEL=$TIMESTRAL_MODEL
RUN python -c "from timestral import TimestralForecaster as T; T.from_pretrained('$TIMESTRAL_MODEL')"

EXPOSE 8501
# secrets (MISTRAL_API_KEY, CLICKHOUSE_*, LANGFUSE_*, APP_PASSWORD) come from the host's env/secrets
CMD ["streamlit", "run", "src/ahead_of_time/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
