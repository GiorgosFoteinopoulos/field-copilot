# syntax=docker/dockerfile:1

# ---------- Stage 1: build the virtual environment ----------
FROM python:3.13-slim-trixie AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /bin/uv

ENV UV_PYTHON_DOWNLOADS=0 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

# The dependencies first: this layer is reused until uv.lock or pyproject.toml change.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-install-project --no-editable --no-dev

# Then our own code, installed as a normal package (not editable).
COPY . /app
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-editable --no-dev

# ---------- Stage 2: the image that runs ----------
FROM python:3.13-slim-trixie

RUN useradd --create-home app

COPY --from=builder /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH"

USER app

# Download the embedding model now, so a new container does not have to.
RUN python -c "from field_copilot.embeddings import LocalEmbeddings; LocalEmbeddings()"

# Which commit this image was built from: the release of its traces in Langfuse.
# Near the end, because every new commit rebuilds all the steps below it.
ARG GIT_COMMIT=""
ENV GIT_COMMIT=$GIT_COMMIT

EXPOSE 8000
CMD ["uvicorn", "field_copilot.api:app", "--host", "0.0.0.0", "--port", "8000"]