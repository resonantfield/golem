# ---- Builder ----
FROM python:3.13-slim AS builder

RUN pip install --no-cache-dir uv
ENV UV_PYTHON_DOWNLOADS=0 \
    UV_COMPILE_BYTECODE=1

WORKDIR /app

# Copy only what the build needs, never the whole context, so secrets can't leak in.
COPY pyproject.toml uv.lock README.md ./
COPY src/ ./src/

# Version is passed in explicitly; hatch-vcs uses it instead of reading git,
# so .git is never part of the build.
ARG VERSION
ENV SETUPTOOLS_SCM_PRETEND_VERSION=${VERSION}
RUN uv sync --frozen --no-dev --no-editable

# ---- Runtime ----
FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1
RUN useradd --create-home golem
WORKDIR /app
COPY --from=builder --chown=golem:golem /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH"
USER golem

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8100/health', timeout=3)"]

EXPOSE 8100
CMD ["uvicorn", "golem.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8100"]