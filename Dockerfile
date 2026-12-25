FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=4 \
    VECLIB_MAXIMUM_THREADS=4 \
    UV_SYSTEM_PYTHON=1

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml README.md LICENSE .python-version ./
COPY src ./src
COPY scripts ./scripts

RUN uv sync --frozen --no-dev || uv pip install --no-cache .

ENTRYPOINT ["llm-kv"]
CMD ["demo"]
