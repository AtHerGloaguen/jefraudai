# --- Stage 1 : build du wheel ---
FROM python:3.11-slim AS builder

WORKDIR /build

RUN pip install --no-cache-dir build

COPY pyproject.toml README.md ./
COPY src ./src

RUN python -m build --wheel --outdir dist

# --- Stage 2 : image finale Jupyter ---
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    gcc g++ git curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /build/dist/fraud_detection-0.1.0-py3-none-any.whl ./

RUN pip install --upgrade pip && \
    pip install --timeout 300 --no-cache-dir \
      jupyterlab \
      ipywidgets \
      autogluon.tabular \
      autogluon.common \
      mlflow \
      scikit-learn \
      pandas \
      numpy \
      "PyYAML>=6.0" \
      python-dotenv \
      psycopg2-binary \
      torch

RUN pip install --no-cache-dir --timeout 300 fraud_detection-0.1.0-py3-none-any.whl

EXPOSE 8888

CMD jupyter lab \
    --ip=0.0.0.0 \
    --port=8888 \
    --no-browser \
    --allow-root \
    --ServerApp.token='' \
    --ServerApp.password='' \
    --notebook-dir=/app
