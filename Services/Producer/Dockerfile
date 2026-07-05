FROM python:3.10-slim

# Variables injectées par HuggingFace Spaces (Variables / Secrets)
ENV KAFKA_BOOTSTRAP_SERVERS=""
ENV KAFKA_TOPIC=""
ENV API_URL=""
ENV POLL_INTERVAL_SECONDS=5

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Dépendances système nécessaires (Kafka client / compilation / SSL)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    librdkafka-dev \
    build-essential \
    libsasl2-dev \
    libsasl2-modules \
    openssl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Dépendances Python
COPY requirements.txt .
RUN pip install --no-cache-dir --timeout 300 -r requirements.txt

# Code source
COPY . .

# HF Spaces attend souvent un port (même si non utilisé)
EXPOSE 7860

# Lancement du producer
CMD ["python", "-u", "producer.py"]