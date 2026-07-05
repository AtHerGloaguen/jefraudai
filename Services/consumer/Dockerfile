FROM python:3.11-slim

# Variables injectées par HuggingFace Spaces (Secrets / Variables)
ENV KAFKA_BOOTSTRAP_SERVERS=""
ENV KAFKA_TOPIC_IN=""
ENV SMTP_USER=""
ENV ALERT_TO=""

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Dépendances système
RUN apt-get update && apt-get install -y \
    gcc \
    librdkafka-dev \
    && rm -rf /var/lib/apt/lists/*

# Dossier de travail
COPY . /app
WORKDIR /app

# Installer les dépendances Python
COPY requirements.txt requirements-internal.txt  
RUN pip install --no-cache-dir --timeout 300 -r requirements.txt
RUN pip install --no-cache-dir --timeout 300 -r requirements-internal.txt

# HF Spaces attend souvent un port (même si non utilisé)
EXPOSE 7860

CMD ["python", "-u", "consumer.py"]