FROM python:3.12-slim

WORKDIR /app

# Index pip modifiable (utile si PyPI en HTTPS est bloqué)
ARG PIP_INDEX_URL=https://pypi.org/simple
ARG PIP_TRUSTED_HOST=pypi.org
ENV PIP_DEFAULT_TIMEOUT=100 PYTHONUNBUFFERED=1

# Dépendances nécessaires à l'API uniquement
COPY requirements-api.txt .
RUN pip install --no-cache-dir --index-url ${PIP_INDEX_URL} \
    --trusted-host ${PIP_TRUSTED_HOST} -r requirements-api.txt

# Code de l'API et modèle entraîné
COPY app.py model_pipeline.py classifier.joblib ./

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
