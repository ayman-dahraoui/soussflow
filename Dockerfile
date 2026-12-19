# Image de base : Python 3.13 allege
FROM python:3.13-slim

WORKDIR /app

# 1) Les bibliotheques d'abord : cette couche est reutilisee tant que le fichier ne change pas
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# 2) Le code de l'API, les parametres et le modele exporte
COPY params.yaml .
COPY src/features.py src/api.py ./src/
COPY models/current ./models/current
COPY app/demo ./app/demo

# 3) Ne pas tourner en administrateur dans le conteneur
RUN useradd --create-home appuser
USER appuser

ENV MODEL_DIR=/app/models/current
EXPOSE 8000

CMD ["python", "-m", "uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
