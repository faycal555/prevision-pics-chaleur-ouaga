# Optionnel (jalon J7). Construire : docker build -t pics-chaleur .   Lancer : docker run -p 8000:8000 pics-chaleur
# Non testé dans l'environnement de rédaction (pas de Docker) : à vérifier sur l'ordinateur de l'équipe.
FROM python:3.14-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY models ./models
COPY data/processed ./data/processed
EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
