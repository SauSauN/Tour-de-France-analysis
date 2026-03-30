# docker/Dockerfile
FROM python:3.9-slim

# Éviter les interactions pendant l'installation
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Installer les dépendances système
RUN apt-get update && apt-get install -y \
    build-essential \
    libgomp1 \
    libatlas-base-dev \
    libopenblas-dev \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Créer un utilisateur non-root
RUN useradd -m -u 1000 analyst && \
    mkdir -p /app && \
    chown -R analyst:analyst /app

# Définir le répertoire de travail
WORKDIR /app

# Copier les fichiers de dépendances
COPY --chown=analyst:analyst requirements.txt .

# Installer les dépendances Python
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copier le code source
COPY --chown=analyst:analyst src/ ./src/
COPY --chown=analyst:analyst main.py .
COPY --chown=analyst:analyst config/ ./config/
COPY --chown=analyst:analyst scripts/ ./scripts/

# Rendre les scripts exécutables
RUN chmod +x scripts/*.sh

# Créer les dossiers pour les résultats
RUN mkdir -p results/random_forest results/xgboost results/catboost && \
    chown -R analyst:analyst results

# Basculer vers l'utilisateur non-root
USER analyst

# Point d'entrée
ENTRYPOINT ["/app/scripts/entrypoint.sh"]

# Commande par défaut
CMD ["python", "main.py"]