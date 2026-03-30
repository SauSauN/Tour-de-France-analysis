# scripts/entrypoint.sh
#!/bin/bash
set -e

echo "=========================================="
echo "Analyse des vainqueurs du Tour de France"
echo "=========================================="
echo "Date: $(date)"
echo "Répertoire: $(pwd)"
echo ""

# Vérifier que les données existent
if [ ! -d "data" ] || [ -z "$(ls -A data)" ]; then
    echo "ERREUR: Le dossier 'data' est vide ou n'existe pas."
    echo "Veuillez placer les fichiers CSV dans le dossier data/"
    exit 1
fi

# Créer les dossiers de résultats s'ils n'existent pas
mkdir -p results/random_forest results/xgboost results/catboost

# Afficher les fichiers de données disponibles
echo "Fichiers de données disponibles:"
ls -la data/
echo ""

# Exécuter la commande passée en argument
echo "Exécution: $@"
echo ""
exec "$@"