# scripts/run_analysis.sh
#!/bin/bash

# Couleurs pour les messages
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}==========================================${NC}"
echo -e "${GREEN}Script de lancement de l'analyse${NC}"
echo -e "${GREEN}==========================================${NC}"

# Vérifier que Docker est installé
if ! command -v docker &> /dev/null; then
    echo -e "${RED}Docker n'est pas installé. Veuillez l'installer d'abord.${NC}"
    exit 1
fi

if ! command -v docker-compose &> /dev/null; then
    echo -e "${RED}Docker Compose n'est pas installé. Veuillez l'installer d'abord.${NC}"
    exit 1
fi

# Vérifier que les données existent
if [ ! -d "data" ] || [ -z "$(ls -A data 2>/dev/null)" ]; then
    echo -e "${YELLOW}Attention: Le dossier 'data' est vide.${NC}"
    echo "Veuillez placer les fichiers CSV suivants dans le dossier data/:"
    echo "  - Tour_Winners_data_1.csv"
    echo "  - Tour_Winners_data_2.csv"
    echo "  - Tour_Winners_data_3.csv"
    
    read -p "Continuer quand même ? (o/N) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Oo]$ ]]; then
        exit 1
    fi
fi

# Menu des options
echo ""
echo "Choisissez une option:"
echo "1) Exécuter l'analyse complète"
echo "2) Lancer Jupyter Notebook"
echo "3) Construire l'image Docker uniquement"
echo "4) Shell dans le conteneur"
echo "5) Nettoyer les conteneurs"
echo "q) Quitter"
echo ""

read -p "Votre choix: " -n 1 -r
echo ""

case $REPLY in
    1)
        echo -e "${GREEN}Exécution de l'analyse complète...${NC}"
        cd docker
        docker-compose up --build tour-analysis
        cd ..
        ;;
    2)
        echo -e "${GREEN}Lancement de Jupyter Notebook...${NC}"
        cd docker
        docker-compose up --build jupyter
        cd ..
        ;;
    3)
        echo -e "${GREEN}Construction de l'image Docker...${NC}"
        cd docker
        docker-compose build
        cd ..
        ;;
    4)
        echo -e "${GREEN}Lancement d'un shell dans le conteneur...${NC}"
        cd docker
        docker-compose run --rm tour-analysis /bin/bash
        cd ..
        ;;
    5)
        echo -e "${YELLOW}Nettoyage des conteneurs...${NC}"
        cd docker
        docker-compose down
        docker system prune -f
        cd ..
        ;;
    q|Q)
        echo "Au revoir!"
        exit 0
        ;;
    *)
        echo -e "${RED}Option invalide${NC}"
        exit 1
        ;;
esac

echo -e "${GREEN}Terminé!${NC}"