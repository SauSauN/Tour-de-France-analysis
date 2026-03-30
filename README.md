# Étude longitudinale et modélisation prédictive des caractéristiques physiologiques et sportives des vainqueurs du Tour de France de 1903 à 2023

Ce projet propose une analyse complète des données historiques des vainqueurs du Tour de France à l'aide de trois algorithmes de machine learning. Chaque algorithme a été choisi pour répondre à un objectif spécifique :

- **Random Forest** : utilisé pour comprendre le profil type du vainqueur et mesurer l'importance relative des caractéristiques physiques (poids, taille, BMI, âge) et des performances antérieures. Grâce à son interprétabilité, il permet d'identifier les facteurs les plus déterminants dans la victoire.

- **XGBoost** : employé pour les prédictions les plus précises, notamment pour classifier le type de coureur (grimpeur, rouleur, sprinteur) et estimer l'âge probable du vainqueur. Sa puissance de calcul et sa robustesse en font l'algorithme le plus performant pour ces tâches prédictives.

- **CatBoost** : spécialement conçu pour analyser l'influence des variables catégorielles, il mesure l'impact de la nationalité et de l'équipe sur les victoires, et identifie les pays et équipes les plus dominants dans l'histoire de la compétition.

Le dépôt contient l'intégralité du code source, un pipeline de prétraitement des données, une configuration Docker pour une exécution reproductible, ainsi qu'un notebook d'analyse exploratoire. Les résultats générés incluent des graphiques, des modèles sauvegardés et un résumé statistique, offrant une vision approfondie de plus d'un siècle d'histoire du cyclisme professionnel.