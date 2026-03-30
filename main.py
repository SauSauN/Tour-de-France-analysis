# main.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from src.data_preprocessing import TourDataPreprocessor
from src.random_forest_analysis import RandomForestAnalyzer
from src.xgboost_analysis import XGBoostAnalyzer
from src.catboost_analysis import CatBoostAnalyzer
import warnings
warnings.filterwarnings('ignore')

# Configuration
plt.style.use('ggplot')
sns.set_palette("husl")

def main():
    print("="*80)
    print("ANALYSE DES VAINQUEURS DU TOUR DE FRANCE")
    print("="*80)
    
    # Préparation des données
    print("\n[1] CHARGEMENT ET PRÉPARATION DES DONNÉES")
    preprocessor = TourDataPreprocessor()
    
    # Charger les données
    preprocessor.load_data(
        'data/Tour_Winners_data_1.csv',
        'data/Tour_Winners_data_2.csv',
        'data/Tour_Winners_data_3.csv'
    )
    
    # Fusionner et nettoyer
    preprocessor.merge_data()
    preprocessor.clean_data()
    preprocessor.handle_missing_values()
    
    df = preprocessor.df_merged
    
    print(f"\nDimensions finales: {df.shape}")
    print(f"Colonnes: {df.columns.tolist()}")
    print(f"\nAnnées couvertes: {df['Year'].min()} - {df['Year'].max()}")
    
    # Préparation des features pour le ML
    print("\n[2] PRÉPARATION DES FEATURES POUR LE MACHINE LEARNING")
    
    # Pour la classification du type de coureur
    X_class, y_class, feature_names_class = preprocessor.prepare_features(target_type='rider_category')
    X_train_c, X_test_c, y_train_c, y_test_c = preprocessor.split_data(X_class, y_class)
    
    print(f"\nClassification - Features: {X_class.shape[1]}, Échantillons: {X_class.shape[0]}")
    print(f"Types de coureurs: {np.unique(y_class)}")
    
    # Pour la régression de l'âge
    X_age, y_age, feature_names_age = preprocessor.prepare_features(target_type='age')
    # Utiliser train_test_split directement pour l'âge (pas de stratification)
    X_train_a, X_test_a, y_train_a, y_test_a = train_test_split(
        X_age, y_age, test_size=0.2, random_state=42
    )
    
    print(f"\nRégression âge - Features: {X_age.shape[1]}, Échantillons: {X_age.shape[0]}")
    print(f"Âge moyen: {y_age.mean():.1f} ans, Écart-type: {y_age.std():.1f}")
    
    # ANALYSE RANDOM FOREST
    print("\n" + "="*80)
    print("[3] ANALYSE RANDOM FOREST - PROFIL TYPE ET CARACTÉRISTIQUES PHYSIQUES")
    print("="*80)
    
    rf_analyzer = RandomForestAnalyzer()
    
    # Analyse du profil
    feature_importance = rf_analyzer.analyze_rider_profile(
        X_train_c, X_test_c, y_train_c, y_test_c, feature_names_class
    )
    
    # Analyse des caractéristiques physiques
    phys_importance = rf_analyzer.analyze_physical_characteristics(
        X_train_c, X_test_c, y_train_c, y_test_c, feature_names_class
    )
    
    # Prédiction de l'âge avec Random Forest
    rf_age_results = rf_analyzer.predict_age(
        X_train_a, X_test_a, y_train_a, y_test_a, feature_names_age
    )
    
    rf_analyzer.save_models()
    
    # ANALYSE XGBOOST
    print("\n" + "="*80)
    print("[4] ANALYSE XGBOOST - PRÉDICTIONS PRÉCISES")
    print("="*80)
    
    xgb_analyzer = XGBoostAnalyzer()
    
    # Prédiction du type de coureur
    xgb_importance = xgb_analyzer.predict_rider_type(
        X_train_c, X_test_c, y_train_c, y_test_c, feature_names_class
    )
    
    # Prédiction de l'âge avec XGBoost - récupérer les métriques
    xgb_age_importance = xgb_analyzer.predict_age_trends(
        X_train_a, X_test_a, y_train_a, y_test_a, feature_names_age
    )
    
    # Calculer les métriques pour XGBoost
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    xgb_pred = xgb_analyzer.regressor.predict(X_test_a)
    xgb_age_results = {
        'mae': mean_absolute_error(y_test_a, xgb_pred),
        'mse': mean_squared_error(y_test_a, xgb_pred),
        'r2': r2_score(y_test_a, xgb_pred)
    }
    
    # Analyse des tendances temporelles
    decade_stats = xgb_analyzer.analyze_temporal_trends(df)
    
    xgb_analyzer.save_models()
    
    # ANALYSE CATBOOST
    print("\n" + "="*80)
    print("[5] ANALYSE CATBOOST - FACTEURS CATÉGORIELS")
    print("="*80)
    
    cat_analyzer = CatBoostAnalyzer()
    
    categorical_features = ['Country', 'Team']
    
    # Analyse des facteurs catégoriels
    cat_importance, cat_specific = cat_analyzer.analyze_categorical_factors(
        X_train_c, X_test_c, y_train_c, y_test_c, 
        categorical_features, feature_names_class
    )
    
    # Analyse pays/équipe
    country_team_results = cat_analyzer.country_team_analysis(df)
    
    # Prédiction âge avec CatBoost
    cat_age_importance = cat_analyzer.predict_with_categorical(
        X_train_a, X_test_a, y_train_a, y_test_a,
        categorical_features, feature_names_age
    )
    
    cat_analyzer.save_models()
    
    # SYNTHÈSE ET CONCLUSIONS
    print("\n" + "="*80)
    print("[6] SYNTHÈSE DES RÉSULTATS")
    print("="*80)
    
    # Comparaison des modèles
    print("\n--- COMPARAISON DES PERFORMANCES ---")
    print(f"Random Forest (classification): Précision = {rf_analyzer.classifier.score(X_test_c, y_test_c):.4f}")
    print(f"XGBoost (classification): Précision = {xgb_analyzer.classifier.score(X_test_c, y_test_c):.4f}")
    print(f"CatBoost (classification): Précision = {cat_analyzer.classifier.score(X_test_c, y_test_c):.4f}")
    
    print(f"\nRandom Forest (âge): MAE = {rf_age_results['mae']:.2f} ans")
    print(f"XGBoost (âge): MAE = {xgb_age_results['mae']:.2f} ans")
    
    # Top caractéristiques globales
    print("\n--- TOP 5 CARACTÉRISTIQUES LES PLUS IMPORTANTES ---")
    print("1. Random Forest:")
    print(feature_importance.head(5).to_string(index=False))
    
    print("\n2. XGBoost:")
    print(xgb_importance.head(5).to_string(index=False))
    
    print("\n3. CatBoost:")
    print(cat_importance.head(5).to_string(index=False))
    
    # Profil type du vainqueur
    print("\n--- PROFIL TYPE DU VAINQUEUR DU TOUR DE FRANCE ---")
    
    # Statistiques descriptives
    print(f"\nÂge moyen: {df['age'].mean():.1f} ans (min: {df['age'].min()}, max: {df['age'].max()})")
    print(f"BMI moyen: {df['BMI'].mean():.1f}")
    print(f"Poids moyen: {df['weight_(Kg)'].mean():.1f} kg")
    print(f"Taille moyenne: {df['height_(m)'].mean():.3f} m")
    
    # Type dominant
    rider_type_dist = df['rider_category'].value_counts(normalize=True) * 100
    print(f"\nDistribution des types:")
    for rtype, pct in rider_type_dist.items():
        print(f"  {rtype}: {pct:.1f}%")
    
    # Pays dominant
    top_country = df['Country'].value_counts().index[0]
    print(f"\nPays le plus victorieux: {top_country} ({df['Country'].value_counts().iloc[0]} victoires)")
    
    # Équipe dominante
    top_team = df['Team'].value_counts().index[0]
    print(f"Équipe la plus victorieuse: {top_team} ({df['Team'].value_counts().iloc[0]} victoires)")
    
    # Sauvegarde des résultats
    print("\n[7] SAUVEGARDE DES RÉSULTATS")
    
    # Sauvegarder les données traitées
    df.to_csv('results/processed_tour_winners.csv', index=False)
    print("✓ Données traitées sauvegardées")
    
    # Résumé des résultats
    with open('results/analysis_summary.txt', 'w') as f:
        f.write("="*60 + "\n")
        f.write("ANALYSE DES VAINQUEURS DU TOUR DE FRANCE\n")
        f.write("="*60 + "\n\n")
        
        f.write(f"Période analysée: {df['Year'].min()} - {df['Year'].max()}\n")
        f.write(f"Nombre de vainqueurs uniques: {df['Winner'].nunique()}\n")
        f.write(f"Nombre d'éditions: {len(df)}\n\n")
        
        f.write("STATISTIQUES CLÉS:\n")
        f.write(f"Âge moyen: {df['age'].mean():.1f} ans\n")
        f.write(f"BMI moyen: {df['BMI'].mean():.1f}\n")
        f.write(f"Poids moyen: {df['weight_(Kg)'].mean():.1f} kg\n")
        f.write(f"Taille moyenne: {df['height_(m)'].mean():.3f} m\n\n")
        
        f.write("PERFORMANCE DES MODÈLES:\n")
        f.write(f"Random Forest (classification): {rf_analyzer.classifier.score(X_test_c, y_test_c):.4f}\n")
        f.write(f"XGBoost (classification): {xgb_analyzer.classifier.score(X_test_c, y_test_c):.4f}\n")
        f.write(f"CatBoost (classification): {cat_analyzer.classifier.score(X_test_c, y_test_c):.4f}\n")
        f.write(f"\nRandom Forest (âge) - MAE: {rf_age_results['mae']:.2f} ans\n")
        f.write(f"XGBoost (âge) - MAE: {xgb_age_results['mae']:.2f} ans\n")
    
    print("✓ Résumé sauvegardé")
    print("\n ANALYSE TERMINÉE - Résultats disponibles dans le dossier 'results/'")
    
    return {
        'preprocessor': preprocessor,
        'rf_analyzer': rf_analyzer,
        'xgb_analyzer': xgb_analyzer,
        'cat_analyzer': cat_analyzer,
        'df': df
    }

if __name__ == "__main__":
    results = main()