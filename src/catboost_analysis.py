# src/catboost_analysis.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from catboost import CatBoostClassifier, CatBoostRegressor, Pool
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os

class CatBoostAnalyzer:
    def __init__(self, output_dir='../results/catboost/'):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.classifier = None
        self.regressor = None
        
    def analyze_categorical_factors(self, X_train, X_test, y_train, y_test, 
                                   categorical_features, feature_names):
        """Analyse de l'influence des facteurs catégoriels avec CatBoost"""
        print("\n" + "="*60)
        print("ANALYSE CATBOOST - FACTEURS CATÉGORIELS")
        print("="*60)
        
        # Identifier les indices des features catégorielles
        cat_features_indices = []
        for feat in categorical_features:
            if feat in feature_names:
                cat_features_indices.append(feature_names.index(feat))
        
        print(f"Features catégorielles: {categorical_features}")
        print(f"Indices: {cat_features_indices}")
        
        # Configuration CatBoost
        self.classifier = CatBoostClassifier(
            iterations=500,
            learning_rate=0.1,
            depth=6,
            loss_function='MultiClass',
            cat_features=cat_features_indices if cat_features_indices else None,
            verbose=100,
            random_seed=42
        )
        
        self.classifier.fit(X_train, y_train)
        
        # Prédictions
        y_pred = self.classifier.predict(X_test)
        
        # Évaluation
        accuracy = accuracy_score(y_test, y_pred)
        print(f"\nPrécision CatBoost: {accuracy:.4f}")
        
        print("\nRapport de classification CatBoost:")
        print(classification_report(y_test, y_pred))
        
        # Importance des caractéristiques
        feature_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': self.classifier.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\nImportance des caractéristiques (CatBoost):")
        print(feature_importance.head(15))
        
        # Analyse spécifique des facteurs catégoriels
        cat_importance = feature_importance[feature_importance['feature'].isin(categorical_features)]
        
        print("\nImportance des facteurs catégoriels:")
        print(cat_importance)
        
        # Visualisation
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Matrice de confusion
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', ax=axes[0])
        axes[0].set_title('Matrice de confusion - CatBoost')
        axes[0].set_ylabel('Vrai label')
        axes[0].set_xlabel('Prédiction')
        
        # Feature importance
        sns.barplot(data=feature_importance.head(15), x='importance', y='feature', ax=axes[1])
        axes[1].set_title('Importance des caractéristiques - CatBoost')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'catboost_analysis.png'))
        plt.show()
        
        return feature_importance, cat_importance
    
    def country_team_analysis(self, df, target_col='rider_category'):
        """Analyse approfondie de l'influence pays/équipe"""
        print("\n" + "="*60)
        print("ANALYSE PAYS ET ÉQUIPES")
        print("="*60)
        
        # Top pays par nombre de victoires
        top_countries = df['Country'].value_counts().head(10)
        
        plt.figure(figsize=(10, 6))
        top_countries.plot(kind='bar')
        plt.title('Top 10 pays avec le plus de victoires')
        plt.xlabel('Pays')
        plt.ylabel('Nombre de victoires')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'top_countries.png'))
        plt.show()
        
        print("\nTop 10 pays:")
        print(top_countries)
        
        # Top équipes
        top_teams = df['Team'].value_counts().head(10)
        
        plt.figure(figsize=(10, 6))
        top_teams.plot(kind='bar')
        plt.title('Top 10 équipes avec le plus de victoires')
        plt.xlabel('Équipe')
        plt.ylabel('Nombre de victoires')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'top_teams.png'))
        plt.show()
        
        print("\nTop 10 équipes:")
        print(top_teams)
        
        # Distribution des types par pays
        country_type = pd.crosstab(df['Country'], df[target_col], normalize='index') * 100
        top_countries_type = country_type.loc[top_countries.index[:5]]
        
        print("\nDistribution des types de coureurs par pays (%):")
        print(top_countries_type)
        
        # Visualisation
        top_countries_type.plot(kind='bar', stacked=True, figsize=(12, 6))
        plt.title('Types de vainqueurs par pays')
        plt.xlabel('Pays')
        plt.ylabel('Pourcentage')
        plt.legend(title='Type')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'country_rider_types.png'))
        plt.show()
        
        return {
            'top_countries': top_countries,
            'top_teams': top_teams,
            'country_type_distribution': top_countries_type
        }
    
    def predict_with_categorical(self, X_train, X_test, y_train, y_test, 
                                categorical_features, feature_names):
        """Prédiction de l'âge avec CatBoost (mettant l'accent sur les catégories)"""
        print("\n" + "="*60)
        print("PRÉDICTION ÂGE AVEC CATBOOST - FOCUS CATÉGORIES")
        print("="*60)
        
        cat_features_indices = []
        for feat in categorical_features:
            if feat in feature_names:
                cat_features_indices.append(feature_names.index(feat))
        
        self.regressor = CatBoostRegressor(
            iterations=500,
            learning_rate=0.1,
            depth=6,
            cat_features=cat_features_indices if cat_features_indices else None,
            verbose=100,
            random_seed=42
        )
        
        self.regressor.fit(X_train, y_train)
        
        # Prédictions
        y_pred = self.regressor.predict(X_test)
        
        # Évaluation
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"\nPerformance CatBoost - Prédiction âge:")
        print(f"MSE: {mse:.4f}")
        print(f"R²: {r2:.4f}")
        
        # Importance
        importance = pd.DataFrame({
            'feature': feature_names,
            'importance': self.regressor.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\nImportance des caractéristiques pour l'âge:")
        print(importance.head(10))
        
        return importance
    
    def save_models(self):
        """Sauvegarder les modèles"""
        if self.classifier:
            self.classifier.save_model(os.path.join(self.output_dir, 'catboost_classifier.cbm'))
        if self.regressor:
            self.regressor.save_model(os.path.join(self.output_dir, 'catboost_regressor.cbm'))