# src/random_forest_analysis.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import os

class RandomForestAnalyzer:
    def __init__(self, output_dir='../results/random_forest/'):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.classifier = None
        self.regressor = None
        self.feature_importance = None
        
    def analyze_rider_profile(self, X_train, X_test, y_train, y_test, feature_names):
        """Analyse du profil du vainqueur avec Random Forest Classifier"""
        print("\n" + "="*60)
        print("ANALYSE RANDOM FOREST - PROFIL DU VAINQUEUR")
        print("="*60)
        
        # Initialiser et entraîner le classificateur
        self.classifier = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        
        self.classifier.fit(X_train, y_train)
        
        # Prédictions
        y_pred = self.classifier.predict(X_test)
        
        # Évaluation
        accuracy = accuracy_score(y_test, y_pred)
        print(f"\nPrécision du modèle: {accuracy:.4f}")
        
        print("\nRapport de classification:")
        print(classification_report(y_test, y_pred))
        
        # Matrice de confusion
        plt.figure(figsize=(8, 6))
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Matrice de confusion - Types de coureurs')
        plt.ylabel('Vrai label')
        plt.xlabel('Prédiction')
        plt.savefig(os.path.join(self.output_dir, 'confusion_matrix.png'))
        plt.show()
        
        # Importance des caractéristiques
        self.feature_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': self.classifier.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\nImportance des caractéristiques:")
        print(self.feature_importance)
        
        # Visualisation de l'importance
        plt.figure(figsize=(10, 8))
        sns.barplot(data=self.feature_importance.head(15), 
                   x='importance', y='feature')
        plt.title('Top 15 caractéristiques - Profil du vainqueur')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'feature_importance.png'))
        plt.show()
        
        return self.feature_importance
    
    def analyze_physical_characteristics(self, X_train, X_test, y_train, y_test, feature_names):
        """Analyse spécifique des caractéristiques physiques"""
        print("\n" + "="*60)
        print("ANALYSE DES CARACTÉRISTIQUES PHYSIQUES")
        print("="*60)
        
        # Filtrer les caractéristiques physiques
        physical_features = ['BMI', 'weight_(Kg)', 'height_(m)', 'age']
        physical_indices = [i for i, f in enumerate(feature_names) 
                           if any(p in f for p in physical_features)]
        
        X_train_phys = X_train[:, physical_indices] if hasattr(X_train, 'shape') else X_train.iloc[:, physical_indices]
        X_test_phys = X_test[:, physical_indices] if hasattr(X_test, 'shape') else X_test.iloc[:, physical_indices]
        
        phys_feature_names = [feature_names[i] for i in physical_indices]
        
        # Réentraîner avec seulement les caractéristiques physiques
        rf_phys = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_phys.fit(X_train_phys, y_train)
        
        y_pred_phys = rf_phys.predict(X_test_phys)
        accuracy_phys = accuracy_score(y_test, y_pred_phys)
        
        print(f"\nPrécision avec uniquement les caractéristiques physiques: {accuracy_phys:.4f}")
        
        # Importance relative
        phys_importance = pd.DataFrame({
            'feature': phys_feature_names,
            'importance': rf_phys.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\nImportance des caractéristiques physiques:")
        print(phys_importance)
        
        # Visualisation
        plt.figure(figsize=(8, 6))
        sns.barplot(data=phys_importance, x='importance', y='feature')
        plt.title('Importance des caractéristiques physiques')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'physical_features_importance.png'))
        plt.show()
        
        return phys_importance
    
    def predict_age(self, X_train, X_test, y_train, y_test, feature_names):
        """Prédiction de l'âge avec Random Forest Regressor"""
        print("\n" + "="*60)
        print("PRÉDICTION DE L'ÂGE AVEC RANDOM FOREST")
        print("="*60)
        
        self.regressor = RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        
        self.regressor.fit(X_train, y_train)
        
        # Prédictions
        y_pred = self.regressor.predict(X_test)
        
        # Évaluation
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"\nMSE: {mse:.4f}")
        print(f"MAE: {mae:.4f} (erreur moyenne sur l'âge)")
        print(f"R²: {r2:.4f}")
        
        # Visualisation
        plt.figure(figsize=(10, 6))
        plt.scatter(y_test, y_pred, alpha=0.6)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        plt.xlabel('Âge réel')
        plt.ylabel('Âge prédit')
        plt.title('Prédiction de l\'âge des vainqueurs')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'age_prediction.png'))
        plt.show()
        
        return {'mse': mse, 'mae': mae, 'r2': r2}
    
    def save_models(self):
        """Sauvegarder les modèles"""
        if self.classifier:
            joblib.dump(self.classifier, os.path.join(self.output_dir, 'random_forest_classifier.pkl'))
        if self.regressor:
            joblib.dump(self.regressor, os.path.join(self.output_dir, 'random_forest_regressor.pkl'))
        if self.feature_importance is not None:
            self.feature_importance.to_csv(os.path.join(self.output_dir, 'feature_importance.csv'), index=False)