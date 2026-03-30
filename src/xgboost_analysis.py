# src/xgboost_analysis.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import os

class XGBoostAnalyzer:
    def __init__(self, output_dir='../results/xgboost/'):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.classifier = None
        self.regressor = None
        
    def predict_rider_type(self, X_train, X_test, y_train, y_test, feature_names):
        """Prédiction du type de coureur avec XGBoost"""
        print("\n" + "="*60)
        print("PRÉDICTION XGBOOST - TYPE DE COUREUR")
        print("="*60)
        
        # Configuration XGBoost
        self.classifier = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            use_label_encoder=False,
            eval_metric='mlogloss'
        )
        
        self.classifier.fit(X_train, y_train)
        
        # Prédictions
        y_pred = self.classifier.predict(X_test)
        y_pred_proba = self.classifier.predict_proba(X_test)
        
        # Évaluation
        accuracy = accuracy_score(y_test, y_pred)
        print(f"\nPrécision XGBoost: {accuracy:.4f}")
        
        print("\nRapport de classification XGBoost:")
        print(classification_report(y_test, y_pred))
        
        # Feature importance
        importance = pd.DataFrame({
            'feature': feature_names,
            'importance': self.classifier.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\nTop 10 caractéristiques XGBoost:")
        print(importance.head(10))
        
        # Visualisation
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Matrice de confusion
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', ax=axes[0])
        axes[0].set_title('Matrice de confusion - XGBoost')
        axes[0].set_ylabel('Vrai label')
        axes[0].set_xlabel('Prédiction')
        
        # Feature importance
        sns.barplot(data=importance.head(10), x='importance', y='feature', ax=axes[1])
        axes[1].set_title('Top 10 caractéristiques - XGBoost')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'xgboost_rider_type.png'))
        plt.show()
        
        return importance
    
    def predict_age_trends(self, X_train, X_test, y_train, y_test, feature_names):
        """Prédiction de l'âge avec XGBoost et analyse des tendances"""
        print("\n" + "="*60)
        print("PRÉDICTION XGBOOST - ÂGE ET TENDANCES")
        print("="*60)
        
        self.regressor = xgb.XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42
        )
        
        self.regressor.fit(X_train, y_train)
        
        # Prédictions
        y_pred = self.regressor.predict(X_test)
        
        # Évaluation
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"\nPerformance XGBoost - Prédiction âge:")
        print(f"MSE: {mse:.4f}")
        print(f"MAE: {mae:.4f} ans")
        print(f"R²: {r2:.4f}")
        
        # Importance des caractéristiques pour l'âge
        age_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': self.regressor.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\nFacteurs influençant l'âge du vainqueur:")
        print(age_importance.head(10))
        
        # Visualisation
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Prédictions vs réel
        axes[0].scatter(y_test, y_pred, alpha=0.6)
        axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        axes[0].set_xlabel('Âge réel')
        axes[0].set_ylabel('Âge prédit')
        axes[0].set_title('XGBoost - Prédiction âge')
        
        # Feature importance
        sns.barplot(data=age_importance.head(10), x='importance', y='feature', ax=axes[1])
        axes[1].set_title('Facteurs influençant l\'âge')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'xgboost_age_prediction.png'))
        plt.show()
        
        return age_importance
    
    def analyze_temporal_trends(self, df, year_col='Year', age_col='age'):
        """Analyse des tendances temporelles"""
        print("\n" + "="*60)
        print("ANALYSE DES TENDANCES TEMPORELLES")
        print("="*60)
        
        # Évolution de l'âge
        plt.figure(figsize=(12, 6))
        plt.plot(df[year_col], df[age_col], 'o-', alpha=0.7)
        plt.xlabel('Année')
        plt.ylabel('Âge du vainqueur')
        plt.title('Évolution de l\'âge des vainqueurs du Tour de France')
        
        # Ajouter une tendance
        z = np.polyfit(df[year_col], df[age_col], 1)
        p = np.poly1d(z)
        plt.plot(df[year_col], p(df[year_col]), "r--", alpha=0.8, 
                label=f'Tendance: âge = {z[0]:.2f}*année + {z[1]:.2f}')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'age_trend.png'))
        plt.show()
        
        # Statistiques par décennie
        df['decade'] = (df[year_col] // 10) * 10
        decade_stats = df.groupby('decade')[age_col].agg(['mean', 'std', 'min', 'max']).round(2)
        
        print("\nStatistiques d'âge par décennie:")
        print(decade_stats)
        
        return decade_stats
    
    def save_models(self):
        """Sauvegarder les modèles"""
        if self.classifier:
            joblib.dump(self.classifier, os.path.join(self.output_dir, 'xgboost_classifier.pkl'))
        if self.regressor:
            joblib.dump(self.regressor, os.path.join(self.output_dir, 'xgboost_regressor.pkl'))