# src/data_preprocessing.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import warnings
warnings.filterwarnings('ignore')

class TourDataPreprocessor:
    def __init__(self):
        self.df1 = None
        self.df2 = None
        self.df3 = None
        self.df_merged = None
        self.label_encoders = {}
        self.scaler = StandardScaler()
        
    def load_data(self, path1, path2, path3):
        """Charger les trois fichiers CSV"""
        self.df1 = pd.read_csv(path1)
        self.df2 = pd.read_csv(path2)
        self.df3 = pd.read_csv(path3)
        
        print(f"Fichier 1: {self.df1.shape}")
        print(f"Fichier 2: {self.df2.shape}")
        print(f"Fichier 3: {self.df3.shape}")
        
    def merge_data(self):
        """Fusionner les trois dataframes sur Year, Tour_No, Winner"""
        self.df_merged = self.df1.merge(self.df2, on=['Year', 'Tour_No', 'Winner'], how='left')
        self.df_merged = self.df_merged.merge(self.df3, on=['Year', 'Tour_No', 'Winner'], how='left')
        print(f"Données fusionnées: {self.df_merged.shape}")
        return self.df_merged
    
    def clean_data(self):
        """Nettoyer les données"""
        df = self.df_merged.copy()
        
        # Nettoyer les colonnes avec des espaces
        df.columns = df.columns.str.strip()
        
        # Convertir les types numériques
        numeric_cols = ['age', 'BMI', 'weight_(Kg)', 'height_(m)', 
                       'pre_tour_GC_wins', 'pre_tour_wins', 
                       'total_completed_stage_races', 'total_completed_day_races',
                       'GT_wins', 'NAT _TT_wins', 'NAT_RR_wins', 'Worlds_RR_ wins']
        
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Nettoyer les colonnes de type rider
        df['rider_type_clean'] = df['rider_type_(PPS)'].str.strip()
        df['close_rider_type_clean'] = df['close_rider_type_(PPS)'].str.strip()
        
        # Créer une colonne de type principal
        df['main_rider_type'] = df.apply(
            lambda x: x['rider_type_clean'] if pd.notna(x['rider_type_clean']) 
            else x['close_rider_type_clean'] if pd.notna(x['close_rider_type_clean']) 
            else 'unknown', axis=1
        )
        
        # Nettoyer les valeurs
        df['main_rider_type'] = df['main_rider_type'].str.replace(',', '').str.strip()
        
        # Standardiser les types
        type_mapping = {
            'climber': 'climber',
            'climber ': 'climber',
            'time trial': 'time_trialist',
            'time trial ': 'time_trialist',
            'sprinter': 'sprinter',
            'sprinter ': 'sprinter',
            'climber time trial': 'all_rounder',
            'time trial climber': 'all_rounder',
            'sprinter time trial': 'all_rounder',
            'time trial sprinter': 'all_rounder',
            'climber sprinter': 'all_rounder'
        }
        
        df['rider_category'] = df['main_rider_type'].map(
            lambda x: next((v for k, v in type_mapping.items() if k in str(x).lower()), 'other')
        )
        
        # Nettoyer les colonnes catégorielles
        df['Country'] = df['Country'].str.strip()
        df['Team'] = df['Team'].str.strip()
        
        self.df_merged = df
        return df
    
    def handle_missing_values(self):
        """Gérer les valeurs manquantes"""
        df = self.df_merged.copy()
        
        # Afficher les valeurs manquantes
        missing = df.isnull().sum()
        missing_pct = (missing / len(df)) * 100
        missing_df = pd.DataFrame({'Missing': missing, 'Percentage': missing_pct})
        print("\nValeurs manquantes:")
        print(missing_df[missing_df['Missing'] > 0])
        
        # Remplir les valeurs manquantes avec la médiane pour les colonnes numériques
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            df[col].fillna(df[col].median(), inplace=True)
        
        # Remplir les valeurs catégorielles avec le mode
        categorical_cols = ['Country', 'Team', 'rider_category']
        for col in categorical_cols:
            if col in df.columns:
                df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else 'Unknown', inplace=True)
        
        self.df_merged = df
        return df
    
    def prepare_features(self, target_type='rider_category'):
        """Préparer les features pour le machine learning"""
        df = self.df_merged.copy()
        
        # Sélectionner les features numériques
        numeric_features = [
            'age', 'BMI', 'weight_(Kg)', 'height_(m)',
            'pre_tour_GC_wins', 'pre_tour_wins', 
            'total_completed_stage_races', 'total_completed_day_races',
            'GT_wins', 'NAT _TT_wins', 'NAT_RR_wins', 'Worlds_RR_ wins'
        ]
        
        # Features disponibles
        available_features = [f for f in numeric_features if f in df.columns]
        
        # Features catégorielles
        categorical_features = ['Country', 'Team']
        available_cat = [f for f in categorical_features if f in df.columns]
        
        # Créer les datasets
        X_numeric = df[available_features].copy()
        
        # Standardisation
        X_numeric_scaled = pd.DataFrame(
            self.scaler.fit_transform(X_numeric),
            columns=X_numeric.columns
        )
        
        # Encodage des variables catégorielles
        X_categorical = pd.DataFrame()
        for col in available_cat:
            le = LabelEncoder()
            X_categorical[col] = le.fit_transform(df[col].astype(str))
            self.label_encoders[col] = le
        
        # Combiner les features
        X = pd.concat([X_numeric_scaled, X_categorical], axis=1)
        
        # Target
        if target_type == 'rider_category':
            y = df['rider_category']
            le_target = LabelEncoder()
            y_encoded = le_target.fit_transform(y)
            self.label_encoders['target'] = le_target
        elif target_type == 'age':
            y = df['age']
            y_encoded = y
        else:
            y_encoded = None
        
        return X, y_encoded, available_features + available_cat
    
    def split_data(self, X, y, test_size=0.2, random_state=42):
        """Split les données en train/test"""
        # Pour l'âge (régression), ne pas stratifier
        # Pour la classification, stratifier si plus de 2 classes
        if y.dtype == 'float64' or y.dtype == 'int64':
            # C'est une variable continue (âge) → pas de stratification
            return train_test_split(X, y, test_size=test_size, random_state=random_state)
        else:
            # C'est une variable catégorielle (type de coureur) → stratification
            return train_test_split(X, y, test_size=test_size, 
                                random_state=random_state, 
                                stratify=y if len(np.unique(y)) > 1 else None)