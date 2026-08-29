import os
import joblib
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any, Optional
from sklearn.preprocessing import RobustScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

from src.config import FEATURES, ATTACK_CLASSES, MODELS_DIR, SEED

class NetworkDataPreprocessor:
    """
    Data preprocessor for network flow statistics (CICIDS2017 & UNSW-NB15).
    Handles infinite values, missing data imputation, robust scaling, and SMOTE balancing.
    """
    def __init__(self, use_smote: bool = True):
        self.scaler = RobustScaler()
        self.label_encoder = LabelEncoder()
        self.use_smote = use_smote
        self.features = list(FEATURES)
        self.is_fitted = False
        self.feature_medians = {}
        
    def _clean_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Cleans infinite values and fills missing entries."""
        df = df.copy()
        
        # Strip column whitespace if any
        df.columns = df.columns.str.strip()
        
        # Keep only known features present in dataframe
        available_features = [f for f in self.features if f in df.columns]
        
        for col in available_features:
            # Replace inf / -inf with NaN
            df[col] = df[col].replace([np.inf, -np.inf], np.nan)
            
            # Fill with median
            if not self.is_fitted:
                median_val = df[col].median()
                self.feature_medians[col] = 0.0 if np.isnan(median_val) else median_val
            
            fill_val = self.feature_medians.get(col, 0.0)
            df[col] = df[col].fillna(fill_val)
            
        return df

    def fit_transform(
        self,
        df: pd.DataFrame,
        label_col: str = "Label",
        test_size: float = 0.2,
        random_state: int = SEED
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Fits preprocessor on dataframe and splits into scaled X_train, X_test, y_train, y_test.
        """
        df_clean = self._clean_dataframe(df)
        
        X = df_clean[self.features].values
        
        # Fit LabelEncoder ensuring all ATTACK_CLASSES are indexed
        self.label_encoder.fit(ATTACK_CLASSES)
        
        # Transform labels
        if label_col in df_clean.columns:
            # map unknown labels to BENIGN or closest
            labels = df_clean[label_col].apply(lambda x: x if x in ATTACK_CLASSES else "BENIGN")
            y = self.label_encoder.transform(labels)
        else:
            y = np.zeros(len(df_clean), dtype=int)
            
        # Train / Test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Fit scaler on X_train
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Apply SMOTE on training set if requested
        if self.use_smote:
            # SMOTE only if minority classes have at least 6 instances
            class_counts = np.bincount(y_train)
            min_count = np.min(class_counts[class_counts > 0])
            k_neighbors = max(1, min(5, min_count - 1))
            
            if min_count > 1:
                smote = SMOTE(random_state=random_state, k_neighbors=k_neighbors)
                X_train_scaled, y_train = smote.fit_resample(X_train_scaled, y_train)
                
        self.is_fitted = True
        return X_train_scaled, X_test_scaled, y_train, y_test

    def transform_single(self, packet_dict: Dict[str, Any]) -> np.ndarray:
        """Transforms a single packet dictionary into scaled model-ready numpy feature vector."""
        row = []
        for feat in self.features:
            val = packet_dict.get(feat, self.feature_medians.get(feat, 0.0))
            if np.isinf(val) or np.isnan(val):
                val = self.feature_medians.get(feat, 0.0)
            row.append(float(val))
            
        x_raw = np.array(row, dtype=np.float32).reshape(1, -1)
        if self.is_fitted:
            return self.scaler.transform(x_raw)
        return x_raw

    def transform_dataframe(self, df: pd.DataFrame) -> np.ndarray:
        """Transforms an unlabelled feature dataframe."""
        df_clean = self._clean_dataframe(df)
        X = df_clean[self.features].values
        if self.is_fitted:
            return self.scaler.transform(X)
        return X

    def save(self, filepath: Optional[str] = None):
        """Saves preprocessor to disk."""
        path = filepath or str(MODELS_DIR / "preprocessor.joblib")
        joblib.dump(self, path)

    @classmethod
    def load(cls, filepath: Optional[str] = None) -> "NetworkDataPreprocessor":
        """Loads preprocessor from disk."""
        path = filepath or str(MODELS_DIR / "preprocessor.joblib")
        return joblib.load(path)
