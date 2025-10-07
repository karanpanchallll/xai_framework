"""
Data preprocessing and validation utilities
"""

import numpy as np
import pandas as pd
from typing import Any, List, Optional, Union, Dict
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings

class DataProcessor:
    """
    Handle data preprocessing, validation, and format standardization.
    """
    
    def __init__(self, 
                 feature_names: Optional[List[str]] = None,
                 class_names: Optional[List[str]] = None,
                 normalize: bool = False,
                 handle_categorical: bool = True):
        """
        Initialize data processor.
        
        Args:
            feature_names: Names of input features
            class_names: Names of output classes
            normalize: Whether to normalize numerical features
            handle_categorical: Whether to handle categorical variables
        """
        self.feature_names = feature_names
        self.class_names = class_names
        self.normalize = normalize
        self.handle_categorical = handle_categorical
        
        # Internal state
        self.scaler = StandardScaler() if normalize else None
        self.label_encoders = {}
        self.categorical_columns = []
        self.is_fitted = False
        
    def preprocess(self, X: Union[np.ndarray, pd.DataFrame, Dict]) -> np.ndarray:
        """
        Preprocess input data to standard numpy array format.
        
        Args:
            X: Input data in various formats
            
        Returns:
            np.ndarray: Preprocessed data
        """
        # Convert to DataFrame for easier handling
        if isinstance(X, dict):
            X = pd.DataFrame([X])
        elif isinstance(X, (pd.Series, np.ndarray)):
            if isinstance(X, pd.Series):
                X = X.to_frame().T
            elif len(X.shape) == 1:
                X = X.reshape(1, -1)
            X = pd.DataFrame(X, columns=self.feature_names)
        elif not isinstance(X, pd.DataFrame):
            raise ValueError(f"Unsupported data type: {type(X)}")
        
        # Store or validate feature names
        if self.feature_names is None:
            self.feature_names = list(X.columns) if hasattr(X, 'columns') else [f'feature_{i}' for i in range(X.shape[1])]
        else:
            # Validate feature names match
            if hasattr(X, 'columns') and list(X.columns) != self.feature_names:
                warnings.warn("Feature names mismatch. Using provided feature_names.")
                X.columns = self.feature_names
        
        # Handle missing values
        X = self._handle_missing_values(X)
        
        # Handle categorical variables
        if self.handle_categorical:
            X = self._handle_categorical(X)
        
        # Convert to numpy array
        X_array = X.values if hasattr(X, 'values') else X
        
        # Normalize if required
        if self.normalize and self.scaler is not None:
            if not self.is_fitted:
                X_array = self.scaler.fit_transform(X_array)
                self.is_fitted = True
            else:
                X_array = self.scaler.transform(X_array)
        
        return X_array.astype(np.float32)
    
    def _handle_missing_values(self, X: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values in the data."""
        if X.isnull().any().any():
            warnings.warn("Missing values detected. Using forward fill and backward fill.")
            X = X.fillna(method='ffill').fillna(method='bfill')
            # If still NaN values exist, fill with mean/mode
            for col in X.columns:
                if X[col].isnull().any():
                    if X[col].dtype in ['object', 'category']:
                        X[col] = X[col].fillna(X[col].mode()[0] if not X[col].mode().empty else 'unknown')
                    else:
                        X[col] = X[col].fillna(X[col].mean())
        return X
    
    def _handle_categorical(self, X: pd.DataFrame) -> pd.DataFrame:
        """Handle categorical variables."""
        categorical_columns = X.select_dtypes(include=['object', 'category']).columns
        
        if len(categorical_columns) > 0:
            if not self.is_fitted:
                self.categorical_columns = list(categorical_columns)
            
            for col in categorical_columns:
                if col not in self.label_encoders:
                    self.label_encoders[col] = LabelEncoder()
                    X[col] = self.label_encoders[col].fit_transform(X[col].astype(str))
                else:
                    # Handle unseen categories
                    unique_vals = set(X[col].astype(str))
                    known_vals = set(self.label_encoders[col].classes_)
                    unseen_vals = unique_vals - known_vals
                    
                    if unseen_vals:
                        warnings.warn(f"Unseen categories in {col}: {unseen_vals}. "
                                    f"Assigning to most frequent class.")
                        most_frequent = self.label_encoders[col].classes_[0]
                        X[col] = X[col].astype(str).replace(list(unseen_vals), most_frequent)
                    
                    X[col] = self.label_encoders[col].transform(X[col].astype(str))
        
        return X
    
    def inverse_transform_categorical(self, X: pd.DataFrame) -> pd.DataFrame:
        """Inverse transform categorical variables."""
        X_copy = X.copy()
        for col, encoder in self.label_encoders.items():
            if col in X_copy.columns:
                X_copy[col] = encoder.inverse_transform(X_copy[col].astype(int))
        return X_copy
    
    def get_feature_names(self) -> List[str]:
        """Get feature names."""
        return self.feature_names or []
    
    def get_class_names(self) -> List[str]:
        """Get class names."""
        return self.class_names or []
    
    def get_feature_types(self) -> Dict[str, str]:
        """Get feature types (numerical/categorical)."""
        feature_types = {}
        for i, name in enumerate(self.feature_names or []):
            if name in self.categorical_columns:
                feature_types[name] = 'categorical'
            else:
                feature_types[name] = 'numerical'
        return feature_types
    
    def validate_shape(self, X: np.ndarray, expected_features: Optional[int] = None) -> bool:
        """Validate data shape."""
        if expected_features is None:
            expected_features = len(self.feature_names) if self.feature_names else None
        
        if expected_features is not None and X.shape[1] != expected_features:
            raise ValueError(f"Expected {expected_features} features, got {X.shape[1]}")
        
        return True
