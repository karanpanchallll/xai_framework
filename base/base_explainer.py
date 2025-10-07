"""
Abstract base class for all explainability methods
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union
import numpy as np
import pandas as pd
from .model_wrapper import ModelWrapper
from .data_processor import DataProcessor
from .explanation_result import ExplanationResult

class BaseExplainer(ABC):
    """
    Abstract base class for all explainability methods in the XAI framework.
    
    This class defines the common interface that all explainers (SHAP, LIME, 
    Counterfactuals, etc.) must implement.
    """
    
    def __init__(self, 
                 model: Any,
                 model_type: str = "auto",
                 feature_names: Optional[List[str]] = None,
                 class_names: Optional[List[str]] = None,
                 **kwargs):
        """
        Initialize the base explainer.
        
        Args:
            model: The ML model to explain
            model_type: Type of model ('sklearn', 'tensorflow', 'pytorch', 'auto')
            feature_names: Names of input features
            class_names: Names of output classes (for classification)
            **kwargs: Additional configuration parameters
        """
        self.model_wrapper = ModelWrapper(model, model_type)
        self.data_processor = DataProcessor(feature_names, class_names)
        self.feature_names = feature_names
        self.class_names = class_names
        self.config = kwargs
        self._is_fitted = False
    
    @abstractmethod
    def explain_instance(self, 
                        instance: Union[np.ndarray, pd.Series, Dict],
                        **kwargs) -> ExplanationResult:
        """
        Explain a single instance/prediction.
        
        Args:
            instance: The instance to explain
            **kwargs: Method-specific parameters
            
        Returns:
            ExplanationResult: Standardized explanation result
        """
        pass
    
    @abstractmethod
    def explain_global(self, 
                      X: Union[np.ndarray, pd.DataFrame],
                      **kwargs) -> ExplanationResult:
        """
        Provide global explanations for the model behavior.
        
        Args:
            X: Dataset to analyze for global explanations
            **kwargs: Method-specific parameters
            
        Returns:
            ExplanationResult: Standardized explanation result
        """
        pass
    
    def fit(self, X: Union[np.ndarray, pd.DataFrame], 
            y: Optional[Union[np.ndarray, pd.Series]] = None, 
            **kwargs):
        """
        Fit the explainer to the data (if required by the method).
        
        Args:
            X: Training data
            y: Training labels (optional)
            **kwargs: Method-specific parameters
        """
        X_processed = self.data_processor.preprocess(X)
        self._fit_impl(X_processed, y, **kwargs)
        self._is_fitted = True
        return self
    
    @abstractmethod
    def _fit_impl(self, X: np.ndarray, y: Optional[np.ndarray], **kwargs):
        """
        Method-specific implementation of fitting logic.
        """
        pass
    
    def predict(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """
        Make predictions using the wrapped model.
        
        Args:
            X: Input data
            
        Returns:
            np.ndarray: Model predictions
        """
        X_processed = self.data_processor.preprocess(X)
        return self.model_wrapper.predict(X_processed)
    
    def predict_proba(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """
        Get prediction probabilities from the wrapped model.
        
        Args:
            X: Input data
            
        Returns:
            np.ndarray: Prediction probabilities
        """
        X_processed = self.data_processor.preprocess(X)
        return self.model_wrapper.predict_proba(X_processed)
    
    def validate_input(self, X: Union[np.ndarray, pd.DataFrame, Dict]) -> np.ndarray:
        """
        Validate and preprocess input data.
        
        Args:
            X: Input data to validate
            
        Returns:
            np.ndarray: Validated and processed data
        """
        return self.data_processor.preprocess(X)
    
    def get_feature_names(self) -> List[str]:
        """Get feature names."""
        return self.data_processor.get_feature_names()
    
    def get_class_names(self) -> List[str]:
        """Get class names."""
        return self.data_processor.get_class_names()
    
    @property
    def is_fitted(self) -> bool:
        """Check if explainer is fitted."""
        return self._is_fitted
