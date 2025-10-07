"""
Model wrapper to provide unified interface for different ML frameworks
"""

import numpy as np
import pandas as pd
from typing import Any, Union, Optional
import warnings

class ModelWrapper:
    """
    Unified wrapper for different ML model types.
    
    Provides consistent predict() and predict_proba() interface
    regardless of the underlying framework.
    """
    
    SUPPORTED_FRAMEWORKS = {
        'sklearn': ['sklearn', 'scikit-learn'],
        'tensorflow': ['tensorflow', 'keras'],
        'pytorch': ['torch', 'pytorch'],
        'xgboost': ['xgboost', 'xgb'],
        'lightgbm': ['lightgbm', 'lgb'],
        'catboost': ['catboost']
    }
    
    def __init__(self, model: Any, model_type: str = "auto"):
        """
        Initialize model wrapper.
        
        Args:
            model: The ML model to wrap
            model_type: Framework type or 'auto' for auto-detection
        """
        self.model = model
        self.model_type = self._detect_model_type(model) if model_type == "auto" else model_type
        self._validate_model()
    
    def _detect_model_type(self, model: Any) -> str:
        """Auto-detect the model framework type."""
        model_class = str(type(model))
        
        for framework, identifiers in self.SUPPORTED_FRAMEWORKS.items():
            if any(identifier in model_class.lower() for identifier in identifiers):
                return framework
        
        # Check for common method signatures
        if hasattr(model, 'predict') and hasattr(model, 'fit'):
            if hasattr(model, 'predict_proba'):
                return 'sklearn'  # Default to sklearn-like interface
        
        raise ValueError(f"Unable to auto-detect model type for {type(model)}. "
                        f"Please specify model_type explicitly.")
    
    def _validate_model(self):
        """Validate that the model has required methods."""
        if not hasattr(self.model, 'predict'):
            raise ValueError(f"Model of type {self.model_type} must have 'predict' method")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions using the wrapped model.
        
        Args:
            X: Input data
            
        Returns:
            np.ndarray: Model predictions
        """
        try:
            if self.model_type == 'tensorflow':
                # Handle TensorFlow/Keras models
                if hasattr(self.model, 'predict'):
                    predictions = self.model.predict(X)
                    # Handle multi-class classification
                    if predictions.shape[1] > 1:
                        return np.argmax(predictions, axis=1)
                    return predictions.flatten()
                    
            elif self.model_type == 'pytorch':
                # Handle PyTorch models
                import torch
                if not isinstance(X, torch.Tensor):
                    X = torch.FloatTensor(X)
                
                self.model.eval()
                with torch.no_grad():
                    predictions = self.model(X)
                    if hasattr(predictions, 'numpy'):
                        predictions = predictions.numpy()
                    else:
                        predictions = predictions.detach().cpu().numpy()
                    
                    # Handle multi-class classification
                    if len(predictions.shape) > 1 and predictions.shape[1] > 1:
                        return np.argmax(predictions, axis=1)
                    return predictions.flatten()
            
            else:
                # Handle sklearn-like models (default)
                return self.model.predict(X)
                
        except Exception as e:
            raise RuntimeError(f"Error making predictions with {self.model_type} model: {str(e)}")
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Get prediction probabilities.
        
        Args:
            X: Input data
            
        Returns:
            np.ndarray: Prediction probabilities
        """
        try:
            if self.model_type == 'tensorflow':
                # Handle TensorFlow/Keras models
                if hasattr(self.model, 'predict'):
                    return self.model.predict(X)
                    
            elif self.model_type == 'pytorch':
                # Handle PyTorch models
                import torch
                import torch.nn.functional as F
                
                if not isinstance(X, torch.Tensor):
                    X = torch.FloatTensor(X)
                
                self.model.eval()
                with torch.no_grad():
                    logits = self.model(X)
                    probabilities = F.softmax(logits, dim=1)
                    if hasattr(probabilities, 'numpy'):
                        return probabilities.numpy()
                    else:
                        return probabilities.detach().cpu().numpy()
            
            else:
                # Handle sklearn-like models
                if hasattr(self.model, 'predict_proba'):
                    return self.model.predict_proba(X)
                elif hasattr(self.model, 'decision_function'):
                    # For models with decision_function but no predict_proba
                    decision = self.model.decision_function(X)
                    if len(decision.shape) == 1:
                        # Binary classification
                        exp_decision = np.exp(decision)
                        return np.column_stack([1/(1+exp_decision), exp_decision/(1+exp_decision)])
                    else:
                        # Multi-class classification
                        exp_decision = np.exp(decision)
                        return exp_decision / np.sum(exp_decision, axis=1, keepdims=True)
                else:
                    warnings.warn(f"Model of type {self.model_type} doesn't support probability predictions")
                    # Return dummy probabilities
                    predictions = self.predict(X)
                    n_classes = len(np.unique(predictions))
                    probs = np.zeros((len(predictions), n_classes))
                    for i, pred in enumerate(predictions):
                        probs[i, int(pred)] = 1.0
                    return probs
                    
        except Exception as e:
            raise RuntimeError(f"Error getting probabilities from {self.model_type} model: {str(e)}")
    
    def get_model_info(self) -> dict:
        """Get information about the wrapped model."""
        return {
            'type': self.model_type,
            'class': str(type(self.model)),
            'has_predict': hasattr(self.model, 'predict'),
            'has_predict_proba': hasattr(self.model, 'predict_proba'),
            'has_decision_function': hasattr(self.model, 'decision_function')
        }