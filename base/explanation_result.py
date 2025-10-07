"""
Standardized explanation result format
"""

import numpy as np
import pandas as pd
from typing import Any, Dict, List, Optional, Union
import json
from datetime import datetime

class ExplanationResult:
    """
    Standardized container for explanation results from any XAI method.
    
    This class provides a unified format for storing and accessing
    explanation results regardless of the underlying technique used.
    """
    
    def __init__(self,
                 method: str,
                 explanation_type: str,
                 feature_importance: Optional[Dict[str, float]] = None,
                 instance_data: Optional[Union[np.ndarray, pd.Series]] = None,
                 prediction: Optional[Union[float, int, np.ndarray]] = None,
                 prediction_proba: Optional[np.ndarray] = None,
                 feature_names: Optional[List[str]] = None,
                 class_names: Optional[List[str]] = None,
                 metadata: Optional[Dict[str, Any]] = None,
                 raw_explanation: Optional[Any] = None):
        """
        Initialize explanation result.
        
        Args:
            method: Name of explanation method used ('shap', 'lime', 'counterfactual')
            explanation_type: Type of explanation ('local', 'global')
            feature_importance: Feature importance scores
            instance_data: Original instance data (for local explanations)
            prediction: Model prediction
            prediction_proba: Prediction probabilities
            feature_names: Names of features
            class_names: Names of classes
            metadata: Additional metadata
            raw_explanation: Raw explanation object from underlying method
        """
        self.method = method
        self.explanation_type = explanation_type
        self.feature_importance = feature_importance or {}
        self.instance_data = instance_data
        self.prediction = prediction
        self.prediction_proba = prediction_proba
        self.feature_names = feature_names or []
        self.class_names = class_names or []
        self.metadata = metadata or {}
        self.raw_explanation = raw_explanation
        
        # Add creation timestamp
        self.created_at = datetime.now().isoformat()
        
        # Validate the result
        self._validate()
    
    def _validate(self):
        """Validate the explanation result."""
        if self.explanation_type not in ['local', 'global']:
            raise ValueError(f"explanation_type must be 'local' or 'global', got {self.explanation_type}")
        
        if self.feature_importance and self.feature_names:
            if len(self.feature_importance) != len(self.feature_names):
                # Allow partial feature importance (common in some methods)
                pass
    
    def get_top_features(self, n: int = 5, absolute: bool = True) -> List[tuple]:
        """
        Get top N most important features.
        
        Args:
            n: Number of top features to return
            absolute: Whether to sort by absolute importance values
            
        Returns:
            List of (feature_name, importance_score) tuples
        """
        if not self.feature_importance:
            return []
        
        items = list(self.feature_importance.items())
        
        if absolute:
            items.sort(key=lambda x: abs(x[1]), reverse=True)
        else:
            items.sort(key=lambda x: x[1], reverse=True)
        
        return items[:n]
    
    def get_feature_importance_df(self) -> pd.DataFrame:
        """
        Get feature importance as a pandas DataFrame.
        
        Returns:
            pd.DataFrame: DataFrame with feature names and importance scores
        """
        if not self.feature_importance:
            return pd.DataFrame(columns=['feature', 'importance'])
        
        return pd.DataFrame([
            {'feature': name, 'importance': importance}
            for name, importance in self.feature_importance.items()
        ]).sort_values('importance', key=abs, ascending=False).reset_index(drop=True)
    
    def get_prediction_info(self) -> Dict[str, Any]:
        """
        Get prediction information.
        
        Returns:
            Dict containing prediction details
        """
        info = {
            'prediction': self.prediction,
            'prediction_proba': self.prediction_proba.tolist() if self.prediction_proba is not None else None
        }
        
        if self.class_names and self.prediction_proba is not None:
            proba_dict = dict(zip(self.class_names, self.prediction_proba))
            info['class_probabilities'] = proba_dict
            info['predicted_class'] = self.class_names[int(self.prediction)] if len(self.class_names) > int(self.prediction) else None
        
        return info
    
    def to_dict(self, include_raw: bool = False) -> Dict[str, Any]:
        """
        Convert explanation result to dictionary.
        
        Args:
            include_raw: Whether to include raw explanation object
            
        Returns:
            Dict representation of the explanation
        """
        result = {
            'method': self.method,
            'explanation_type': self.explanation_type,
            'feature_importance': self.feature_importance,
            'prediction_info': self.get_prediction_info(),
            'feature_names': self.feature_names,
            'class_names': self.class_names,
            'metadata': self.metadata,
            'created_at': self.created_at
        }
        
        if self.instance_data is not None:
            if isinstance(self.instance_data, np.ndarray):
                result['instance_data'] = self.instance_data.tolist()
            elif isinstance(self.instance_data, pd.Series):
                result['instance_data'] = self.instance_data.to_dict()
            else:
                result['instance_data'] = self.instance_data
        
        if include_raw and self.raw_explanation is not None:
            try:
                # Try to serialize raw explanation
                result['raw_explanation'] = str(self.raw_explanation)
            except:
                result['raw_explanation'] = "Raw explanation not serializable"
        
        return result
    
    def to_json(self, include_raw: bool = False, indent: int = 2) -> str:
        """
        Convert explanation result to JSON string.
        
        Args:
            include_raw: Whether to include raw explanation object
            indent: JSON indentation
            
        Returns:
            JSON string representation
        """
        return json.dumps(self.to_dict(include_raw), indent=indent, default=str)
    
    def save(self, filepath: str, format: str = 'json', include_raw: bool = False):
        """
        Save explanation result to file.
        
        Args:
            filepath: Path to save file
            format: Format to save ('json', 'csv' for feature importance only)
            include_raw: Whether to include raw explanation object
        """
        if format.lower() == 'json':
            with open(filepath, 'w') as f:
                f.write(self.to_json(include_raw=include_raw))
        elif format.lower() == 'csv':
            df = self.get_feature_importance_df()
            df.to_csv(filepath, index=False)
        else:
            raise ValueError(f"Unsupported format: {format}")
    
    @classmethod
    def load(cls, filepath: str, format: str = 'json') -> 'ExplanationResult':
        """
        Load explanation result from file.
        
        Args:
            filepath: Path to file
            format: Format of file ('json')
            
        Returns:
            ExplanationResult instance
        """
        if format.lower() == 'json':
            with open(filepath, 'r') as f:
                data = json.load(f)
            
            return cls(
                method=data['method'],
                explanation_type=data['explanation_type'],
                feature_importance=data.get('feature_importance'),
                prediction=data.get('prediction_info', {}).get('prediction'),
                prediction_proba=np.array(data.get('prediction_info', {}).get('prediction_proba')) if data.get('prediction_info', {}).get('prediction_proba') else None,
                feature_names=data.get('feature_names'),
                class_names=data.get('class_names'),
                metadata=data.get('metadata')
            )
        else:
            raise ValueError(f"Unsupported format: {format}")
    
    def __str__(self) -> str:
        """String representation of explanation result."""
        return f"ExplanationResult(method={self.method}, type={self.explanation_type}, features={len(self.feature_importance)})"
    
    def __repr__(self) -> str:
        """Detailed string representation."""
        return self.__str__()
