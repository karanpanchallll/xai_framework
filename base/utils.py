"""
Utility functions for the XAI framework
"""

import numpy as np
import pandas as pd
from typing import Any, Dict, List, Optional, Union, Callable
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import logging
import time
import functools
import warnings

# Set up logging
def setup_logging(level: str = 'INFO', 
                  format_str: str = '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                  log_file: Optional[str] = None) -> logging.Logger:
    """
    Set up logging for the XAI framework.
    
    Args:
        level: Logging level
        format_str: Log format string
        log_file: Optional log file path
        
    Returns:
        Configured logger
    """
    logger = logging.getLogger('xai_framework')
    logger.setLevel(getattr(logging, level.upper()))
    
    # Clear existing handlers
    logger.handlers.clear()
    
    formatter = logging.Formatter(format_str)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler if specified
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger

# Performance monitoring
def timer(func: Callable) -> Callable:
    """
    Decorator to time function execution.
    
    Args:
        func: Function to time
        
    Returns:
        Wrapped function with timing
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        
        logger = logging.getLogger('xai_framework')
        logger.debug(f"{func.__name__} executed in {end_time - start_time:.4f} seconds")
        
        return result
    return wrapper

# Data validation utilities
def validate_input_data(X: Union[np.ndarray, pd.DataFrame], 
                       y: Optional[Union[np.ndarray, pd.Series]] = None,
                       feature_names: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Validate input data for XAI methods.
    
    Args:
        X: Input features
        y: Target values (optional)
        feature_names: Feature names (optional)
        
    Returns:
        Validation results dictionary
    """
    results = {
        'is_valid': True,
        'issues': [],
        'warnings': [],
        'data_info': {}
    }
    
    # Check X
    if X is None:
        results['is_valid'] = False
        results['issues'].append("Input data X cannot be None")
        return results
    
    # Convert to numpy if needed
    if isinstance(X, pd.DataFrame):
        X_array = X.values
        if feature_names is None:
            feature_names = list(X.columns)
    else:
        X_array = np.array(X)
    
    # Check shape
    if len(X_array.shape) != 2:
        results['is_valid'] = False
        results['issues'].append(f"Input data must be 2D, got shape {X_array.shape}")
        return results
    
    n_samples, n_features = X_array.shape
    results['data_info']['n_samples'] = n_samples
    results['data_info']['n_features'] = n_features
    
    # Check for missing values
    if np.isnan(X_array).any():
        results['warnings'].append("Input data contains missing values")
    
    # Check for infinite values
    if np.isinf(X_array).any():
        results['is_valid'] = False
        results['issues'].append("Input data contains infinite values")
    
    # Validate feature names
    if feature_names:
        if len(feature_names) != n_features:
            results['warnings'].append(f"Number of feature names ({len(feature_names)}) "
                                     f"doesn't match number of features ({n_features})")
        
        if len(set(feature_names)) != len(feature_names):
            results['warnings'].append("Duplicate feature names detected")
    
    # Validate y if provided
    if y is not None:
        y_array = np.array(y)
        if len(y_array) != n_samples:
            results['is_valid'] = False
            results['issues'].append(f"Number of samples in X ({n_samples}) "
                                   f"doesn't match y ({len(y_array)})")
    
    # Check data ranges
    results['data_info']['feature_ranges'] = {
        'min': np.min(X_array, axis=0).tolist(),
        'max': np.max(X_array, axis=0).tolist(),
        'mean': np.mean(X_array, axis=0).tolist(),
        'std': np.std(X_array, axis=0).tolist()
    }
    
    # Check for constant features
    constant_features = np.where(np.std(X_array, axis=0) == 0)[0]
    if len(constant_features) > 0:
        results['warnings'].append(f"Constant features detected: {constant_features.tolist()}")
    
    return results

# Visualization utilities
def plot_feature_importance(importance_dict: Dict[str, float],
                          title: str = "Feature Importance",
                          max_features: int = 10,
                          figsize: tuple = (10, 6),
                          color_palette: str = 'viridis') -> plt.Figure:
    """
    Plot feature importance as horizontal bar chart.
    
    Args:
        importance_dict: Dictionary of feature names and importance scores
        title: Plot title
        max_features: Maximum number of features to display
        figsize: Figure size
        color_palette: Color palette to use
        
    Returns:
        Matplotlib figure
    """
    if not importance_dict:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, 'No feature importance data', 
                horizontalalignment='center', verticalalignment='center')
        ax.set_title(title)
        return fig
    
    # Sort by absolute importance
    sorted_items = sorted(importance_dict.items(), 
                         key=lambda x: abs(x[1]), 
                         reverse=True)[:max_features]
    
    features, importance = zip(*sorted_items)
    
    # Create plot
    fig, ax = plt.subplots(figsize=figsize)
    
    # Color bars based on positive/negative importance
    colors = [plt.cm.get_cmap(color_palette)(0.7) if imp >= 0 
             else plt.cm.get_cmap(color_palette)(0.3) for imp in importance]
    
    bars = ax.barh(range(len(features)), importance, color=colors)
    
    # Customize plot
    ax.set_yticks(range(len(features)))
    ax.set_yticklabels(features)
    ax.set_xlabel('Importance Score')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for i, (bar, imp) in enumerate(zip(bars, importance)):
        ax.text(bar.get_width() + (0.01 * max(abs(min(importance)), abs(max(importance)))),
                bar.get_y() + bar.get_height()/2,
                f'{imp:.3f}',
                ha='left' if imp >= 0 else 'right',
                va='center')
    
    plt.tight_layout()
    return fig

def save_plot(fig: plt.Figure, 
              filepath: str,
              dpi: int = 300,
              format: str = 'png',
              bbox_inches: str = 'tight'):
    """
    Save matplotlib figure to file.
    
    Args:
        fig: Matplotlib figure
        filepath: Path to save file
        dpi: Resolution
        format: File format
        bbox_inches: Bbox inches setting
    """
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filepath, dpi=dpi, format=format, bbox_inches=bbox_inches)

# Model compatibility utilities
def check_model_compatibility(model: Any) -> Dict[str, Any]:
    """
    Check model compatibility with XAI framework.
    
    Args:
        model: ML model to check
        
    Returns:
        Compatibility information
    """
    info = {
        'compatible': True,
        'issues': [],
        'warnings': [],
        'features': {
            'has_predict': False,
            'has_predict_proba': False,
            'has_decision_function': False,
            'has_feature_importances': False
        },
        'model_type': 'unknown'
    }
    
    # Check for predict method
    if hasattr(model, 'predict'):
        info['features']['has_predict'] = True
    else:
        info['compatible'] = False
        info['issues'].append("Model must have 'predict' method")
    
    # Check for predict_proba method
    if hasattr(model, 'predict_proba'):
        info['features']['has_predict_proba'] = True
    
    # Check for decision_function method
    if hasattr(model, 'decision_function'):
        info['features']['has_decision_function'] = True
    
    # Check for feature importances
    if hasattr(model, 'feature_importances_'):
        info['features']['has_feature_importances'] = True
    
    # Determine model type
    model_str = str(type(model)).lower()
    if 'sklearn' in model_str:
        info['model_type'] = 'sklearn'
    elif 'tensorflow' in model_str or 'keras' in model_str:
        info['model_type'] = 'tensorflow'
    elif 'torch' in model_str:
        info['model_type'] = 'pytorch'
    elif 'xgb' in model_str:
        info['model_type'] = 'xgboost'
    elif 'lgb' in model_str:
        info['model_type'] = 'lightgbm'
    
    # Add warnings based on model type
    if not info['features']['has_predict_proba'] and not info['features']['has_decision_function']:
        info['warnings'].append("Model doesn't support probability predictions. "
                               "Some explainability methods may have limitations.")
    
    return info

# File I/O utilities
def ensure_directory(path: Union[str, Path]):
    """
    Ensure directory exists, create if it doesn't.
    
    Args:
        path: Directory path
    """
    Path(path).mkdir(parents=True, exist_ok=True)

def get_safe_filename(filename: str) -> str:
    """
    Get safe filename by removing/replacing invalid characters.
    
    Args:
        filename: Original filename
        
    Returns:
        Safe filename
    """
    invalid_chars = '<>:"/\\|?*'
    safe_filename = filename
    for char in invalid_chars:
        safe_filename = safe_filename.replace(char, '_')
    return safe_filename

# Memory utilities
def get_memory_usage(obj: Any) -> float:
    """
    Get approximate memory usage of an object in MB.
    
    Args:
        obj: Object to measure
        
    Returns:
        Memory usage in MB
    """
    import sys
    return sys.getsizeof(obj) / (1024 * 1024)

# Progress tracking utilities
class ProgressTracker:
    """Simple progress tracker for long-running operations."""
    
    def __init__(self, total: int, description: str = "Processing"):
        self.total = total
        self.current = 0
        self.description = description
        self.start_time = time.time()
    
    def update(self, increment: int = 1):
        """Update progress."""
        self.current += increment
        self._display_progress()
    
    def _display_progress(self):
        """Display current progress."""
        if self.total == 0:
            return
        
        progress = self.current / self.total
        elapsed = time.time() - self.start_time
        
        if progress > 0:
            eta = elapsed / progress - elapsed
            eta_str = f"ETA: {eta:.1f}s" if eta > 0 else "ETA: --"
        else:
            eta_str = "ETA: --"
        
        bar_length = 30
        filled_length = int(bar_length * progress)
        bar = '=' * filled_length + '-' * (bar_length - filled_length)
        
        print(f'\r{self.description}: [{bar}] {progress:.1%} {eta_str}', end='', flush=True)
        
        if self.current >= self.total:
            print()  # New line when complete

# Error handling utilities
class XAIError(Exception):
    """Base exception class for XAI framework errors."""
    pass

class ModelError(XAIError):
    """Error related to model operations."""
    pass

class DataError(XAIError):
    """Error related to data processing."""
    pass

class ExplanationError(XAIError):
    """Error related to explanation generation."""
    pass

def handle_exceptions(func: Callable) -> Callable:
    """
    Decorator to handle common exceptions in XAI operations.
    
    Args:
        func: Function to wrap
        
    Returns:
        Wrapped function with exception handling
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except (ValueError, TypeError) as e:
            raise DataError(f"Data error in {func.__name__}: {str(e)}")
        except AttributeError as e:
            raise ModelError(f"Model error in {func.__name__}: {str(e)}")
        except Exception as e:
            raise ExplanationError(f"Explanation error in {func.__name__}: {str(e)}")
    
    return wrapper