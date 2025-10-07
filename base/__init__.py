"""
XAI Framework Base Module
Core foundation for the explainable AI framework
"""

from .base_explainer import BaseExplainer
from .model_wrapper import ModelWrapper
from .data_processor import DataProcessor
from .explanation_result import ExplanationResult
from .config_manager import ConfigManager
from .utils import *

__version__ = "1.0.0"
__all__ = [
    'BaseExplainer',
    'ModelWrapper', 
    'DataProcessor',
    'ExplanationResult',
    'ConfigManager'
]