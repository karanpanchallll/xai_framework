"""
Configuration management for XAI framework
"""

import json
import os
from typing import Any, Dict, Optional, Union,List
import yaml
from pathlib import Path

class ConfigManager:
    """
    Handle configuration and settings for the XAI framework.
    
    Supports JSON and YAML configuration files, environment variables,
    and programmatic configuration.
    """
    
    DEFAULT_CONFIG = {
        'framework': {
            'version': '1.0.0',
            'default_explainer': 'shap',
            'max_features_display': 10,
            'parallel_processing': True,
            'n_jobs': -1
        },
        'shap': {
            'background_samples': 100,
            'max_evals': 500,
            'check_additivity': False
        },
        'lime': {
            'num_features': 10,
            'num_samples': 5000,
            'distance_metric': 'euclidean',
            'model_regressor': None
        },
        'counterfactuals': {
            'max_iterations': 100,
            'distance_threshold': 0.1,
            'diversity_weight': 0.1,
            'sparsity_weight': 0.1
        },
        'visualization': {
            'figure_size': (10, 6),
            'color_palette': 'viridis',
            'save_format': 'png',
            'dpi': 300
        },
        'logging': {
            'level': 'INFO',
            'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            'file': None,
            'console': True
        },
        'output': {
            'save_explanations': False,
            'output_directory': './xai_outputs',
            'file_format': 'json'
        }
    }
    
    def __init__(self, 
                 config_file: Optional[str] = None,
                 config_dict: Optional[Dict[str, Any]] = None,
                 use_env_vars: bool = True):
        """
        Initialize configuration manager.
        
        Args:
            config_file: Path to configuration file (JSON or YAML)
            config_dict: Configuration dictionary
            use_env_vars: Whether to override with environment variables
        """
        self.config = self.DEFAULT_CONFIG.copy()
        
        # Load from file if provided
        if config_file:
            self.load_from_file(config_file)
        
        # Update with provided dictionary
        if config_dict:
            self.update(config_dict)
        
        # Override with environment variables
        if use_env_vars:
            self.load_from_env()
        
        # Create output directory if needed
        self._ensure_output_directory()
    
    def load_from_file(self, filepath: str):
        """
        Load configuration from file.
        
        Args:
            filepath: Path to configuration file
        """
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"Configuration file not found: {filepath}")
        
        try:
            with open(filepath, 'r') as f:
                if filepath.suffix.lower() in ['.yaml', '.yml']:
                    file_config = yaml.safe_load(f)
                else:
                    file_config = json.load(f)
            
            self.update(file_config)
            
        except Exception as e:
            raise ValueError(f"Error loading configuration from {filepath}: {str(e)}")
    
    def load_from_env(self):
        """Load configuration from environment variables."""
        env_mapping = {
            'XAI_DEFAULT_EXPLAINER': ['framework', 'default_explainer'],
            'XAI_MAX_FEATURES': ['framework', 'max_features_display'],
            'XAI_PARALLEL': ['framework', 'parallel_processing'],
            'XAI_N_JOBS': ['framework', 'n_jobs'],
            'XAI_SHAP_BACKGROUND': ['shap', 'background_samples'],
            'XAI_LIME_SAMPLES': ['lime', 'num_samples'],
            'XAI_LOG_LEVEL': ['logging', 'level'],
            'XAI_OUTPUT_DIR': ['output', 'output_directory'],
            'XAI_SAVE_EXPLANATIONS': ['output', 'save_explanations']
        }
        
        for env_var, config_path in env_mapping.items():
            value = os.getenv(env_var)
            if value is not None:
                # Convert string values to appropriate types
                if value.lower() in ['true', 'false']:
                    value = value.lower() == 'true'
                elif value.isdigit():
                    value = int(value)
                elif self._is_float(value):
                    value = float(value)
                
                self.set_nested(config_path, value)
    
    def _is_float(self, value: str) -> bool:
        """Check if string represents a float."""
        try:
            float(value)
            return True
        except ValueError:
            return False
    
    def update(self, new_config: Dict[str, Any]):
        """
        Update configuration with new values.
        
        Args:
            new_config: Dictionary with new configuration values
        """
        self._deep_update(self.config, new_config)
    
    def _deep_update(self, base_dict: Dict, update_dict: Dict):
        """Recursively update nested dictionaries."""
        for key, value in update_dict.items():
            if key in base_dict and isinstance(base_dict[key], dict) and isinstance(value, dict):
                self._deep_update(base_dict[key], value)
            else:
                base_dict[key] = value
    
    def get(self, key_path: Union[str, List[str]], default: Any = None) -> Any:
        """
        Get configuration value using dot notation or list path.
        
        Args:
            key_path: Configuration key path (e.g., 'shap.background_samples' or ['shap', 'background_samples'])
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        if isinstance(key_path, str):
            keys = key_path.split('.')
        else:
            keys = key_path
        
        current = self.config
        for key in keys:
            if isinstance(current, dict) and key in current:
                current = current[key]
            else:
                return default
        
        return current
    
    def set(self, key_path: Union[str, List[str]], value: Any):
        """
        Set configuration value using dot notation or list path.
        
        Args:
            key_path: Configuration key path
            value: Value to set
        """
        if isinstance(key_path, str):
            keys = key_path.split('.')
        else:
            keys = key_path
        
        self.set_nested(keys, value)
    
    def set_nested(self, keys: List[str], value: Any):
        """
        Set nested configuration value.
        
        Args:
            keys: List of keys representing the path
            value: Value to set
        """
        current = self.config
        for key in keys[:-1]:
            if key not in current:
                current[key] = {}
            current = current[key]
        current[keys[-1]] = value
    
    def save_to_file(self, filepath: str, format: str = 'auto'):
        """
        Save configuration to file.
        
        Args:
            filepath: Path to save configuration
            format: Format to save ('json', 'yaml', or 'auto' to detect from extension)
        """
        filepath = Path(filepath)
        
        if format == 'auto':
            format = 'yaml' if filepath.suffix.lower() in ['.yaml', '.yml'] else 'json'
        
        # Ensure directory exists
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w') as f:
            if format.lower() == 'yaml':
                yaml.dump(self.config, f, default_flow_style=False, indent=2)
            else:
                json.dump(self.config, f, indent=2)
    
    def get_explainer_config(self, explainer_name: str) -> Dict[str, Any]:
        """
        Get configuration for specific explainer.
        
        Args:
            explainer_name: Name of explainer ('shap', 'lime', 'counterfactuals')
            
        Returns:
            Explainer-specific configuration
        """
        return self.get(explainer_name, {})
    
    def get_framework_config(self) -> Dict[str, Any]:
        """Get framework-level configuration."""
        return self.get('framework', {})
    
    def get_visualization_config(self) -> Dict[str, Any]:
        """Get visualization configuration."""
        return self.get('visualization', {})
    
    def get_logging_config(self) -> Dict[str, Any]:
        """Get logging configuration."""
        return self.get('logging', {})
    
    def get_output_config(self) -> Dict[str, Any]:
        """Get output configuration."""
        return self.get('output', {})
    
    def _ensure_output_directory(self):
        """Ensure output directory exists."""
        output_dir = self.get('output.output_directory', './xai_outputs')
        Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    def validate_config(self) -> List[str]:
        """
        Validate configuration and return list of issues.
        
        Returns:
            List of validation issues
        """
        issues = []
        
        # Check required keys
        required_sections = ['framework', 'shap', 'lime', 'counterfactuals', 'visualization', 'logging', 'output']
        for section in required_sections:
            if section not in self.config:
                issues.append(f"Missing required section: {section}")
        
        # Validate specific values
        max_features = self.get('framework.max_features_display')
        if max_features is not None and (not isinstance(max_features, int) or max_features < 1):
            issues.append("framework.max_features_display must be a positive integer")
        
        log_level = self.get('logging.level')
        valid_levels = ['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL']
        if log_level and log_level not in valid_levels:
            issues.append(f"logging.level must be one of: {valid_levels}")
        
        # Validate output directory is writable
        output_dir = self.get('output.output_directory')
        try:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            test_file = Path(output_dir) / '.test_write'
            test_file.touch()
            test_file.unlink()
        except Exception as e:
            issues.append(f"Output directory not writable: {output_dir} ({str(e)})")
        
        return issues
    
    def to_dict(self) -> Dict[str, Any]:
        """Get configuration as dictionary."""
        return self.config.copy()
    
    def __getitem__(self, key):
        """Allow dictionary-style access."""
        return self.get(key)
    
    def __setitem__(self, key, value):
        """Allow dictionary-style setting."""
        self.set(key, value)
    
    def __str__(self) -> str:
        """String representation of configuration."""
        return json.dumps(self.config, indent=2)
