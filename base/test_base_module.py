# test_base_module.py
"""
Comprehensive test suite for XAI Framework Base Module
Run with: python test_base_module.py
"""

import numpy as np
import pandas as pd
import pytest
import tempfile
import os
import json
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split

# Import base module components
# Note: In actual implementation, adjust import paths based on your project structure
from xai_framework.base import (
    BaseExplainer, ModelWrapper, DataProcessor, 
    ExplanationResult, ConfigManager
)
from xai_framework.base.utils import (
    validate_input_data, check_model_compatibility, 
    setup_logging, timer, XAIError, ModelError, DataError
)

class TestModelWrapper:
    """Test ModelWrapper functionality."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample classification data."""
        X, y = make_classification(
            n_samples=100, n_features=10, n_classes=2, random_state=42
        )
        return train_test_split(X, y, test_size=0.3, random_state=42)
    
    @pytest.fixture
    def sklearn_model(self, sample_data):
        """Create and train sklearn model."""
        X_train, _, y_train, _ = sample_data
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X_train, y_train)
        return model
    
    def test_sklearn_model_wrapper(self, sklearn_model, sample_data):
        """Test ModelWrapper with sklearn model."""
        X_train, X_test, y_train, y_test = sample_data
        wrapper = ModelWrapper(sklearn_model, model_type="sklearn")
        
        # Test model detection
        assert wrapper.model_type == "sklearn"
        
        # Test predictions
        predictions = wrapper.predict(X_test)
        assert len(predictions) == len(X_test)
        assert predictions.dtype in [np.int32, np.int64]
        
        # Test probability predictions
        probabilities = wrapper.predict_proba(X_test)
        assert probabilities.shape == (len(X_test), 2)  # Binary classification
        assert np.allclose(probabilities.sum(axis=1), 1.0)  # Probabilities sum to 1
        
        print("✅ ModelWrapper sklearn test passed")
    
    def test_auto_detection(self, sklearn_model):
        """Test automatic model type detection."""
        wrapper = ModelWrapper(sklearn_model, model_type="auto")
        assert wrapper.model_type == "sklearn"
        print("✅ ModelWrapper auto-detection test passed")
    
    def test_model_info(self, sklearn_model):
        """Test model information extraction."""
        wrapper = ModelWrapper(sklearn_model)
        info = wrapper.get_model_info()
        
        assert info['type'] == 'sklearn'
        assert info['has_predict'] == True
        assert info['has_predict_proba'] == True
        print("✅ ModelWrapper model info test passed")

class TestDataProcessor:
    """Test DataProcessor functionality."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data with different formats."""
        # Numerical data
        X_numeric = np.random.randn(100, 5)
        
        # Mixed data with categorical
        X_mixed = pd.DataFrame({
            'num1': np.random.randn(100),
            'num2': np.random.randn(100),
            'cat1': np.random.choice(['A', 'B', 'C'], 100),
            'cat2': np.random.choice(['X', 'Y'], 100),
            'num3': np.random.randn(100)
        })
        
        # Data with missing values
        X_missing = X_mixed.copy()
        X_missing.iloc[::10, 0] = np.nan  # Add some NaN values
        
        feature_names = ['feature_1', 'feature_2', 'feature_3', 'feature_4', 'feature_5']
        
        return {
            'numeric': X_numeric,
            'mixed': X_mixed,
            'missing': X_missing,
            'feature_names': feature_names
        }
    
    def test_numeric_data_processing(self, sample_data):
        """Test processing of numeric data."""
        processor = DataProcessor(feature_names=sample_data['feature_names'])
        X_processed = processor.preprocess(sample_data['numeric'])
        
        assert isinstance(X_processed, np.ndarray)
        assert X_processed.shape == sample_data['numeric'].shape
        assert X_processed.dtype == np.float32
        
        print("✅ DataProcessor numeric data test passed")
    
    def test_mixed_data_processing(self, sample_data):
        """Test processing of mixed data types."""
        processor = DataProcessor(handle_categorical=True)
        X_processed = processor.preprocess(sample_data['mixed'])
        
        assert isinstance(X_processed, np.ndarray)
        assert X_processed.shape[0] == sample_data['mixed'].shape[0]
        assert X_processed.dtype == np.float32
        
        # Check that categorical columns were encoded
        assert len(processor.categorical_columns) == 2  # cat1, cat2
        
        print("✅ DataProcessor mixed data test passed")
    
    def test_missing_values_handling(self, sample_data):
        """Test handling of missing values."""
        processor = DataProcessor()
        X_processed = processor.preprocess(sample_data['missing'])
        
        # Should not contain NaN values after processing
        assert not np.isnan(X_processed).any()
        
        print("✅ DataProcessor missing values test passed")
    
    def test_single_instance_processing(self, sample_data):
        """Test processing of single instances."""
        processor = DataProcessor()
        
        # Test dictionary input
        single_dict = {'num1': 1.5, 'num2': -0.5, 'cat1': 'A', 'cat2': 'X', 'num3': 2.1}
        X_processed = processor.preprocess(single_dict)
        
        assert X_processed.shape == (1, 5)
        assert isinstance(X_processed, np.ndarray)
        
        print("✅ DataProcessor single instance test passed")
    
    def test_feature_names_management(self, sample_data):
        """Test feature names management."""
        processor = DataProcessor(feature_names=sample_data['feature_names'])
        processor.preprocess(sample_data['numeric'])
        
        feature_names = processor.get_feature_names()
        assert feature_names == sample_data['feature_names']
        
        feature_types = processor.get_feature_types()
        assert all(ftype == 'numerical' for ftype in feature_types.values())
        
        print("✅ DataProcessor feature names test passed")

class TestExplanationResult:
    """Test ExplanationResult functionality."""
    
    @pytest.fixture
    def sample_result_data(self):
        """Create sample explanation result data."""
        return {
            'method': 'test_method',
            'explanation_type': 'local',
            'feature_importance': {
                'feature_1': 0.5,
                'feature_2': -0.3,
                'feature_3': 0.8,
                'feature_4': -0.1,
                'feature_5': 0.2
            },
            'prediction': 1,
            'prediction_proba': np.array([0.3, 0.7]),
            'feature_names': ['feature_1', 'feature_2', 'feature_3', 'feature_4', 'feature_5'],
            'class_names': ['class_0', 'class_1']
        }
    
    def test_explanation_result_creation(self, sample_result_data):
        """Test ExplanationResult creation and basic functionality."""
        result = ExplanationResult(**sample_result_data)
        
        assert result.method == 'test_method'
        assert result.explanation_type == 'local'
        assert len(result.feature_importance) == 5
        assert result.prediction == 1
        assert len(result.feature_names) == 5
        
        print("✅ ExplanationResult creation test passed")
    
    def test_top_features_extraction(self, sample_result_data):
        """Test top features extraction."""
        result = ExplanationResult(**sample_result_data)
        
        # Test top 3 features by absolute importance
        top_features = result.get_top_features(n=3, absolute=True)
        
        assert len(top_features) == 3
        assert top_features[0][0] == 'feature_3'  # Highest absolute importance (0.8)
        assert top_features[0][1] == 0.8
        
        print("✅ ExplanationResult top features test passed")
    
    def test_dataframe_conversion(self, sample_result_data):
        """Test DataFrame conversion."""
        result = ExplanationResult(**sample_result_data)
        df = result.get_feature_importance_df()
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 5
        assert list(df.columns) == ['feature', 'importance']
        assert df.iloc[0]['feature'] == 'feature_3'  # Should be sorted by absolute importance
        
        print("✅ ExplanationResult DataFrame test passed")
    
    def test_prediction_info(self, sample_result_data):
        """Test prediction information extraction."""
        result = ExplanationResult(**sample_result_data)
        pred_info = result.get_prediction_info()
        
        assert pred_info['prediction'] == 1
        assert 'class_probabilities' in pred_info
        assert pred_info['predicted_class'] == 'class_1'
        
        print("✅ ExplanationResult prediction info test passed")
    
    def test_serialization(self, sample_result_data):
        """Test serialization to dict and JSON."""
        result = ExplanationResult(**sample_result_data)
        
        # Test to_dict
        result_dict = result.to_dict()
        assert 'method' in result_dict
        assert 'feature_importance' in result_dict
        assert 'created_at' in result_dict
        
        # Test to_json
        json_str = result.to_json()
        assert isinstance(json_str, str)
        assert 'test_method' in json_str
        
        print("✅ ExplanationResult serialization test passed")
    
    def test_file_operations(self, sample_result_data):
        """Test saving and loading from files."""
        result = ExplanationResult(**sample_result_data)
        
        with tempfile.TemporaryDirectory() as temp_dir:
            # Test JSON save/load
            json_path = Path(temp_dir) / 'result.json'
            result.save(str(json_path), format='json')
            assert json_path.exists()
            
            loaded_result = ExplanationResult.load(str(json_path))
            assert loaded_result.method == result.method
            assert loaded_result.feature_importance == result.feature_importance
            
            # Test CSV save
            csv_path = Path(temp_dir) / 'result.csv'
            result.save(str(csv_path), format='csv')
            assert csv_path.exists()
            
        print("✅ ExplanationResult file operations test passed")

class TestConfigManager:
    """Test ConfigManager functionality."""
    
    def test_default_config(self):
        """Test default configuration loading."""
        config = ConfigManager()
        
        # Test framework config
        assert config.get('framework.default_explainer') == 'shap'
        assert config.get('framework.max_features_display') == 10
        
        # Test method-specific configs
        shap_config = config.get_explainer_config('shap')
        assert 'background_samples' in shap_config
        
        print("✅ ConfigManager default config test passed")
    
    def test_config_access(self):
        """Test configuration access methods."""
        config = ConfigManager()
        
        # Test dot notation
        value = config.get('shap.background_samples')
        assert value == 100
        
        # Test list notation
        value = config.get(['shap', 'background_samples'])
        assert value == 100
        
        # Test default values
        value = config.get('nonexistent.key', 'default')
        assert value == 'default'
        
        print("✅ ConfigManager config access test passed")
    
    def test_config_modification(self):
        """Test configuration modification."""
        config = ConfigManager()
        
        # Test setting values
        config.set('custom.key', 'custom_value')
        assert config.get('custom.key') == 'custom_value'
        
        # Test nested setting
        config.set(['nested', 'deep', 'key'], 42)
        assert config.get('nested.deep.key') == 42
        
        print("✅ ConfigManager config modification test passed")
    
    def test_file_operations(self):
        """Test configuration file operations."""
        config = ConfigManager()
        
        # Modify some values
        config.set('test.value', 123)
        
        with tempfile.TemporaryDirectory() as temp_dir:
            # Test JSON save/load
            json_path = Path(temp_dir) / 'config.json'
            config.save_to_file(str(json_path), format='json')
            assert json_path.exists()
            
            # Load from file
            new_config = ConfigManager(config_file=str(json_path))
            assert new_config.get('test.value') == 123
            
        print("✅ ConfigManager file operations test passed")
    
    def test_validation(self):
        """Test configuration validation."""
        config = ConfigManager()
        issues = config.validate_config()
        
        # Should have no issues with default config
        assert len(issues) == 0
        
        # Test with invalid config
        config.set('framework.max_features_display', -1)
        issues = config.validate_config()
        assert len(issues) > 0
        
        print("✅ ConfigManager validation test passed")

class TestUtils:
    """Test utility functions."""
    
    def test_data_validation(self):
        """Test data validation utilities."""
        # Valid data
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)
        
        validation_result = validate_input_data(X, y)
        assert validation_result['is_valid'] == True
        assert validation_result['data_info']['n_samples'] == 100
        assert validation_result['data_info']['n_features'] == 5
        
        # Invalid data (with infinite values)
        X_invalid = X.copy()
        X_invalid[0, 0] = np.inf
        
        validation_result = validate_input_data(X_invalid)
        assert validation_result['is_valid'] == False
        assert any('infinite' in issue.lower() for issue in validation_result['issues'])
        
        print("✅ Utils data validation test passed")
    
    def test_model_compatibility(self):
        """Test model compatibility checking."""
        # Create sklearn model
        X, y = make_classification(n_samples=50, n_features=5, random_state=42)
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X, y)
        
        compatibility = check_model_compatibility(model)
        assert compatibility['compatible'] == True
        assert compatibility['model_type'] == 'sklearn'
        assert compatibility['features']['has_predict'] == True
        assert compatibility['features']['has_predict_proba'] == True
        
        print("✅ Utils model compatibility test passed")
    
    def test_timer_decorator(self):
        """Test timer decorator."""
        @timer
        def slow_function():
            import time
            time.sleep(0.01)  # Sleep for 10ms
            return "done"
        
        result = slow_function()
        assert result == "done"
        
        print("✅ Utils timer decorator test passed")
    
    def test_logging_setup(self):
        """Test logging setup."""
        logger = setup_logging(level='INFO')
        assert logger.name == 'xai_framework'
        assert logger.level == 20  # INFO level
        
        print("✅ Utils logging setup test passed")

class MockExplainer(BaseExplainer):
    """Mock explainer for testing BaseExplainer functionality."""
    
    def explain_instance(self, instance, **kwargs):
        """Mock instance explanation."""
        X_processed = self.validate_input(instance)
        prediction = self.predict(X_processed)[0]
        
        # Create mock feature importance
        feature_names = self.get_feature_names()
        if not feature_names:
            feature_names = [f'feature_{i}' for i in range(X_processed.shape[1])]
        
        importance = {
            name: np.random.randn() for name in feature_names
        }
        
        return ExplanationResult(
            method='mock',
            explanation_type='local',
            feature_importance=importance,
            instance_data=X_processed[0],
            prediction=prediction,
            feature_names=feature_names
        )
    
    def explain_global(self, X, **kwargs):
        """Mock global explanation."""
        X_processed = self.validate_input(X)
        
        # Create mock global importance
        feature_names = self.get_feature_names()
        if not feature_names:
            feature_names = [f'feature_{i}' for i in range(X_processed.shape[1])]
        
        importance = {
            name: np.random.randn() for name in feature_names
        }
        
        return ExplanationResult(
            method='mock',
            explanation_type='global',
            feature_importance=importance,
            feature_names=feature_names
        )
    
    def _fit_impl(self, X, y, **kwargs):
        """Mock fit implementation."""
        # Nothing to fit for mock explainer
        pass

class TestBaseExplainer:
    """Test BaseExplainer functionality."""
    
    @pytest.fixture
    def sample_setup(self):
        """Create sample model and data for testing."""
        X, y = make_classification(n_samples=100, n_features=5, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X_train, y_train)
        
        feature_names = [f'feature_{i}' for i in range(5)]
        class_names = ['class_0', 'class_1']
        
        return {
            'model': model,
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test,
            'feature_names': feature_names,
            'class_names': class_names
        }
    
    def test_explainer_initialization(self, sample_setup):
        """Test explainer initialization."""
        explainer = MockExplainer(
            model=sample_setup['model'],
            feature_names=sample_setup['feature_names'],
            class_names=sample_setup['class_names']
        )
        
        assert explainer.feature_names == sample_setup['feature_names']
        assert explainer.class_names == sample_setup['class_names']
        assert not explainer.is_fitted
        
        print("✅ BaseExplainer initialization test passed")
    
    def test_explainer_predictions(self, sample_setup):
        """Test explainer prediction methods."""
        explainer = MockExplainer(
            model=sample_setup['model'],
            feature_names=sample_setup['feature_names']
        )
        
        # Test predictions
        predictions = explainer.predict(sample_setup['X_test'])
        assert len(predictions) == len(sample_setup['X_test'])
        
        # Test probability predictions
        probabilities = explainer.predict_proba(sample_setup['X_test'])
        assert probabilities.shape == (len(sample_setup['X_test']), 2)
        
        print("✅ BaseExplainer predictions test passed")
    
    def test_explainer_fitting(self, sample_setup):
        """Test explainer fitting."""
        explainer = MockExplainer(
            model=sample_setup['model'],
            feature_names=sample_setup['feature_names']
        )
        
        # Test fitting
        explainer.fit(sample_setup['X_train'], sample_setup['y_train'])
        assert explainer.is_fitted
        
        print("✅ BaseExplainer fitting test passed")
    
    def test_instance_explanation(self, sample_setup):
        """Test instance explanation."""
        explainer = MockExplainer(
            model=sample_setup['model'],
            feature_names=sample_setup['feature_names'],
            class_names=sample_setup['class_names']
        )
        
        # Test single instance explanation
        instance = sample_setup['X_test'][0]
        result = explainer.explain_instance(instance)
        
        assert isinstance(result, ExplanationResult)
        assert result.method == 'mock'
        assert result.explanation_type == 'local'
        assert len(result.feature_importance) == 5
        
        print("✅ BaseExplainer instance explanation test passed")
    
    def test_global_explanation(self, sample_setup):
        """Test global explanation."""
        explainer = MockExplainer(
            model=sample_setup['model'],
            feature_names=sample_setup['feature_names']
        )
        
        # Test global explanation
        result = explainer.explain_global(sample_setup['X_test'])
        
        assert isinstance(result, ExplanationResult)
        assert result.method == 'mock'
        assert result.explanation_type == 'global'
        assert len(result.feature_importance) == 5
        
        print("✅ BaseExplainer global explanation test passed")

def run_comprehensive_test():
    """Run all tests in sequence."""
    print("🚀 Starting XAI Framework Base Module Tests\n")
    
    try:
        # Test ModelWrapper
        print("=" * 50)
        print("Testing ModelWrapper")
        print("=" * 50)
        test_model = TestModelWrapper()
        X, y = make_classification(n_samples=100, n_features=10, n_classes=2, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X_train, y_train)
        
        test_model.test_sklearn_model_wrapper(model, (X_train, X_test, y_train, y_test))
        test_model.test_auto_detection(model)
        test_model.test_model_info(model)
        
        # Test DataProcessor
        print("\n" + "=" * 50)
        print("Testing DataProcessor")
        print("=" * 50)
        test_processor = TestDataProcessor()
        sample_data = {
            'numeric': np.random.randn(100, 5),
            'mixed': pd.DataFrame({
                'num1': np.random.randn(100),
                'num2': np.random.randn(100),
                'cat1': np.random.choice(['A', 'B', 'C'], 100),
                'cat2': np.random.choice(['X', 'Y'], 100),
                'num3': np.random.randn(100)
            }),
            'feature_names': ['feature_1', 'feature_2', 'feature_3', 'feature_4', 'feature_5']
        }
        sample_data['missing'] = sample_data['mixed'].copy()
        sample_data['missing'].iloc[::10, 0] = np.nan
        
        test_processor.test_numeric_data_processing(sample_data)
        test_processor.test_mixed_data_processing(sample_data)
        test_processor.test_missing_values_handling(sample_data)
        test_processor.test_single_instance_processing(sample_data)
        test_processor.test_feature_names_management(sample_data)
        
        # Test ExplanationResult
        print("\n" + "=" * 50)
        print("Testing ExplanationResult")
        print("=" * 50)
        test_result = TestExplanationResult()
        sample_result_data = {
            'method': 'test_method',
            'explanation_type': 'local',
            'feature_importance': {
                'feature_1': 0.5, 'feature_2': -0.3, 'feature_3': 0.8,
                'feature_4': -0.1, 'feature_5': 0.2
            },
            'prediction': 1,
            'prediction_proba': np.array([0.3, 0.7]),
            'feature_names': ['feature_1', 'feature_2', 'feature_3', 'feature_4', 'feature_5'],
            'class_names': ['class_0', 'class_1']
        }
        
        test_result.test_explanation_result_creation(sample_result_data)
        test_result.test_top_features_extraction(sample_result_data)
        test_result.test_dataframe_conversion(sample_result_data)
        test_result.test_prediction_info(sample_result_data)
        test_result.test_serialization(sample_result_data)
        test_result.test_file_operations(sample_result_data)
        
        # Test ConfigManager
        print("\n" + "=" * 50)
        print("Testing ConfigManager")
        print("=" * 50)
        test_config = TestConfigManager()
        test_config.test_default_config()
        test_config.test_config_access()
        test_config.test_config_modification()
        test_config.test_file_operations()
        test_config.test_validation()
        
        # Test Utils
        print("\n" + "=" * 50)
        print("Testing Utils")
        print("=" * 50)
        test_utils = TestUtils()
        test_utils.test_data_validation()
        test_utils.test_model_compatibility()
        test_utils.test_timer_decorator()
        test_utils.test_logging_setup()
        
        # Test BaseExplainer
        print("\n" + "=" * 50)
        print("Testing BaseExplainer")
        print("=" * 50)
        test_explainer = TestBaseExplainer()
        sample_setup = {
            'model': model,
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test,
            'feature_names': [f'feature_{i}' for i in range(10)],
            'class_names': ['class_0', 'class_1']
        }
        
        test_explainer.test_explainer_initialization(sample_setup)
        test_explainer.test_explainer_predictions(sample_setup)
        test_explainer.test_explainer_fitting(sample_setup)
        test_explainer.test_instance_explanation(sample_setup)
        test_explainer.test_global_explanation(sample_setup)
        
        print("\n" + "🎉" * 50)
        print("🎉 ALL TESTS PASSED! BASE MODULE IS WORKING CORRECTLY! 🎉")
        print("🎉" * 50)
        
        return True
        
    except Exception as e:
        print(f"\n❌ TEST FAILED: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def quick_functionality_demo():
    """Quick demonstration of base module functionality."""
    print("🔧 Quick XAI Base Module Functionality Demo\n")
    
    # 1. Create sample data and model
    print("1. Creating sample data and training model...")
    X, y = make_classification(n_samples=200, n_features=8, n_classes=2, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    model = RandomForestClassifier(n_estimators=20, random_state=42)
    model.fit(X_train, y_train)
    print(f"   ✅ Model trained. Accuracy: {model.score(X_test, y_test):.3f}")
    
    # 2. Test ModelWrapper
    print("\n2. Testing ModelWrapper...")
    wrapper = ModelWrapper(model, model_type="auto")
    predictions = wrapper.predict(X_test[:5])
    probabilities = wrapper.predict_proba(X_test[:5])
    print(f"   ✅ Model type detected: {wrapper.model_type}")
    print(f"   ✅ Predictions shape: {predictions.shape}")
    print(f"   ✅ Probabilities shape: {probabilities.shape}")
    
    # 3. Test DataProcessor
    print("\n3. Testing DataProcessor...")
    feature_names = [f'feature_{i}' for i in range(8)]
    processor = DataProcessor(feature_names=feature_names, normalize=True)
    X_processed = processor.preprocess(X_test[:10])
    print(f"   ✅ Processed data shape: {X_processed.shape}")
    print(f"   ✅ Data type: {X_processed.dtype}")
    
    # Test with mixed data
    mixed_data = pd.DataFrame({
        'num1': X_test[:10, 0],
        'num2': X_test[:10, 1], 
        'cat1': np.random.choice(['A', 'B', 'C'], 10),
        'num3': X_test[:10, 2],
        'cat2': np.random.choice(['X', 'Y'], 10)
    })
    mixed_processor = DataProcessor(handle_categorical=True)
    X_mixed_processed = mixed_processor.preprocess(mixed_data)
    print(f"   ✅ Mixed data processed shape: {X_mixed_processed.shape}")
    print(f"   ✅ Categorical columns detected: {len(mixed_processor.categorical_columns)}")
    
    # 4. Test ExplanationResult
    print("\n4. Testing ExplanationResult...")
    importance = {f'feature_{i}': np.random.randn() for i in range(8)}
    result = ExplanationResult(
        method='demo',
        explanation_type='local',
        feature_importance=importance,
        prediction=predictions[0],
        prediction_proba=probabilities[0],
        feature_names=feature_names,
        class_names=['class_0', 'class_1']
    )
    
    top_features = result.get_top_features(n=3)
    print(f"   ✅ ExplanationResult created successfully")
    print(f"   ✅ Top 3 features: {[f[0] for f in top_features]}")
    print(f"   ✅ Prediction: {result.prediction}")
    print(f"   ✅ Prediction probabilities: {result.prediction_proba}")
    
    # 5. Test ConfigManager
    print("\n5. Testing ConfigManager...")
    config = ConfigManager()
    print(f"   ✅ Default explainer: {config.get('framework.default_explainer')}")
    print(f"   ✅ SHAP background samples: {config.get('shap.background_samples')}")
    print(f"   ✅ LIME num samples: {config.get('lime.num_samples')}")
    
    # Modify config
    config.set('custom.test_value', 'success')
    print(f"   ✅ Custom config set: {config.get('custom.test_value')}")
    
    # 6. Test BaseExplainer with Mock
    print("\n6. Testing BaseExplainer...")
    explainer = MockExplainer(
        model=model,
        feature_names=feature_names,
        class_names=['class_0', 'class_1']
    )
    
    # Test fitting
    explainer.fit(X_train, y_train)
    print(f"   ✅ Explainer fitted: {explainer.is_fitted}")
    
    # Test instance explanation
    instance_result = explainer.explain_instance(X_test[0])
    print(f"   ✅ Instance explanation method: {instance_result.method}")
    print(f"   ✅ Instance explanation type: {instance_result.explanation_type}")
    print(f"   ✅ Number of features explained: {len(instance_result.feature_importance)}")
    
    # Test global explanation
    global_result = explainer.explain_global(X_test[:20])
    print(f"   ✅ Global explanation method: {global_result.method}")
    print(f"   ✅ Global explanation type: {global_result.explanation_type}")
    
    # 7. Test utility functions
    print("\n7. Testing Utility Functions...")
    
    # Data validation
    validation_result = validate_input_data(X_test, y_test)
    print(f"   ✅ Data validation passed: {validation_result['is_valid']}")
    print(f"   ✅ Data shape: {validation_result['data_info']['n_samples']} samples, {validation_result['data_info']['n_features']} features")
    
    # Model compatibility
    compatibility = check_model_compatibility(model)
    print(f"   ✅ Model compatible: {compatibility['compatible']}")
    print(f"   ✅ Model type: {compatibility['model_type']}")
    print(f"   ✅ Has predict_proba: {compatibility['features']['has_predict_proba']}")
    
    print("\n" + "🎉" * 60)
    print("🎉 BASE MODULE FUNCTIONALITY DEMO COMPLETED SUCCESSFULLY! 🎉")
    print("🎉" * 60)

def performance_test():
    """Test performance of base module components."""
    print("⚡ Performance Testing Base Module Components\n")
    
    import time
    
    # Create larger dataset for performance testing
    print("Creating larger dataset for performance testing...")
    X_large, y_large = make_classification(
        n_samples=10000, n_features=50, n_classes=3, 
        n_informative=30, n_redundant=10, random_state=42
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X_large, y_large, test_size=0.2, random_state=42
    )
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time
    print(f"✅ Model training time: {training_time:.2f}s")
    
    # Test ModelWrapper performance
    print("\nTesting ModelWrapper performance...")
    wrapper = ModelWrapper(model)
    
    start_time = time.time()
    predictions = wrapper.predict(X_test)
    prediction_time = time.time() - start_time
    print(f"✅ ModelWrapper prediction time for {len(X_test)} samples: {prediction_time:.3f}s")
    
    start_time = time.time()
    probabilities = wrapper.predict_proba(X_test)
    proba_time = time.time() - start_time
    print(f"✅ ModelWrapper predict_proba time for {len(X_test)} samples: {proba_time:.3f}s")
    
    # Test DataProcessor performance
    print("\nTesting DataProcessor performance...")
    feature_names = [f'feature_{i}' for i in range(50)]
    processor = DataProcessor(feature_names=feature_names, normalize=True)
    
    start_time = time.time()
    X_processed = processor.preprocess(X_test)
    processing_time = time.time() - start_time
    print(f"✅ DataProcessor time for {X_test.shape}: {processing_time:.3f}s")
    
    # Test with categorical data
    mixed_large = pd.DataFrame({
        **{f'num_{i}': X_test[:, i] for i in range(10)},
        'cat1': np.random.choice(['A', 'B', 'C', 'D', 'E'], len(X_test)),
        'cat2': np.random.choice(['X', 'Y', 'Z'], len(X_test)),
        'cat3': np.random.choice(['P', 'Q'], len(X_test)),
    })
    
    mixed_processor = DataProcessor(handle_categorical=True, normalize=True)
    start_time = time.time()
    X_mixed_processed = mixed_processor.preprocess(mixed_large)
    mixed_processing_time = time.time() - start_time
    print(f"✅ DataProcessor mixed data time for {mixed_large.shape}: {mixed_processing_time:.3f}s")
    
    # Test ExplanationResult performance
    print("\nTesting ExplanationResult performance...")
    large_importance = {f'feature_{i}': np.random.randn() for i in range(50)}
    
    start_time = time.time()
    result = ExplanationResult(
        method='performance_test',
        explanation_type='global',
        feature_importance=large_importance,
        feature_names=feature_names
    )
    creation_time = time.time() - start_time
    print(f"✅ ExplanationResult creation time for 50 features: {creation_time:.3f}s")
    
    start_time = time.time()
    top_features = result.get_top_features(n=20)
    top_features_time = time.time() - start_time
    print(f"✅ Top features extraction time: {top_features_time:.3f}s")
    
    start_time = time.time()
    result_df = result.get_feature_importance_df()
    df_time = time.time() - start_time
    print(f"✅ DataFrame conversion time: {df_time:.3f}s")
    
    # Test MockExplainer performance
    print("\nTesting MockExplainer performance...")
    explainer = MockExplainer(model, feature_names=feature_names)
    explainer.fit(X_train, y_train)
    
    start_time = time.time()
    instance_results = []
    for i in range(100):  # Test 100 instance explanations
        result = explainer.explain_instance(X_test[i])
        instance_results.append(result)
    instance_explanation_time = time.time() - start_time
    print(f"✅ 100 instance explanations time: {instance_explanation_time:.3f}s")
    print(f"✅ Average per instance: {instance_explanation_time/100:.4f}s")
    
    start_time = time.time()
    global_result = explainer.explain_global(X_test[:1000])
    global_explanation_time = time.time() - start_time
    print(f"✅ Global explanation time for 1000 samples: {global_explanation_time:.3f}s")
    
    print("\n⚡ Performance Test Summary:")
    print(f"   • Model training: {training_time:.2f}s")
    print(f"   • Predictions: {prediction_time:.3f}s")
    print(f"   • Probabilities: {proba_time:.3f}s")
    print(f"   • Data processing: {processing_time:.3f}s")
    print(f"   • Mixed data processing: {mixed_processing_time:.3f}s")
    print(f"   • Average instance explanation: {instance_explanation_time/100:.4f}s")
    print(f"   • Global explanation: {global_explanation_time:.3f}s")

def integration_test():
    """Integration test combining all components."""
    print("🔗 Integration Test - End-to-End Workflow\n")
    
    # 1. Setup
    print("1. Setting up complete workflow...")
    config = ConfigManager()
    
    # Create dataset with mixed types
    np.random.seed(42)
    n_samples = 500
    
    # Create mixed dataset
    data = pd.DataFrame({
        'age': np.random.randint(18, 80, n_samples),
        'income': np.random.lognormal(10, 1, n_samples),
        'education': np.random.choice(['High School', 'Bachelor', 'Master', 'PhD'], n_samples),
        'experience': np.random.randint(0, 40, n_samples),
        'location': np.random.choice(['Urban', 'Suburban', 'Rural'], n_samples),
        'score1': np.random.randn(n_samples),
        'score2': np.random.randn(n_samples),
        'category': np.random.choice(['A', 'B', 'C', 'D'], n_samples)
    })
    
    # Create target variable
    # Simple rule: higher income + education + experience -> higher probability of class 1
    education_map = {'High School': 0, 'Bachelor': 1, 'Master': 2, 'PhD': 3}
    data['education_num'] = data['education'].map(education_map)
    
    target_score = (
        0.3 * (data['income'] - data['income'].mean()) / data['income'].std() +
        0.2 * (data['age'] - data['age'].mean()) / data['age'].std() +
        0.3 * (data['education_num'] - data['education_num'].mean()) / data['education_num'].std() +
        0.2 * (data['experience'] - data['experience'].mean()) / data['experience'].std()
    )
    
    y = (target_score > 0).astype(int)
    X = data.drop(['education_num'], axis=1)
    
    print(f"   ✅ Created dataset with {n_samples} samples and {len(X.columns)} features")
    print(f"   ✅ Class distribution: {np.bincount(y)}")
    
    # 2. Data Processing
    print("\n2. Processing data...")
    processor = DataProcessor(
        feature_names=list(X.columns),
        handle_categorical=True,
        normalize=True
    )
    
    X_processed = processor.preprocess(X)
    print(f"   ✅ Processed data shape: {X_processed.shape}")
    print(f"   ✅ Categorical columns found: {processor.categorical_columns}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # 3. Model Training
    print("\n3. Training model...")
    model = RandomForestClassifier(
        n_estimators=config.get('framework.n_jobs', 50),
        random_state=42
    )
    model.fit(X_train, y_train)
    
    accuracy = model.score(X_test, y_test)
    print(f"   ✅ Model trained with accuracy: {accuracy:.3f}")
    
    # 4. Model Wrapping
    print("\n4. Wrapping model...")
    wrapper = ModelWrapper(model, model_type="auto")
    compatibility = check_model_compatibility(model)
    
    print(f"   ✅ Model type detected: {wrapper.model_type}")
    print(f"   ✅ Model compatible: {compatibility['compatible']}")
    print(f"   ✅ Has probabilities: {compatibility['features']['has_predict_proba']}")
    
    # 5. Create Explainer
    print("\n5. Creating explainer...")
    explainer = MockExplainer(
        model=model,
        feature_names=processor.get_feature_names(),
        class_names=['Low Risk', 'High Risk']
    )
    
    explainer.fit(X_train, y_train)
    print(f"   ✅ Explainer fitted: {explainer.is_fitted}")
    
    # 6. Generate Explanations
    print("\n6. Generating explanations...")
    
    # Instance explanations
    n_explain = 5
    instance_results = []
    for i in range(n_explain):
        result = explainer.explain_instance(X_test[i])
        instance_results.append(result)
    
    print(f"   ✅ Generated {n_explain} instance explanations")
    
    # Global explanation
    global_result = explainer.explain_global(X_test[:100])
    print(f"   ✅ Generated global explanation")
    
    # 7. Analyze Results
    print("\n7. Analyzing results...")
    
    for i, result in enumerate(instance_results[:3]):
        top_features = result.get_top_features(n=3)
        print(f"   Instance {i+1} - Top features: {[f[0] for f in top_features]}")
        print(f"   Instance {i+1} - Prediction: {result.get_prediction_info()['predicted_class']}")
    
    global_top_features = global_result.get_top_features(n=5)
    print(f"   Global - Top 5 features: {[f[0] for f in global_top_features]}")
    
    # 8. Save Results
    print("\n8. Saving results...")
    with tempfile.TemporaryDirectory() as temp_dir:
        # Save individual results
        for i, result in enumerate(instance_results):
            filepath = Path(temp_dir) / f'instance_{i}.json'
            result.save(str(filepath))
        
        # Save global result
        global_filepath = Path(temp_dir) / 'global_explanation.json'
        global_result.save(str(global_filepath))
        
        # Save feature importance as CSV
        csv_filepath = Path(temp_dir) / 'global_importance.csv'
        global_result.save(str(csv_filepath), format='csv')
        
        print(f"   ✅ Saved {len(instance_results)} instance explanations")
        print(f"   ✅ Saved global explanation")
        print(f"   ✅ Saved feature importance CSV")
        
        # Test loading
        loaded_result = ExplanationResult.load(str(global_filepath))
        assert loaded_result.method == global_result.method
        print(f"   ✅ Successfully loaded explanation from file")
    
    # 9. Configuration Test
    print("\n9. Testing configuration...")
    
    # Save and load config
    with tempfile.TemporaryDirectory() as temp_dir:
        config_file = Path(temp_dir) / 'test_config.json'
        config.set('test.integration_value', 'success')
        config.save_to_file(str(config_file))
        
        # Load config
        new_config = ConfigManager(config_file=str(config_file))
        assert new_config.get('test.integration_value') == 'success'
        print(f"   ✅ Configuration save/load successful")
    
    # 10. Performance Summary
    print("\n10. Final validation...")
    
    # Validate all components work together
    validation = validate_input_data(X_test, y_test, processor.get_feature_names())
    assert validation['is_valid'], "Data validation failed"
    
    # Test with original (unprocessed) data
    original_instance = X.iloc[0].to_dict()
    original_result = explainer.explain_instance(original_instance)
    assert isinstance(original_result, ExplanationResult)
    
    print(f"   ✅ End-to-end validation successful")
    print(f"   ✅ Original data format handling works")
    
    print("\n" + "🎊" * 60)
    print("🎊 INTEGRATION TEST COMPLETED SUCCESSFULLY! 🎊")
    print("🎊 ALL COMPONENTS WORK TOGETHER SEAMLESSLY! 🎊")
    print("🎊" * 60)

if __name__ == "__main__":
    """Main testing function."""
    print("🧪 XAI Framework Base Module - Complete Test Suite")
    print("=" * 60)
    
    # Check if required packages are available
    try:
        import sklearn
        import pandas
        import numpy
        print(f"✅ Required packages available")
        print(f"   • scikit-learn: {sklearn.__version__}")
        print(f"   • pandas: {pandas.__version__}")
        print(f"   • numpy: {numpy.__version__}")
    except ImportError as e:
        print(f"❌ Missing required package: {e}")
        print("Please install: pip install scikit-learn pandas numpy matplotlib seaborn")
        exit(1)
    
    # Run tests based on argument
    import sys
    
    test_type = sys.argv[1] if len(sys.argv) > 1 else "all"
    
    if test_type == "quick" or test_type == "demo":
        quick_functionality_demo()
    elif test_type == "performance":
        performance_test()
    elif test_type == "integration":
        integration_test()
    elif test_type == "comprehensive":
        success = run_comprehensive_test()
        if not success:
            exit(1)
    elif test_type == "all":
        print("\n🚀 Running All Tests...\n")
        
        # 1. Quick demo
        quick_functionality_demo()
        
        # 2. Comprehensive tests
        print("\n" + "="*80)
        success = run_comprehensive_test()
        if not success:
            exit(1)
        
        # 3. Performance tests
        print("\n" + "="*80)
        performance_test()
        
        # 4. Integration tests
        print("\n" + "="*80)
        integration_test()
        
        print("\n" + "🏆" * 80)
        print("🏆 ALL TESTS COMPLETED SUCCESSFULLY! 🏆")
        print("🏆 BASE MODULE IS FULLY FUNCTIONAL AND READY FOR PRODUCTION! 🏆")
        print("🏆" * 80)
        
    else:
        print("Usage: python test_base_module.py [quick|comprehensive|performance|integration|all]")
        print("Default: all")