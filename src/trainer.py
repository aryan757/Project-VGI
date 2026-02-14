"""
Trainer class to train and compare all models
"""

from .models import (
    LogisticRegressionModel,
    DecisionTreeModel,
    RandomForestModel,
    XGBoostModel,
    KNNModel,
    SVCModel,
    NeuralNetModel
)
import time


class Trainer:
    """
    Class to train all models and compare their performance
    """
    
    def __init__(self):
        """Initialize the Trainer with all model classes"""
        self.models = []
        self.trained_models = []
        self.training_times = {}
        
        # Initialize all models
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize all model instances"""
        self.models = [
            LogisticRegressionModel(),
            DecisionTreeModel(),
            RandomForestModel(),
            XGBoostModel(),
            KNNModel(),
            SVCModel(),
            NeuralNetModel()
        ]
        print(f"✓ Initialized {len(self.models)} models")
    
    def train_all_models(self, X_train, y_train):
        """
        Train all models
        
        Args:
            X_train: Training features
            y_train: Training labels
            
        Returns:
            list: List of trained models
        """
        print("\n" + "="*70)
        print("TRAINING ALL MODELS")
        print("="*70 + "\n")
        
        self.trained_models = []
        
        for model in self.models:
            try:
                # Record training time
                start_time = time.time()
                model.train(X_train, y_train)
                end_time = time.time()
                
                training_time = end_time - start_time
                self.training_times[model.model_name] = training_time
                
                self.trained_models.append(model)
                print(f"  Training time: {training_time:.2f} seconds\n")
                
            except Exception as e:
                print(f"✗ Error training {model.model_name}: {str(e)}\n")
        
        print("="*70)
        print(f"✓ Successfully trained {len(self.trained_models)}/{len(self.models)} models")
        print("="*70 + "\n")
        
        return self.trained_models
    
    def get_trained_models(self):
        """
        Get all trained models
        
        Returns:
            list: List of trained models
        """
        return self.trained_models
    
    def get_model_by_name(self, model_name):
        """
        Get a specific trained model by name
        
        Args:
            model_name (str): Name of the model
            
        Returns:
            BaseModel: The requested model, or None if not found
        """
        for model in self.trained_models:
            if model.model_name == model_name:
                return model
        return None
    
    def get_training_times(self):
        """
        Get training times for all models
        
        Returns:
            dict: Dictionary of model names and their training times
        """
        return self.training_times


if __name__ == "__main__":
    # Test the Trainer
    from .data_loader import DataLoader
    from .preprocessor import Preprocessor
    
    # Load and preprocess data
    loader = DataLoader()
    data = loader.load()
    X, y = loader.get_features_and_target()
    
    preprocessor = Preprocessor()
    X_clean, y_clean = preprocessor.clean(X, y)
    X_train, X_test, y_train, y_test = preprocessor.split(X_clean, y_clean)
    X_train_scaled, X_test_scaled = preprocessor.scale()
    
    # Train all models
    trainer = Trainer()
    trained_models = trainer.train_all_models(X_train_scaled, y_train)
