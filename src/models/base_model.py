"""
Base model class - Abstract class for all ML models
"""

from abc import ABC, abstractmethod
import pickle
import os


class BaseModel(ABC):
    """
    Abstract base class for all machine learning models
    Defines the interface that all models must implement
    """
    
    def __init__(self, model_name):
        """
        Initialize the base model
        
        Args:
            model_name (str): Name of the model
        """
        self.model_name = model_name
        self.model = None
        self.is_trained = False
    
    @abstractmethod
    def train(self, X_train, y_train):
        """
        Train the model
        
        Args:
            X_train: Training features
            y_train: Training labels
        """
        pass
    
    @abstractmethod
    def predict(self, X):
        """
        Make predictions
        
        Args:
            X: Features to predict
            
        Returns:
            array: Predicted labels
        """
        pass
    
    @abstractmethod
    def predict_proba(self, X):
        """
        Predict class probabilities
        
        Args:
            X: Features to predict
            
        Returns:
            array: Predicted probabilities for each class
        """
        pass
    
    def save(self, path):
        """
        Save the trained model to disk
        
        Args:
            path (str): Path to save the model
        """
        if not self.is_trained:
            raise ValueError(f"Model {self.model_name} is not trained yet")
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        with open(path, 'wb') as f:
            pickle.dump(self.model, f)
        
        print(f"✓ {self.model_name} saved to {path}")
    
    def load(self, path):
        """
        Load a trained model from disk
        
        Args:
            path (str): Path to load the model from
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found at {path}")
        
        with open(path, 'rb') as f:
            self.model = pickle.load(f)
        
        self.is_trained = True
        print(f"✓ {self.model_name} loaded from {path}")
    
    def get_model_name(self):
        """
        Get the name of the model
        
        Returns:
            str: Model name
        """
        return self.model_name
    
    def __str__(self):
        """String representation of the model"""
        return f"{self.model_name} (Trained: {self.is_trained})"
    
    def __repr__(self):
        """Official string representation"""
        return self.__str__()
