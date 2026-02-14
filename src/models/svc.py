"""
Support Vector Classifier Model
"""

from sklearn.svm import SVC
from .base_model import BaseModel
import config


class SVCModel(BaseModel):
    """
    Support Vector Classifier for asteroid classification
    """
    
    def __init__(self):
        """Initialize the SVC model"""
        super().__init__("Support Vector Classifier")
        self.model = SVC(**config.SVC_PARAMS)
    
    def train(self, X_train, y_train):
        """
        Train the SVC model
        
        Args:
            X_train: Training features
            y_train: Training labels
        """
        print(f"Training {self.model_name}...")
        self.model.fit(X_train, y_train)
        self.is_trained = True
        print(f"✓ {self.model_name} training complete")
    
    def predict(self, X):
        """
        Make predictions
        
        Args:
            X: Features to predict
            
        Returns:
            array: Predicted labels (0 or 1)
        """
        if not self.is_trained:
            raise ValueError(f"{self.model_name} is not trained yet")
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """
        Predict class probabilities
        
        Args:
            X: Features to predict
            
        Returns:
            array: Predicted probabilities for each class
        """
        if not self.is_trained:
            raise ValueError(f"{self.model_name} is not trained yet")
        return self.model.predict_proba(X)
