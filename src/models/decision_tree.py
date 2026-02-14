"""
Decision Tree Model
"""

from sklearn.tree import DecisionTreeClassifier
from .base_model import BaseModel
import config


class DecisionTreeModel(BaseModel):
    """
    Decision Tree classifier for asteroid classification
    """
    
    def __init__(self):
        """Initialize the Decision Tree model"""
        super().__init__("Decision Tree")
        self.model = DecisionTreeClassifier(**config.DECISION_TREE_PARAMS)
    
    def train(self, X_train, y_train):
        """
        Train the Decision Tree model
        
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
