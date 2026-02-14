"""
Neural Network Model using Keras
"""

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
from .base_model import BaseModel
import config
import pickle


class NeuralNetModel(BaseModel):
    """
    Simple Neural Network classifier for asteroid classification using Keras
    """
    
    def __init__(self, input_dim=None):
        """
        Initialize the Neural Network model
        
        Args:
            input_dim (int): Number of input features (will be set during training if None)
        """
        super().__init__("Neural Network")
        self.input_dim = input_dim
        self.model = None
    
    def _build_model(self, input_dim):
        """
        Build the neural network architecture
        
        Args:
            input_dim (int): Number of input features
        """
        model = keras.Sequential([
            layers.Dense(64, activation='relu', input_shape=(input_dim,)),
            layers.Dropout(0.3),
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(16, activation='relu'),
            layers.Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train(self, X_train, y_train):
        """
        Train the Neural Network model
        
        Args:
            X_train: Training features
            y_train: Training labels
        """
        print(f"Training {self.model_name}...")
        
        # Get input dimension
        if hasattr(X_train, 'shape'):
            self.input_dim = X_train.shape[1]
        else:
            self.input_dim = len(X_train[0])
        
        # Build model
        self.model = self._build_model(self.input_dim)
        
        # Train model
        history = self.model.fit(
            X_train, y_train,
            epochs=config.NEURAL_NET_PARAMS['epochs'],
            batch_size=config.NEURAL_NET_PARAMS['batch_size'],
            validation_split=config.NEURAL_NET_PARAMS['validation_split'],
            verbose=config.NEURAL_NET_PARAMS['verbose']
        )
        
        self.is_trained = True
        print(f"✓ {self.model_name} training complete")
        
        return history
    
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
        
        predictions = self.model.predict(X, verbose=0)
        return (predictions > 0.5).astype(int).flatten()
    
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
        
        # Get probability for class 1
        proba_class_1 = self.model.predict(X, verbose=0).flatten()
        # Calculate probability for class 0
        proba_class_0 = 1 - proba_class_1
        
        # Return in format [prob_class_0, prob_class_1] for each sample
        return np.column_stack([proba_class_0, proba_class_1])
    
    def save(self, path):
        """
        Save the trained model to disk
        
        Args:
            path (str): Path to save the model
        """
        if not self.is_trained:
            raise ValueError(f"Model {self.model_name} is not trained yet")
        
        # For Keras models, save as .h5 or .keras format
        keras_path = path.replace('.pkl', '.keras')
        self.model.save(keras_path)
        
        # Save input_dim separately
        metadata = {'input_dim': self.input_dim}
        with open(path, 'wb') as f:
            pickle.dump(metadata, f)
        
        print(f"✓ {self.model_name} saved to {keras_path}")
    
    def load(self, path):
        """
        Load a trained model from disk
        
        Args:
            path (str): Path to load the model from
        """
        keras_path = path.replace('.pkl', '.keras')
        
        # Load the Keras model
        self.model = keras.models.load_model(keras_path)
        
        # Load metadata
        with open(path, 'rb') as f:
            metadata = pickle.load(f)
        self.input_dim = metadata['input_dim']
        
        self.is_trained = True
        print(f"✓ {self.model_name} loaded from {keras_path}")
