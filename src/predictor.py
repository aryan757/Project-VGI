"""
Predictor class for loading models and making predictions
"""

import pandas as pd
import numpy as np
import pickle
import config
from .models.base_model import BaseModel
from .preprocessor import Preprocessor


class Predictor:
    """
    Class to load trained models and make predictions on new data
    """
    
    def __init__(self, model_path=None, scaler_path=None):
        """
        Initialize the Predictor
        
        Args:
            model_path (str): Path to the saved model (default: config.BEST_MODEL_PATH)
            scaler_path (str): Path to the saved scaler (default: config.SCALER_PATH)
        """
        self.model_path = model_path or config.BEST_MODEL_PATH
        self.scaler_path = scaler_path or config.SCALER_PATH
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.preprocessor = Preprocessor()
    
    def load_model(self, model_path=None):
        """
        Load a trained model from disk
        
        Args:
            model_path (str): Path to the model file (optional)
        """
        path = model_path or self.model_path
        
        try:
            with open(path, 'rb') as f:
                self.model = pickle.load(f)
            print(f"✓ Model loaded from {path}")
        except Exception as e:
            print(f"✗ Error loading model: {str(e)}")
            raise
    
    def load_scaler(self, scaler_path=None):
        """
        Load the fitted scaler from disk
        
        Args:
            scaler_path (str): Path to the scaler file (optional)
        """
        path = scaler_path or self.scaler_path
        
        try:
            with open(path, 'rb') as f:
                self.scaler = pickle.load(f)
            print(f"✓ Scaler loaded from {path}")
        except Exception as e:
            print(f"✗ Error loading scaler: {str(e)}")
            raise
    
    def load_all(self):
        """
        Load both model and scaler
        """
        self.load_model()
        self.load_scaler()
    
    def preprocess_input(self, X):
        """
        Preprocess input data (scale features)
        
        Args:
            X: Input features (DataFrame or array)
            
        Returns:
            Scaled features
        """
        if self.scaler is None:
            raise ValueError("Scaler not loaded. Call load_scaler() first.")
        
        # Convert to DataFrame if needed
        if isinstance(X, dict):
            X = pd.DataFrame([X])
        elif isinstance(X, list):
            X = pd.DataFrame(X)
            
        # Apply the same preprocessing steps as training (cleaning, bool->int, numeric selection)
        X = self.preprocessor.preprocess_features(X)
        
        # Align features with scaler
        if hasattr(self.scaler, 'feature_names_in_'):
            expected_features = self.scaler.feature_names_in_
            
            # Add missing features (init with 0)
            missing_cols = set(expected_features) - set(X.columns)
            if missing_cols:
                for col in missing_cols:
                    X[col] = 0.0
            
            # Reorder and select only expected columns
            X = X[expected_features]
        
        # Scale features
        # Note: input must have same columns as training data
        X_scaled = self.scaler.transform(X)
        
        return X_scaled
    
    def predict_single(self, features):
        """
        Make a prediction for a single asteroid
        
        Args:
            features (dict or array): Features of the asteroid
            
        Returns:
            dict: Prediction result with class and probability
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # Preprocess input
        X_scaled = self.preprocess_input(features)
        
        # Make prediction
        prediction = self.model.predict(X_scaled)[0]
        probabilities = self.model.predict_proba(X_scaled)[0]
        
        result = {
            'hazardous': int(prediction),
            'probability': float(probabilities[1]),  # Probability of being hazardous
            'confidence': float(max(probabilities))  # Confidence in the prediction
        }
        
        return result
    
    def predict_batch(self, features_list):
        """
        Make predictions for multiple asteroids
        
        Args:
            features_list (list or DataFrame): List of feature dictionaries or DataFrame
            
        Returns:
            list: List of prediction results
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # Preprocess input
        X_scaled = self.preprocess_input(features_list)
        
        # Make predictions
        predictions = self.model.predict(X_scaled)
        probabilities = self.model.predict_proba(X_scaled)
        
        results = []
        for i in range(len(predictions)):
            result = {
                'hazardous': int(predictions[i]),
                'probability': float(probabilities[i][1]),
                'confidence': float(max(probabilities[i]))
            }
            results.append(result)
        
        return results
    
    def predict_from_dataframe(self, df):
        """
        Make predictions from a pandas DataFrame
        
        Args:
            df (pd.DataFrame): DataFrame with asteroid features
            
        Returns:
            pd.DataFrame: Original DataFrame with predictions added
        """
        results = self.predict_batch(df)
        
        # Add predictions to DataFrame
        df_copy = df.copy()
        df_copy['predicted_hazardous'] = [r['hazardous'] for r in results]
        df_copy['hazard_probability'] = [r['probability'] for r in results]
        df_copy['confidence'] = [r['confidence'] for r in results]
        
        return df_copy


if __name__ == "__main__":
    # Test the Predictor
    predictor = Predictor()
    
    # Load model and scaler
    predictor.load_all()
    
    # Example prediction (you'll need to provide actual feature values)
    example_features = {
        'feature1': 0.5,
        'feature2': 1.2,
        # ... add all required features
    }
    
    result = predictor.predict_single(example_features)
    print(f"Prediction: {result}")
