"""
Preprocessor class for data cleaning, splitting, and scaling
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle
import config


class Preprocessor:
    """
    Class to handle data preprocessing: cleaning, splitting, and scaling
    """
    
    def __init__(self):
        """Initialize the Preprocessor"""
        self.scaler = StandardScaler()
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.feature_names = None
    
    def clean(self, X, y):
        """
        Clean the data: handle missing values, remove duplicates
        
        Args:
            X (pd.DataFrame): Features
            y (pd.Series): Target
            
        Returns:
            tuple: (X_clean, y_clean)
        """
        print("\n" + "="*70)
        print("DATA CLEANING")
        print("="*70)
        
        # Combine X and y for cleaning
        data = X.copy()
        data[config.TARGET_COLUMN] = y
        
        initial_shape = data.shape
        print(f"Initial shape: {initial_shape}")
        
        # Remove duplicates
        data = data.drop_duplicates()
        print(f"After removing duplicates: {data.shape} (removed {initial_shape[0] - data.shape[0]} rows)")
        
        # Handle missing values
        missing_before = data.isnull().sum().sum()
        if missing_before > 0:
            print(f"Missing values found: {missing_before}")
            # For numeric columns, fill with median
            numeric_cols = data.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                if data[col].isnull().sum() > 0:
                    data[col].fillna(data[col].median(), inplace=True)
            print("✓ Missing values filled with median")
        else:
            print("✓ No missing values found")
            
        # Convert boolean columns to integer (True/False -> 1/0)
        bool_cols = data.select_dtypes(include=['bool']).columns
        if len(bool_cols) > 0:
            for col in bool_cols:
                data[col] = data[col].astype(int)
            print(f"✓ Converted {len(bool_cols)} boolean columns to integers")
        
        # Select only numeric features
        numeric_data = data.select_dtypes(include=[np.number])
        
        # Separate X and y again
        y_clean = numeric_data[config.TARGET_COLUMN]
        X_clean = numeric_data.drop(columns=[config.TARGET_COLUMN])
        
        self.feature_names = X_clean.columns.tolist()
        
        print(f"Final shape: {X_clean.shape[0]} rows × {X_clean.shape[1]} features")
        print("="*70 + "\n")
        
        return X_clean, y_clean
    
    def preprocess_features(self, X):
        """
        Preprocess features for inference (cleaning and formatting)
        Matches the steps in clean() but for features only
        
        Args:
            X (pd.DataFrame): Input features
            
        Returns:
            pd.DataFrame: Processed features ready for scaling
        """
        data = X.copy()
        
        # Handle missing values (fill with 0 for inference safety)
        # Ideally would use training medians, but for now this prevents crashes
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if data[col].isnull().sum() > 0:
                data[col] = data[col].fillna(0)
        
        # Convert boolean columns to integer (True/False -> 1/0)
        bool_cols = data.select_dtypes(include=['bool']).columns
        if len(bool_cols) > 0:
            for col in bool_cols:
                data[col] = data[col].astype(int)
        
        # Select only numeric features
        numeric_data = data.select_dtypes(include=[np.number])
        
        return numeric_data
    
    def split(self, X, y):
        """
        Split data into training and testing sets
        
        Args:
            X (pd.DataFrame): Features
            y (pd.Series): Target
            
        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y,
            test_size=config.TEST_SIZE,
            random_state=config.RANDOM_STATE,
            stratify=y  # Maintain class distribution
        )
        
        print(f"✓ Data split: {len(self.X_train)} train, {len(self.X_test)} test")
        print(f"  Train class distribution: {self.y_train.value_counts().to_dict()}")
        print(f"  Test class distribution: {self.y_test.value_counts().to_dict()}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def scale(self, X_train=None, X_test=None):
        """
        Scale features using StandardScaler
        
        Args:
            X_train (pd.DataFrame): Training features (optional, uses self.X_train if None)
            X_test (pd.DataFrame): Testing features (optional, uses self.X_test if None)
            
        Returns:
            tuple: (X_train_scaled, X_test_scaled)
        """
        if X_train is None:
            X_train = self.X_train
        if X_test is None:
            X_test = self.X_test
        
        # Fit scaler on training data only
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Convert back to DataFrame to preserve column names
        X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
        X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)
        
        print(f"✓ Features scaled using StandardScaler")
        
        # Update stored values
        self.X_train = X_train_scaled
        self.X_test = X_test_scaled
        
        return X_train_scaled, X_test_scaled
    
    def get_processed_data(self):
        """
        Get the processed data (after cleaning, splitting, and scaling)
        
        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        if self.X_train is None:
            raise ValueError("Data not processed yet. Call clean(), split(), and scale() first.")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def save_scaler(self, path=None):
        """
        Save the fitted scaler to disk
        
        Args:
            path (str): Path to save the scaler. Defaults to config.SCALER_PATH
        """
        path = path or config.SCALER_PATH
        with open(path, 'wb') as f:
            pickle.dump(self.scaler, f)
        print(f"✓ Scaler saved to {path}")
    
    def load_scaler(self, path=None):
        """
        Load a fitted scaler from disk
        
        Args:
            path (str): Path to load the scaler from. Defaults to config.SCALER_PATH
        """
        path = path or config.SCALER_PATH
        with open(path, 'rb') as f:
            self.scaler = pickle.load(f)
        print(f"✓ Scaler loaded from {path}")


if __name__ == "__main__":
    # Test the Preprocessor
    from .data_loader import DataLoader
    
    loader = DataLoader()
    data = loader.load()
    X, y = loader.get_features_and_target()
    
    preprocessor = Preprocessor()
    X_clean, y_clean = preprocessor.clean(X, y)
    X_train, X_test, y_train, y_test = preprocessor.split(X_clean, y_clean)
    X_train_scaled, X_test_scaled = preprocessor.scale()
