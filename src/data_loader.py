"""
DataLoader class for loading and inspecting raw data
"""

import pandas as pd
import config


class DataLoader:
    """
    Class to handle loading and basic inspection of the NASA asteroids dataset
    """
    
    def __init__(self, file_path=None):
        """
        Initialize the DataLoader
        
        Args:
            file_path (str): Path to the CSV file. Defaults to config.RAW_DATA_PATH
        """
        self.file_path = file_path or config.RAW_DATA_PATH
        self.data = None
    
    def load(self):
        """
        Load the CSV file into a pandas DataFrame
        
        Returns:
            pd.DataFrame: Loaded data
        """
        try:
            self.data = pd.read_csv(self.file_path)
            print(f"✓ Data loaded successfully from {self.file_path}")
            print(f"  Shape: {self.data.shape}")
            return self.data
        except FileNotFoundError:
            print(f"✗ Error: File not found at {self.file_path}")
            print("  Please download the dataset from Kaggle and place it in the data/ folder")
            raise
        except Exception as e:
            print(f"✗ Error loading data: {str(e)}")
            raise
    
    def inspect(self):
        """
        Display basic information about the dataset
        """
        if self.data is None:
            print("✗ No data loaded. Please call load() first.")
            return
        
        print("\n" + "="*70)
        print("DATASET INSPECTION")
        print("="*70)
        
        # Basic info
        print(f"\n📊 Shape: {self.data.shape[0]} rows × {self.data.shape[1]} columns")
        
        # Column names and types
        print(f"\n📋 Columns ({len(self.data.columns)}):")
        print(self.data.dtypes)
        
        # Missing values
        print("\n❓ Missing Values:")
        missing = self.data.isnull().sum()
        if missing.sum() == 0:
            print("  No missing values found!")
        else:
            print(missing[missing > 0])
        
        # Target distribution
        if config.TARGET_COLUMN in self.data.columns:
            print(f"\n🎯 Target Distribution ({config.TARGET_COLUMN}):")
            print(self.data[config.TARGET_COLUMN].value_counts())
            print(f"\n   Class Balance:")
            print(self.data[config.TARGET_COLUMN].value_counts(normalize=True) * 100)
        
        # First few rows
        print("\n👀 First 5 rows:")
        print(self.data.head())
        
        print("\n" + "="*70 + "\n")
    
    def get_features_and_target(self):
        """
        Separate features (X) and target (y)
        
        Returns:
            tuple: (X, y) where X is features DataFrame and y is target Series
        """
        if self.data is None:
            raise ValueError("No data loaded. Please call load() first.")
        
        if config.TARGET_COLUMN not in self.data.columns:
            raise ValueError(f"Target column '{config.TARGET_COLUMN}' not found in data")
        
        # Separate target
        y = self.data[config.TARGET_COLUMN]
        
        # Get features (all columns except target and any columns to drop)
        columns_to_exclude = [config.TARGET_COLUMN] + config.COLUMNS_TO_DROP
        X = self.data.drop(columns=columns_to_exclude, errors='ignore')
        
        print(f"✓ Features: {X.shape[1]} columns")
        print(f"✓ Target: {y.shape[0]} samples")
        
        return X, y


if __name__ == "__main__":
    # Test the DataLoader
    loader = DataLoader()
    data = loader.load()
    loader.inspect()
    X, y = loader.get_features_and_target()
