"""
Configuration file for NASA Asteroids Classification Project
Contains all constants, file paths, and hyperparameters
"""

import os

# ============================================================================
# FILE PATHS
# ============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'saved_models')

# Data files
RAW_DATA_PATH = os.path.join(DATA_DIR, 'nasa.csv')

# Model save paths
BEST_MODEL_PATH = os.path.join(MODELS_DIR, 'best_model.pkl')
SCALER_PATH = os.path.join(MODELS_DIR, 'scaler.pkl')

# Create directories if they don't exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# ============================================================================
# DATA PROCESSING PARAMETERS
# ============================================================================
TARGET_COLUMN = 'Hazardous'
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Columns to drop (if any) - will be determined after inspecting the dataset
# Typically: ID columns, redundant features, etc.
COLUMNS_TO_DROP = ['Neo Reference ID', 'Name', 'Close Approach Date', 'Orbit Determination Date','Orbiting Body',
    'Equinox', 'Epoch Date Close Approach', 'Epoch Osculation']

# ============================================================================
# MODEL HYPERPARAMETERS
# ============================================================================

# Logistic Regression
LOGISTIC_PARAMS = {
    'max_iter': 1000,
    'random_state': RANDOM_STATE
}

# Decision Tree
DECISION_TREE_PARAMS = {
    'max_depth': 10,
    'random_state': RANDOM_STATE
}

# Random Forest
RANDOM_FOREST_PARAMS = {
    'n_estimators': 10,
    'max_depth': 10,
    'random_state': RANDOM_STATE,
    'n_jobs': -1
}

# XGBoost
XGBOOST_PARAMS = {
    'n_estimators': 10,
    'max_depth': 6,
    'learning_rate': 0.1,
    'random_state': RANDOM_STATE,
    'eval_metric': 'logloss'
}

# KNN
KNN_PARAMS = {
    'n_neighbors': 5,
    'n_jobs': -1
}

# SVC
SVC_PARAMS = {
    'kernel': 'rbf',
    'probability': True,
    'random_state': RANDOM_STATE
}

# Neural Network
NEURAL_NET_PARAMS = {
    'epochs': 50,
    'batch_size': 32,
    'validation_split': 0.2,
    'verbose': 1
}

# ============================================================================
# API CONFIGURATION
# ============================================================================
API_HOST = '0.0.0.0'
API_PORT = 8000
API_TITLE = 'NASA Asteroids Classification API'
API_VERSION = '1.0.0'

# ============================================================================
# VISUALIZATION SETTINGS
# ============================================================================
FIGURE_SIZE = (10, 6)
PLOT_STYLE = 'seaborn-v0_8-darkgrid'
