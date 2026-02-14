"""
Main script to run the entire pipeline:
1. Load data
2. Preprocess
3. Train all models
4. Evaluate and compare
5. Save best model
6. Start API server
"""

import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data_loader import DataLoader
from src.preprocessor import Preprocessor
from src.eda import EDA
from src.trainer import Trainer
from src.evaluator import Evaluator
import config
import pickle


def main():
    """
    Main function to run the entire pipeline
    """
    print("\n" + "="*70)
    print("NASA ASTEROIDS CLASSIFICATION PROJECT")
    print("="*70 + "\n")
    
    # ========================================================================
    # STEP 1: Load Data
    # ========================================================================
    print("STEP 1: Loading Data...")
    print("-" * 70)
    
    try:
        loader = DataLoader()
        data = loader.load()
        loader.inspect()
        X, y = loader.get_features_and_target()
    except FileNotFoundError:
        print("\n❌ ERROR: Dataset not found!")
        print("Please download the dataset from:")
        print("https://www.kaggle.com/datasets/shrutimehta/nasa-asteroids-classification")
        print(f"And place it at: {config.RAW_DATA_PATH}")
        return
    
    # ========================================================================
    # STEP 2: Exploratory Data Analysis (Optional)
    # ========================================================================
    print("\nSTEP 2: Exploratory Data Analysis...")
    print("-" * 70)
    
    perform_eda = input("Perform EDA and show visualizations? (y/n): ").lower().strip()
    
    if perform_eda == 'y':
        eda = EDA(X, y)
        eda.plot_class_distribution()
        eda.plot_correlation_matrix()
        eda.generate_summary_stats()
    else:
        print("Skipping EDA...")
    
    # ========================================================================
    # STEP 3: Preprocess Data
    # ========================================================================
    print("\nSTEP 3: Preprocessing Data...")
    print("-" * 70)
    
    preprocessor = Preprocessor()
    X_clean, y_clean = preprocessor.clean(X, y)
    X_train, X_test, y_train, y_test = preprocessor.split(X_clean, y_clean)
    X_train_scaled, X_test_scaled = preprocessor.scale()
    
    # Save the scaler for later use
    preprocessor.save_scaler()
    
    # ========================================================================
    # STEP 4: Train All Models
    # ========================================================================
    print("\nSTEP 4: Training Models...")
    print("-" * 70)
    
    trainer = Trainer()
    trained_models = trainer.train_all_models(X_train_scaled, y_train)
    
    # ========================================================================
    # STEP 5: Evaluate and Compare Models
    # ========================================================================
    print("\nSTEP 5: Evaluating Models...")
    print("-" * 70)
    
    evaluator = Evaluator()
    
    # Generate comparison table
    comparison_table = evaluator.generate_comparison_table(
        trained_models, X_test_scaled, y_test
    )
    
    print("\n📊 MODEL COMPARISON TABLE:")
    print("="*70)
    print(comparison_table.to_string(index=False))
    print("="*70 + "\n")
    
    # Get best model
    best_model, best_score = evaluator.get_best_model(
        trained_models, X_test_scaled, y_test, metric='F1 Score'
    )
    
    # Show detailed report for best model
    evaluator.print_classification_report(best_model.model_name, y_test)
    
    # Plot comparison
    show_plots = input("Show comparison plots? (y/n): ").lower().strip()
    if show_plots == 'y':
        evaluator.plot_model_comparison()
        evaluator.plot_confusion_matrix(best_model.model_name)
    
    # ========================================================================
    # STEP 6: Save Best Model
    # ========================================================================
    print("\nSTEP 6: Saving Best Model...")
    print("-" * 70)
    
    best_model.save(config.BEST_MODEL_PATH)
    
    print(f"\n✓ Best model ({best_model.model_name}) saved to {config.BEST_MODEL_PATH}")
    print(f"✓ Scaler saved to {config.SCALER_PATH}")
    
    # ========================================================================
    # STEP 7: Start API Server
    # ========================================================================
    print("\n" + "="*70)
    print("TRAINING COMPLETE!")
    print("="*70)
    
    start_api = input("\nStart the API server? (y/n): ").lower().strip()
    
    if start_api == 'y':
        print("\n🚀 Starting API server...")
        print(f"   API will be available at: http://{config.API_HOST}:{config.API_PORT}")
        print(f"   Interactive docs at: http://{config.API_HOST}:{config.API_PORT}/docs")
        print("\n   Press Ctrl+C to stop the server\n")
        
        # Import and run the API
        import uvicorn
        from api.main import app
        
        uvicorn.run(
            app,
            host=config.API_HOST,
            port=config.API_PORT,
            log_level="info"
        )
    else:
        print("\n✓ You can start the API later by running:")
        print("   python -m uvicorn api.main:app --host 0.0.0.0 --port 8000")
        print("\n✓ Or run this script again: python run.py")


if __name__ == "__main__":
    main()
