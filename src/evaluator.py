"""
Evaluator class for calculating metrics and comparing models
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
import config


class Evaluator:
    """
    Class to evaluate models and generate comparison metrics
    """
    
    def __init__(self):
        """Initialize the Evaluator"""
        self.results = {}
    
    def calculate_metrics(self, model, X_test, y_test):
        """
        Calculate all metrics for a single model
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: True test labels
            
        Returns:
            dict: Dictionary of metrics
        """
        # Make predictions
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]  # Probability of class 1
        
        # Calculate metrics
        metrics = {
            'Model': model.model_name,
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred, zero_division=0),
            'Recall': recall_score(y_test, y_pred, zero_division=0),
            'F1 Score': f1_score(y_test, y_pred, zero_division=0)
        }
        
        # Store results
        self.results[model.model_name] = {
            'metrics': metrics,
            'y_pred': y_pred,
            'y_proba': y_proba,
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }
        
        return metrics
    
    def evaluate_all_models(self, models, X_test, y_test):
        """
        Evaluate all models and calculate metrics
        
        Args:
            models (list): List of trained models
            X_test: Test features
            y_test: True test labels
            
        Returns:
            pd.DataFrame: DataFrame with all metrics
        """
        print("\n" + "="*70)
        print("EVALUATING ALL MODELS")
        print("="*70 + "\n")
        
        all_metrics = []
        
        for model in models:
            try:
                metrics = self.calculate_metrics(model, X_test, y_test)
                all_metrics.append(metrics)
                print(f"✓ {model.model_name} evaluated")
            except Exception as e:
                print(f"✗ Error evaluating {model.model_name}: {str(e)}")
        
        print("\n" + "="*70 + "\n")
        
        return pd.DataFrame(all_metrics)
    
    def generate_comparison_table(self, models, X_test, y_test):
        """
        Generate a comparison table of all models
        
        Args:
            models (list): List of trained models
            X_test: Test features
            y_test: True test labels
            
        Returns:
            pd.DataFrame: Formatted comparison table
        """
        df = self.evaluate_all_models(models, X_test, y_test)
        
        # Sort by F1 Score (descending)
        df = df.sort_values('F1 Score', ascending=False)
        
        # Format percentages
        for col in ['Accuracy', 'Precision', 'Recall', 'F1 Score']:
            df[col] = df[col].apply(lambda x: f"{x*100:.2f}%")
        
        return df
    
    def get_best_model(self, models, X_test, y_test, metric='F1 Score'):
        """
        Get the best performing model based on a specific metric
        
        Args:
            models (list): List of trained models
            X_test: Test features
            y_test: True test labels
            metric (str): Metric to use for comparison (default: 'F1 Score')
            
        Returns:
            tuple: (best_model, best_score)
        """
        # Evaluate all models if not already done
        if not self.results:
            self.evaluate_all_models(models, X_test, y_test)
        
        # Find best model
        best_model = None
        best_score = -1
        
        for model in models:
            if model.model_name in self.results:
                score = self.results[model.model_name]['metrics'][metric]
                if score > best_score:
                    best_score = score
                    best_model = model
        
        print(f"\n🏆 Best Model: {best_model.model_name}")
        print(f"   {metric}: {best_score*100:.2f}%\n")
        
        return best_model, best_score
    
    def plot_confusion_matrix(self, model_name, save_path=None):
        """
        Plot confusion matrix for a specific model
        
        Args:
            model_name (str): Name of the model
            save_path (str): Path to save the plot (optional)
        """
        if model_name not in self.results:
            print(f"✗ No results found for {model_name}")
            return
        
        cm = self.results[model_name]['confusion_matrix']
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Not Hazardous', 'Hazardous'],
                    yticklabels=['Not Hazardous', 'Hazardous'],
                    cbar_kws={'label': 'Count'})
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        plt.title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Plot saved to {save_path}")
        
        plt.show()
    
    def plot_model_comparison(self, save_path=None):
        """
        Plot comparison of all models
        
        Args:
            save_path (str): Path to save the plot (optional)
        """
        if not self.results:
            print("✗ No results to plot. Run evaluate_all_models() first.")
            return
        
        # Extract metrics
        models = []
        accuracies = []
        precisions = []
        recalls = []
        f1_scores = []
        
        for model_name, data in self.results.items():
            metrics = data['metrics']
            models.append(model_name)
            accuracies.append(metrics['Accuracy'])
            precisions.append(metrics['Precision'])
            recalls.append(metrics['Recall'])
            f1_scores.append(metrics['F1 Score'])
        
        # Create plot
        x = np.arange(len(models))
        width = 0.2
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        ax.bar(x - 1.5*width, accuracies, width, label='Accuracy', alpha=0.8)
        ax.bar(x - 0.5*width, precisions, width, label='Precision', alpha=0.8)
        ax.bar(x + 0.5*width, recalls, width, label='Recall', alpha=0.8)
        ax.bar(x + 1.5*width, f1_scores, width, label='F1 Score', alpha=0.8)
        
        ax.set_xlabel('Models', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim([0, 1.1])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Plot saved to {save_path}")
        
        plt.show()
    
    def print_classification_report(self, model_name, y_test):
        """
        Print detailed classification report for a model
        
        Args:
            model_name (str): Name of the model
            y_test: True test labels
        """
        if model_name not in self.results:
            print(f"✗ No results found for {model_name}")
            return
        
        y_pred = self.results[model_name]['y_pred']
        
        print(f"\n{'='*70}")
        print(f"CLASSIFICATION REPORT - {model_name}")
        print('='*70)
        print(classification_report(y_test, y_pred, 
                                   target_names=['Not Hazardous', 'Hazardous']))
        print('='*70 + '\n')


if __name__ == "__main__":
    # Test the Evaluator
    from .data_loader import DataLoader
    from .preprocessor import Preprocessor
    from .trainer import Trainer
    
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
    
    # Evaluate models
    evaluator = Evaluator()
    comparison_table = evaluator.generate_comparison_table(trained_models, X_test_scaled, y_test)
    print(comparison_table)
    
    best_model, best_score = evaluator.get_best_model(trained_models, X_test_scaled, y_test)
