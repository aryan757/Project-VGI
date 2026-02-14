"""
EDA (Exploratory Data Analysis) class for visualizations and analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import config


class EDA:
    """
    Class to perform exploratory data analysis and create visualizations
    """
    
    def __init__(self, X, y):
        """
        Initialize the EDA class
        
        Args:
            X (pd.DataFrame): Features
            y (pd.Series): Target
        """
        self.X = X
        self.y = y
        self.data = X.copy()
        self.data[config.TARGET_COLUMN] = y
        
        # Set plot style
        try:
            plt.style.use(config.PLOT_STYLE)
        except:
            plt.style.use('default')
    
    def plot_class_distribution(self, save_path=None):
        """
        Plot the distribution of target classes
        
        Args:
            save_path (str): Path to save the plot (optional)
        """
        plt.figure(figsize=config.FIGURE_SIZE)
        
        # Count plot
        counts = self.y.value_counts()
        colors = ['#2ecc71', '#e74c3c']
        
        plt.bar(counts.index, counts.values, color=colors, alpha=0.7, edgecolor='black')
        plt.xlabel('Class (0 = Not Hazardous, 1 = Hazardous)', fontsize=12)
        plt.ylabel('Count', fontsize=12)
        plt.title('Distribution of Hazardous vs Non-Hazardous Asteroids', fontsize=14, fontweight='bold')
        plt.xticks([0, 1], ['Not Hazardous', 'Hazardous'])
        
        # Add count labels on bars
        for i, v in enumerate(counts.values):
            plt.text(i, v + 50, str(v), ha='center', fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Plot saved to {save_path}")
        
        plt.show()
        
        # Print statistics
        print(f"\nClass Distribution:")
        print(f"  Not Hazardous (0): {counts[0]} ({counts[0]/len(self.y)*100:.2f}%)")
        print(f"  Hazardous (1): {counts[1]} ({counts[1]/len(self.y)*100:.2f}%)")
    
    def plot_correlation_matrix(self, save_path=None, top_n=15):
        """
        Plot correlation matrix heatmap
        
        Args:
            save_path (str): Path to save the plot (optional)
            top_n (int): Number of top correlated features to show
        """
        # Calculate correlation with target
        correlations = self.data.corr()[config.TARGET_COLUMN].abs().sort_values(ascending=False)
        
        # Select top N features (excluding target itself)
        top_features = correlations[1:top_n+1].index.tolist()
        top_features.append(config.TARGET_COLUMN)
        
        # Create correlation matrix for top features
        corr_matrix = self.data[top_features].corr()
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                    center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
        plt.title(f'Correlation Matrix - Top {top_n} Features', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Plot saved to {save_path}")
        
        plt.show()
        
        # Print top correlations
        print(f"\nTop 10 Features Correlated with {config.TARGET_COLUMN}:")
        for i, (feature, corr) in enumerate(correlations[1:11].items(), 1):
            print(f"  {i}. {feature}: {corr:.4f}")
    
    def plot_feature_distributions(self, features=None, save_path=None):
        """
        Plot distributions of selected features
        
        Args:
            features (list): List of feature names to plot (default: top 6 correlated)
            save_path (str): Path to save the plot (optional)
        """
        if features is None:
            # Get top 6 features correlated with target
            correlations = self.data.corr()[config.TARGET_COLUMN].abs().sort_values(ascending=False)
            features = correlations[1:7].index.tolist()
        
        n_features = len(features)
        n_cols = 3
        n_rows = (n_features + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, n_rows * 4))
        axes = axes.flatten() if n_features > 1 else [axes]
        
        for i, feature in enumerate(features):
            ax = axes[i]
            
            # Plot histogram for each class
            for hazard_class in [0, 1]:
                data_subset = self.data[self.data[config.TARGET_COLUMN] == hazard_class][feature]
                ax.hist(data_subset, alpha=0.6, bins=30, 
                       label=f'Class {hazard_class}', edgecolor='black')
            
            ax.set_xlabel(feature, fontsize=10)
            ax.set_ylabel('Frequency', fontsize=10)
            ax.set_title(f'Distribution of {feature}', fontsize=11, fontweight='bold')
            ax.legend()
            ax.grid(alpha=0.3)
        
        # Hide unused subplots
        for i in range(n_features, len(axes)):
            axes[i].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Plot saved to {save_path}")
        
        plt.show()
    
    def generate_summary_stats(self):
        """
        Generate and display summary statistics
        """
        print("\n" + "="*70)
        print("SUMMARY STATISTICS")
        print("="*70)
        
        # Overall statistics
        print("\nDescriptive Statistics:")
        print(self.X.describe())
        
        # Statistics by class
        print(f"\n\nStatistics by {config.TARGET_COLUMN}:")
        for hazard_class in [0, 1]:
            print(f"\n--- Class {hazard_class} ---")
            class_data = self.data[self.data[config.TARGET_COLUMN] == hazard_class]
            print(class_data.describe().loc[['mean', 'std', 'min', 'max']])
        
        print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    # Test the EDA class
    from .data_loader import DataLoader
    
    loader = DataLoader()
    data = loader.load()
    X, y = loader.get_features_and_target()
    
    eda = EDA(X, y)
    eda.plot_class_distribution()
    eda.plot_correlation_matrix()
    eda.generate_summary_stats()
