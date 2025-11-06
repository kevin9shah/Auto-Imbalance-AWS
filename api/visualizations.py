import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import base64
import io
from sklearn.metrics import roc_curve, auc, precision_recall_curve, confusion_matrix
from collections import Counter

# Set style for better-looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class VisualizationGenerator:
    """Generate various visualizations for the auto-imbalance project."""
    
    @staticmethod
    def plot_to_base64(fig):
        """Convert matplotlib figure to base64 string."""
        buffer = io.BytesIO()
        fig.savefig(buffer, format='png', dpi=300, bbox_inches='tight')
        buffer.seek(0)
        image_base64 = base64.b64encode(buffer.getvalue()).decode()
        buffer.close()
        plt.close(fig)
        return image_base64
    
    @staticmethod
    def create_class_distribution_plot(imbalanced_dist, balanced_dist, method):
        """Create a bar chart comparing class distribution before and after balancing."""
        try:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
            
            # Before balancing
            classes = list(imbalanced_dist.keys())
            counts_before = list(imbalanced_dist.values())
            
            bars1 = ax1.bar(classes, counts_before, color='lightcoral', alpha=0.7)
            ax1.set_title('Class Distribution - Before Balancing', fontsize=14, fontweight='bold')
            ax1.set_xlabel('Class', fontsize=12)
            ax1.set_ylabel('Count', fontsize=12)
            ax1.tick_params(axis='x', rotation=45)
            
            # Add value labels on bars
            for bar, count in zip(bars1, counts_before):
                ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(counts_before)*0.01,
                        f'{count}', ha='center', va='bottom', fontweight='bold')
            
            # After balancing
            counts_after = [balanced_dist.get(cls, 0) for cls in classes]
            
            bars2 = ax2.bar(classes, counts_after, color='lightgreen', alpha=0.7)
            ax2.set_title(f'Class Distribution - After {method.upper()} Balancing', fontsize=14, fontweight='bold')
            ax2.set_xlabel('Class', fontsize=12)
            ax2.set_ylabel('Count', fontsize=12)
            ax2.tick_params(axis='x', rotation=45)
            
            # Add value labels on bars
            for bar, count in zip(bars2, counts_after):
                ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(counts_after)*0.01,
                        f'{count}', ha='center', va='bottom', fontweight='bold')
            
            # Set same y-axis scale for comparison
            max_count = max(max(counts_before), max(counts_after))
            ax1.set_ylim(0, max_count * 1.1)
            ax2.set_ylim(0, max_count * 1.1)
            
            plt.tight_layout()
            return VisualizationGenerator.plot_to_base64(fig)
            
        except Exception as e:
            print(f"Error creating class distribution plot: {str(e)}")
            return None
    
    @staticmethod
    def create_feature_importance_plot(feature_importance, top_n=10):
        """Create a horizontal bar chart for top N feature importances."""
        try:
            if not feature_importance:
                return None
                
            # Get top N features
            sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:top_n]
            
            if not sorted_features:
                return None
            
            features, importances = zip(*sorted_features)
            
            fig, ax = plt.subplots(figsize=(12, 8))
            
            # Create horizontal bar chart
            bars = ax.barh(range(len(features)), importances, color='skyblue', alpha=0.7)
            
            # Customize the plot
            ax.set_yticks(range(len(features)))
            ax.set_yticklabels(features, fontsize=10)
            ax.set_xlabel('Feature Importance', fontsize=12, fontweight='bold')
            ax.set_title(f'Top {len(features)} Feature Importances', fontsize=14, fontweight='bold')
            
            # Add value labels on bars
            for i, (bar, importance) in enumerate(zip(bars, importances)):
                ax.text(bar.get_width() + max(importances)*0.01, bar.get_y() + bar.get_height()/2,
                       f'{importance:.4f}', ha='left', va='center', fontweight='bold')
            
            # Invert y-axis to show highest importance at top
            ax.invert_yaxis()
            
            plt.tight_layout()
            return VisualizationGenerator.plot_to_base64(fig)
            
        except Exception as e:
            print(f"Error creating feature importance plot: {str(e)}")
            return None
    
    @staticmethod
    def create_roc_curves_plot(models_metrics, y_test, y_pred_probas, model_names):
        """Create ROC curves for multiple models."""
        try:
            # Ensure y_test is 1D
            if y_test is not None and hasattr(y_test, 'shape') and len(y_test.shape) > 1:
                y_test = y_test.flatten()
            
            fig, ax = plt.subplots(figsize=(10, 8))
            
            colors = ['blue', 'red', 'green', 'orange', 'purple']
            
            for i, (model_name, y_pred_proba) in enumerate(zip(model_names, y_pred_probas)):
                if y_pred_proba is not None and y_test is not None and len(np.unique(y_test)) == 2:  # Binary classification
                    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
                    roc_auc = auc(fpr, tpr)
                    
                    ax.plot(fpr, tpr, color=colors[i % len(colors)], lw=2,
                           label=f'{model_name.upper()} (AUC = {roc_auc:.3f})')
            
            # Plot diagonal line (random classifier)
            ax.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--', alpha=0.8, label='Random Classifier')
            
            ax.set_xlim([0.0, 1.0])
            ax.set_ylim([0.0, 1.05])
            ax.set_xlabel('False Positive Rate', fontsize=12, fontweight='bold')
            ax.set_ylabel('True Positive Rate', fontsize=12, fontweight='bold')
            ax.set_title('ROC Curves Comparison', fontsize=14, fontweight='bold')
            ax.legend(loc="lower right", fontsize=10)
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            return VisualizationGenerator.plot_to_base64(fig)
            
        except Exception as e:
            print(f"Error creating ROC curves plot: {str(e)}")
            return None
    
    @staticmethod
    def create_precision_recall_curves_plot(models_metrics, y_test, y_pred_probas, model_names):
        """Create Precision-Recall curves for multiple models."""
        try:
            # Ensure y_test is 1D
            if y_test is not None and hasattr(y_test, 'shape') and len(y_test.shape) > 1:
                y_test = y_test.flatten()
            
            fig, ax = plt.subplots(figsize=(10, 8))
            
            colors = ['blue', 'red', 'green', 'orange', 'purple']
            
            for i, (model_name, y_pred_proba) in enumerate(zip(model_names, y_pred_probas)):
                if y_pred_proba is not None and y_test is not None and len(np.unique(y_test)) == 2:  # Binary classification
                    precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
                    pr_auc = auc(recall, precision)
                    
                    ax.plot(recall, precision, color=colors[i % len(colors)], lw=2,
                           label=f'{model_name.upper()} (PR-AUC = {pr_auc:.3f})')
            
            # Plot baseline (random classifier)
            if y_test is not None:
                baseline = np.sum(y_test) / len(y_test)  # Proportion of positive class
                ax.axhline(y=baseline, color='gray', linestyle='--', alpha=0.8, label=f'Random Classifier (PR = {baseline:.3f})')
            
            ax.set_xlim([0.0, 1.0])
            ax.set_ylim([0.0, 1.05])
            ax.set_xlabel('Recall', fontsize=12, fontweight='bold')
            ax.set_ylabel('Precision', fontsize=12, fontweight='bold')
            ax.set_title('Precision-Recall Curves Comparison', fontsize=14, fontweight='bold')
            ax.legend(loc="lower left", fontsize=10)
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            return VisualizationGenerator.plot_to_base64(fig)
            
        except Exception as e:
            print(f"Error creating Precision-Recall curves plot: {str(e)}")
            return None
    
    @staticmethod
    def generate_all_visualizations(imbalanced_dist, balanced_dist, method, feature_importance, 
                                  models_metrics, y_test, y_pred_probas, model_names, y_pred_labels=None, corr_df=None):
        """Generate all visualizations and return as base64 encoded images."""
        visualizations = {}
        
        try:
            # Class distribution plot
            class_dist_plot = VisualizationGenerator.create_class_distribution_plot(
                imbalanced_dist, balanced_dist, method
            )
            if class_dist_plot:
                visualizations['class_distribution'] = class_dist_plot
            
            # Feature importance plot
            feature_imp_plot = VisualizationGenerator.create_feature_importance_plot(feature_importance)
            if feature_imp_plot:
                visualizations['feature_importance'] = feature_imp_plot
            
            # ROC curves plot
            roc_plot = VisualizationGenerator.create_roc_curves_plot(
                models_metrics, y_test, y_pred_probas, model_names
            )
            if roc_plot:
                visualizations['roc_curves'] = roc_plot
            
            # Precision-Recall curves plot
            pr_plot = VisualizationGenerator.create_precision_recall_curves_plot(
                models_metrics, y_test, y_pred_probas, model_names
            )
            if pr_plot:
                visualizations['precision_recall_curves'] = pr_plot
            
            # Confusion matrices (if predictions provided)
            if y_test is not None and y_pred_labels:
                cm_plot = VisualizationGenerator.create_confusion_matrices_plot(y_test, y_pred_labels, model_names)
                if cm_plot:
                    visualizations['confusion_matrices'] = cm_plot
            
            # Correlation heatmap for features if provided
            if corr_df is not None and not corr_df.empty:
                corr_plot = VisualizationGenerator.create_correlation_heatmap(corr_df)
                if corr_plot:
                    visualizations['correlation_heatmap'] = corr_plot
            
        except Exception as e:
            print(f"Error generating visualizations: {str(e)}")
        
        return visualizations

    @staticmethod
    def create_confusion_matrices_plot(y_test, y_pred_labels, model_names):
        """Create a grid of confusion matrices for each model."""
        try:
            # Filter out None predictions
            pairs = [(name, pred) for name, pred in zip(model_names, y_pred_labels) if pred is not None]
            if not pairs:
                return None
            n = len(pairs)
            cols = min(3, n)
            rows = (n + cols - 1) // cols
            fig, axes = plt.subplots(rows, cols, figsize=(6*cols, 5*rows))
            if rows == 1 and cols == 1:
                axes = [[axes]]
            elif rows == 1:
                axes = [axes]
            idx = 0
            for r in range(rows):
                for c in range(cols):
                    ax = axes[r][c] if rows > 1 else axes[0][c]
                    if idx < n:
                        name, pred = pairs[idx]
                        cm = confusion_matrix(y_test, pred)
                        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
                        ax.set_title(f'{name.upper()} Confusion Matrix')
                        ax.set_xlabel('Predicted')
                        ax.set_ylabel('Actual')
                    else:
                        ax.axis('off')
                    idx += 1
            plt.tight_layout()
            return VisualizationGenerator.plot_to_base64(fig)
        except Exception as e:
            print(f"Error creating confusion matrices: {str(e)}")
            return None

    @staticmethod
    def create_correlation_heatmap(df):
        """Create correlation heatmap for numeric features (cap to top 30 by variance)."""
        try:
            numeric_df = df.select_dtypes(include=['int64', 'float64'])
            if numeric_df.shape[1] > 30:
                # pick top 30 columns by variance
                variances = numeric_df.var().sort_values(ascending=False)
                numeric_df = numeric_df[variances.index[:30]]
            corr = numeric_df.corr(numeric_only=True)
            fig, ax = plt.subplots(figsize=(12, 10))
            sns.heatmap(corr, cmap='coolwarm', center=0, square=True, cbar_kws={'shrink': .7})
            ax.set_title('Feature Correlation Heatmap')
            plt.tight_layout()
            return VisualizationGenerator.plot_to_base64(fig)
        except Exception as e:
            print(f"Error creating correlation heatmap: {str(e)}")
            return None
