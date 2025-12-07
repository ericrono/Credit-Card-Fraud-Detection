"""
Model Evaluation Module for Credit Card Fraud Detection
Comprehensive evaluation metrics and visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc,
    precision_recall_curve, average_precision_score, roc_auc_score
)
import joblib
import os


class ModelEvaluator:
    """Comprehensive model evaluation and visualization"""
    
    def __init__(self, model, X_test, y_test, model_name="Model"):
        self.model = model
        self.X_test = X_test
        self.y_test = y_test
        self.model_name = model_name
        self.y_pred = None
        self.y_pred_proba = None
        
    def make_predictions(self):
        """Generate predictions"""
        print(f"Making predictions with {self.model_name}...")
        self.y_pred = self.model.predict(self.X_test)
        
        if hasattr(self.model, 'predict_proba'):
            self.y_pred_proba = self.model.predict_proba(self.X_test)[:, 1]
        else:
            self.y_pred_proba = self.y_pred
        
        return self.y_pred, self.y_pred_proba
    
    def print_classification_report(self):
        """Print detailed classification report"""
        print("\n" + "="*60)
        print(f"CLASSIFICATION REPORT - {self.model_name}")
        print("="*60 + "\n")
        
        report = classification_report(
            self.y_test, 
            self.y_pred,
            target_names=['Legitimate', 'Fraud'],
            digits=4
        )
        print(report)
        
        return report
    
    def plot_confusion_matrix(self, save_path=None):
        """Plot confusion matrix"""
        cm = confusion_matrix(self.y_test, self.y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Legitimate', 'Fraud'],
                    yticklabels=['Legitimate', 'Fraud'])
        plt.title(f'Confusion Matrix - {self.model_name}')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to {save_path}")
        
        plt.show()
        
        # Print detailed metrics
        tn, fp, fn, tp = cm.ravel()
        print(f"\nConfusion Matrix Breakdown:")
        print(f"True Negatives (TN):  {tn:,}")
        print(f"False Positives (FP): {fp:,}")
        print(f"False Negatives (FN): {fn:,}")
        print(f"True Positives (TP):  {tp:,}")
        
        return cm
    
    def plot_roc_curve(self, save_path=None):
        """Plot ROC curve"""
        if self.y_pred_proba is None:
            print("ROC curve requires probability predictions")
            return
        
        fpr, tpr, thresholds = roc_curve(self.y_test, self.y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
                label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {self.model_name}')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"ROC curve saved to {save_path}")
        
        plt.show()
        
        print(f"\nROC-AUC Score: {roc_auc:.4f}")
        
        return fpr, tpr, roc_auc
    
    def plot_precision_recall_curve(self, save_path=None):
        """Plot Precision-Recall curve"""
        if self.y_pred_proba is None:
            print("PR curve requires probability predictions")
            return
        
        precision, recall, thresholds = precision_recall_curve(
            self.y_test, self.y_pred_proba
        )
        avg_precision = average_precision_score(self.y_test, self.y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='blue', lw=2,
                label=f'PR curve (AP = {avg_precision:.4f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'Precision-Recall Curve - {self.model_name}')
        plt.legend(loc="lower left")
        plt.grid(alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"PR curve saved to {save_path}")
        
        plt.show()
        
        print(f"\nAverage Precision Score: {avg_precision:.4f}")
        
        return precision, recall, avg_precision
    
    def plot_threshold_analysis(self, save_path=None):
        """Analyze different threshold values"""
        if self.y_pred_proba is None:
            print("Threshold analysis requires probability predictions")
            return
        
        thresholds = np.arange(0.0, 1.01, 0.05)
        precisions = []
        recalls = []
        f1_scores = []
        
        for threshold in thresholds:
            y_pred_thresh = (self.y_pred_proba >= threshold).astype(int)
            
            from sklearn.metrics import precision_score, recall_score, f1_score
            
            precision = precision_score(self.y_test, y_pred_thresh, zero_division=0)
            recall = recall_score(self.y_test, y_pred_thresh, zero_division=0)
            f1 = f1_score(self.y_test, y_pred_thresh, zero_division=0)
            
            precisions.append(precision)
            recalls.append(recall)
            f1_scores.append(f1)
        
        plt.figure(figsize=(10, 6))
        plt.plot(thresholds, precisions, label='Precision', marker='o')
        plt.plot(thresholds, recalls, label='Recall', marker='s')
        plt.plot(thresholds, f1_scores, label='F1-Score', marker='^')
        plt.xlabel('Threshold')
        plt.ylabel('Score')
        plt.title(f'Threshold Analysis - {self.model_name}')
        plt.legend()
        plt.grid(alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Threshold analysis saved to {save_path}")
        
        plt.show()
        
        # Find optimal threshold (max F1)
        optimal_idx = np.argmax(f1_scores)
        optimal_threshold = thresholds[optimal_idx]
        print(f"\nOptimal Threshold (max F1): {optimal_threshold:.2f}")
        print(f"Precision: {precisions[optimal_idx]:.4f}")
        print(f"Recall: {recalls[optimal_idx]:.4f}")
        print(f"F1-Score: {f1_scores[optimal_idx]:.4f}")
        
        return thresholds, precisions, recalls, f1_scores
    
    def plot_feature_importance(self, feature_names, top_n=15, save_path=None):
        """Plot feature importance"""
        if not hasattr(self.model, 'feature_importances_'):
            print("Model does not have feature_importances_ attribute")
            return
        
        importances = self.model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_n]
        
        plt.figure(figsize=(10, 6))
        plt.title(f'Top {top_n} Feature Importances - {self.model_name}')
        plt.bar(range(top_n), importances[indices])
        plt.xticks(range(top_n), [feature_names[i] for i in indices], rotation=45, ha='right')
        plt.xlabel('Features')
        plt.ylabel('Importance')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Feature importance plot saved to {save_path}")
        
        plt.show()
        
        # Print top features
        print(f"\nTop {top_n} Most Important Features:")
        for i, idx in enumerate(indices, 1):
            print(f"{i}. {feature_names[idx]}: {importances[idx]:.4f}")
        
        return importances
    
    def generate_evaluation_report(self, feature_names=None, save_dir='reports'):
        """Generate comprehensive evaluation report"""
        print("\n" + "="*60)
        print(f"GENERATING COMPREHENSIVE EVALUATION REPORT")
        print("="*60 + "\n")
        
        # Create reports directory
        os.makedirs(save_dir, exist_ok=True)
        
        # Make predictions
        self.make_predictions()
        
        # Classification report
        self.print_classification_report()
        
        # Confusion matrix
        cm_path = os.path.join(save_dir, f'{self.model_name}_confusion_matrix.png')
        self.plot_confusion_matrix(save_path=cm_path)
        
        # ROC curve
        roc_path = os.path.join(save_dir, f'{self.model_name}_roc_curve.png')
        self.plot_roc_curve(save_path=roc_path)
        
        # Precision-Recall curve
        pr_path = os.path.join(save_dir, f'{self.model_name}_pr_curve.png')
        self.plot_precision_recall_curve(save_path=pr_path)
        
        # Threshold analysis
        thresh_path = os.path.join(save_dir, f'{self.model_name}_threshold_analysis.png')
        self.plot_threshold_analysis(save_path=thresh_path)
        
        # Feature importance
        if feature_names and hasattr(self.model, 'feature_importances_'):
            fi_path = os.path.join(save_dir, f'{self.model_name}_feature_importance.png')
            self.plot_feature_importance(feature_names, save_path=fi_path)
        
        print("\n" + "="*60)
        print(f"EVALUATION REPORT COMPLETED")
        print(f"Reports saved to: {save_dir}/")
        print("="*60 + "\n")


if __name__ == "__main__":
    # Load test data and model
    print("Loading test data and model...")
    
    X_test = pd.read_csv('data/processed/X_test.csv')
    y_test = pd.read_csv('data/processed/y_test.csv').values.ravel()
    
    model = joblib.load('models/best_model.pkl')
    
    # Create evaluator
    evaluator = ModelEvaluator(model, X_test, y_test, model_name="Best_Model")
    
    # Generate comprehensive report
    feature_names = X_test.columns.tolist()
    evaluator.generate_evaluation_report(feature_names=feature_names)
    
    print("\n✅ Model evaluation completed successfully!")
