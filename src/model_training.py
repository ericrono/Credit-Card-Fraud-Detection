"""
Model Training Module for Credit Card Fraud Detection
Implements multiple ML algorithms with hyperparameter tuning
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTETomek
import joblib
import os
import warnings
warnings.filterwarnings('ignore')


class FraudDetectionModels:
    """Train and manage multiple fraud detection models"""
    
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        
    def handle_class_imbalance(self, X_train, y_train, method='smote'):
        """Handle class imbalance using various techniques"""
        print(f"\nHandling class imbalance using {method.upper()}...")
        print(f"Original class distribution:\n{y_train.value_counts()}")
        
        if method == 'smote':
            sampler = SMOTE(random_state=42)
        elif method == 'smote_tomek':
            sampler = SMOTETomek(random_state=42)
        else:
            return X_train, y_train
        
        X_resampled, y_resampled = sampler.fit_resample(X_train, y_train)
        print(f"Resampled class distribution:\n{pd.Series(y_resampled).value_counts()}")
        
        return X_resampled, y_resampled
    
    def train_logistic_regression(self, X_train, y_train, class_weight='balanced'):
        """Train Logistic Regression model"""
        print("\n" + "="*50)
        print("Training Logistic Regression...")
        print("="*50)
        
        model = LogisticRegression(
            class_weight=class_weight,
            max_iter=1000,
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        
        self.models['Logistic Regression'] = model
        print("Logistic Regression training completed!")
        return model
    
    def train_decision_tree(self, X_train, y_train, class_weight='balanced'):
        """Train Decision Tree model"""
        print("\n" + "="*50)
        print("Training Decision Tree...")
        print("="*50)
        
        model = DecisionTreeClassifier(
            class_weight=class_weight,
            max_depth=10,
            min_samples_split=20,
            min_samples_leaf=10,
            random_state=42
        )
        model.fit(X_train, y_train)
        
        self.models['Decision Tree'] = model
        print("Decision Tree training completed!")
        return model
    
    def train_random_forest(self, X_train, y_train, class_weight='balanced'):
        """Train Random Forest model"""
        print("\n" + "="*50)
        print("Training Random Forest...")
        print("="*50)
        
        model = RandomForestClassifier(
            n_estimators=100,
            class_weight=class_weight,
            max_depth=15,
            min_samples_split=20,
            min_samples_leaf=10,
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        
        self.models['Random Forest'] = model
        print("Random Forest training completed!")
        return model
    
    def train_xgboost(self, X_train, y_train):
        """Train XGBoost model"""
        print("\n" + "="*50)
        print("Training XGBoost...")
        print("="*50)
        
        # Calculate scale_pos_weight for imbalanced data
        scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
        
        model = XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            n_jobs=-1,
            eval_metric='logloss'
        )
        model.fit(X_train, y_train)
        
        self.models['XGBoost'] = model
        print("XGBoost training completed!")
        return model
    
    def train_isolation_forest(self, X_train, contamination=0.01):
        """Train Isolation Forest for anomaly detection"""
        print("\n" + "="*50)
        print("Training Isolation Forest...")
        print("="*50)
        
        model = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train)
        
        self.models['Isolation Forest'] = model
        print("Isolation Forest training completed!")
        return model
    
    def evaluate_model(self, model, X_test, y_test, model_name):
        """Evaluate model performance"""
        print(f"\n{'='*50}")
        print(f"Evaluating {model_name}")
        print('='*50)
        
        # Make predictions
        if model_name == 'Isolation Forest':
            # Isolation Forest returns -1 for anomalies, 1 for normal
            y_pred = model.predict(X_test)
            y_pred = np.where(y_pred == -1, 1, 0)  # Convert to 0/1
            y_pred_proba = model.score_samples(X_test)
        else:
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Legitimate', 'Fraud']))
        
        # Confusion Matrix
        print("\nConfusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(cm)
        print(f"\nTrue Negatives: {cm[0][0]}")
        print(f"False Positives: {cm[0][1]}")
        print(f"False Negatives: {cm[1][0]}")
        print(f"True Positives: {cm[1][1]}")
        
        # ROC-AUC Score
        if y_pred_proba is not None:
            try:
                roc_auc = roc_auc_score(y_test, y_pred_proba)
                print(f"\nROC-AUC Score: {roc_auc:.4f}")
            except:
                print("\nROC-AUC Score: Not available")
        
        return y_pred, y_pred_proba
    
    def train_all_models(self, X_train, y_train, use_smote=True):
        """Train all models"""
        print("\n" + "="*60)
        print("STARTING MODEL TRAINING PIPELINE")
        print("="*60)
        
        # Handle class imbalance
        if use_smote:
            X_train_balanced, y_train_balanced = self.handle_class_imbalance(X_train, y_train)
        else:
            X_train_balanced, y_train_balanced = X_train, y_train
        
        # Train models
        self.train_logistic_regression(X_train_balanced, y_train_balanced)
        self.train_decision_tree(X_train_balanced, y_train_balanced)
        self.train_random_forest(X_train_balanced, y_train_balanced)
        self.train_xgboost(X_train_balanced, y_train_balanced)
        
        # Train Isolation Forest on original data (anomaly detection)
        self.train_isolation_forest(X_train)
        
        print("\n" + "="*60)
        print("ALL MODELS TRAINED SUCCESSFULLY")
        print("="*60)
        
        return self.models
    
    def compare_models(self, X_test, y_test):
        """Compare all trained models"""
        print("\n" + "="*60)
        print("MODEL COMPARISON")
        print("="*60)
        
        results = {}
        
        for model_name, model in self.models.items():
            y_pred, y_pred_proba = self.evaluate_model(model, X_test, y_test, model_name)
            
            # Store results
            from sklearn.metrics import precision_score, recall_score, f1_score
            results[model_name] = {
                'precision': precision_score(y_test, y_pred),
                'recall': recall_score(y_test, y_pred),
                'f1_score': f1_score(y_test, y_pred)
            }
            
            if y_pred_proba is not None:
                try:
                    results[model_name]['roc_auc'] = roc_auc_score(y_test, y_pred_proba)
                except:
                    results[model_name]['roc_auc'] = None
        
        # Display comparison
        results_df = pd.DataFrame(results).T
        print("\n" + "="*60)
        print("RESULTS SUMMARY")
        print("="*60)
        print(results_df.to_string())
        
        # Find best model based on F1 score
        best_model_name = results_df['f1_score'].idxmax()
        self.best_model_name = best_model_name
        self.best_model = self.models[best_model_name]
        
        print(f"\n🏆 Best Model: {best_model_name}")
        print(f"F1 Score: {results_df.loc[best_model_name, 'f1_score']:.4f}")
        
        return results_df
    
    def save_models(self, path='models/'):
        """Save all trained models"""
        os.makedirs(path, exist_ok=True)
        
        for model_name, model in self.models.items():
            filename = model_name.lower().replace(' ', '_') + '.pkl'
            filepath = os.path.join(path, filename)
            joblib.dump(model, filepath)
            print(f"Saved {model_name} to {filepath}")
        
        # Save best model separately
        if self.best_model:
            joblib.dump(self.best_model, os.path.join(path, 'best_model.pkl'))
            print(f"\n✅ Best model ({self.best_model_name}) saved as best_model.pkl")
    
    def load_model(self, model_path):
        """Load a saved model"""
        model = joblib.load(model_path)
        print(f"Model loaded from {model_path}")
        return model


if __name__ == "__main__":
    # Load processed data
    print("Loading processed data...")
    X_train = pd.read_csv('data/processed/X_train.csv')
    X_test = pd.read_csv('data/processed/X_test.csv')
    y_train = pd.read_csv('data/processed/y_train.csv').values.ravel()
    y_test = pd.read_csv('data/processed/y_test.csv').values.ravel()
    
    # Initialize and train models
    fraud_models = FraudDetectionModels()
    fraud_models.train_all_models(X_train, y_train, use_smote=True)
    
    # Compare models
    results = fraud_models.compare_models(X_test, y_test)
    
    # Save models
    fraud_models.save_models()
    
    print("\n✅ Model training pipeline completed successfully!")
