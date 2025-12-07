"""
Utility Functions for Credit Card Fraud Detection
Common helper functions used across the project
"""

import pandas as pd
import numpy as np
import joblib
import json
from datetime import datetime
import os


def load_config(config_path='config.json'):
    """Load configuration from JSON file"""
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            return json.load(f)
    return {}


def save_config(config, config_path='config.json'):
    """Save configuration to JSON file"""
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=4)


def load_model(model_path):
    """Load a saved model"""
    try:
        model = joblib.load(model_path)
        print(f"✅ Model loaded from {model_path}")
        return model
    except Exception as e:
        print(f"❌ Error loading model: {str(e)}")
        return None


def save_model(model, model_path):
    """Save a model to disk"""
    try:
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(model, model_path)
        print(f"✅ Model saved to {model_path}")
        return True
    except Exception as e:
        print(f"❌ Error saving model: {str(e)}")
        return False


def calculate_fraud_metrics(y_true, y_pred):
    """Calculate fraud-specific metrics"""
    from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
    
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, zero_division=0)
    }
    
    return metrics


def print_metrics(metrics, model_name="Model"):
    """Print metrics in a formatted way"""
    print(f"\n{'='*50}")
    print(f"Metrics for {model_name}")
    print('='*50)
    for metric, value in metrics.items():
        print(f"{metric.capitalize():15s}: {value:.4f}")
    print('='*50 + "\n")


def create_transaction_features(transaction_dict):
    """
    Create features from a transaction dictionary
    Used for real-time prediction
    """
    # Parse datetime
    trans_date = pd.to_datetime(transaction_dict['TransactionDate'])
    
    features = {
        'Amount': float(transaction_dict['Amount']),
        'MerchantID': int(transaction_dict['MerchantID']),
        'Hour': trans_date.hour,
        'DayOfWeek': trans_date.dayofweek,
        'Day': trans_date.day,
        'Month': trans_date.month,
        'IsWeekend': 1 if trans_date.dayofweek >= 5 else 0,
    }
    
    # Time of day encoding
    hour = trans_date.hour
    if 0 <= hour < 6:
        features['TimeOfDay_Encoded'] = 0  # Night
    elif 6 <= hour < 12:
        features['TimeOfDay_Encoded'] = 1  # Morning
    elif 12 <= hour < 18:
        features['TimeOfDay_Encoded'] = 2  # Afternoon
    else:
        features['TimeOfDay_Encoded'] = 3  # Evening
    
    return features


def get_risk_level(fraud_probability):
    """
    Determine risk level based on fraud probability
    
    Args:
        fraud_probability: Float between 0 and 1
    
    Returns:
        Risk level string and color
    """
    if fraud_probability < 0.3:
        return "Low", "green"
    elif fraud_probability < 0.6:
        return "Medium", "yellow"
    elif fraud_probability < 0.8:
        return "High", "orange"
    else:
        return "Critical", "red"


def format_currency(amount):
    """Format amount as currency"""
    return f"${amount:,.2f}"


def format_percentage(value):
    """Format value as percentage"""
    return f"{value * 100:.2f}%"


def log_prediction(transaction, prediction, probability, log_file='logs/predictions.log'):
    """Log prediction to file"""
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    log_entry = {
        'timestamp': datetime.now().isoformat(),
        'transaction': transaction,
        'prediction': int(prediction),
        'probability': float(probability)
    }
    
    with open(log_file, 'a') as f:
        f.write(json.dumps(log_entry) + '\n')


def calculate_class_weights(y):
    """Calculate class weights for imbalanced data"""
    from sklearn.utils.class_weight import compute_class_weight
    
    classes = np.unique(y)
    weights = compute_class_weight('balanced', classes=classes, y=y)
    
    return dict(zip(classes, weights))


def get_feature_names():
    """Get standard feature names used in the project"""
    return [
        'Amount',
        'MerchantID',
        'TransactionType_Encoded',
        'Location_Encoded',
        'Hour',
        'DayOfWeek',
        'Day',
        'Month',
        'IsWeekend',
        'TimeOfDay_Encoded'
    ]


def validate_transaction(transaction):
    """
    Validate transaction data
    
    Args:
        transaction: Dictionary with transaction data
    
    Returns:
        (is_valid, error_message)
    """
    required_fields = ['Amount', 'MerchantID', 'TransactionType', 'Location', 'TransactionDate']
    
    # Check required fields
    for field in required_fields:
        if field not in transaction:
            return False, f"Missing required field: {field}"
    
    # Validate amount
    try:
        amount = float(transaction['Amount'])
        if amount <= 0:
            return False, "Amount must be positive"
    except ValueError:
        return False, "Invalid amount format"
    
    # Validate merchant ID
    try:
        merchant_id = int(transaction['MerchantID'])
        if merchant_id <= 0:
            return False, "Merchant ID must be positive"
    except ValueError:
        return False, "Invalid merchant ID format"
    
    # Validate transaction type
    valid_types = ['purchase', 'refund']
    if transaction['TransactionType'].lower() not in valid_types:
        return False, f"Transaction type must be one of: {valid_types}"
    
    # Validate date
    try:
        pd.to_datetime(transaction['TransactionDate'])
    except:
        return False, "Invalid date format"
    
    return True, None


def generate_sample_transaction():
    """Generate a sample transaction for testing"""
    return {
        'Amount': np.random.uniform(10, 5000),
        'MerchantID': np.random.randint(1, 1000),
        'TransactionType': np.random.choice(['purchase', 'refund']),
        'Location': np.random.choice(['New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix']),
        'TransactionDate': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }


def print_banner(text, char='=', width=70):
    """Print a formatted banner"""
    print('\n' + char * width)
    print(f"  {text}")
    print(char * width + '\n')


def create_directory_structure():
    """Create necessary directories for the project"""
    directories = [
        'data/processed',
        'models',
        'reports',
        'logs',
        'notebooks',
        'tests'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✅ Created directory: {directory}")


def get_project_info():
    """Get project information"""
    return {
        'name': 'Credit Card Fraud Detection',
        'version': '1.0.0',
        'author': 'Your Name',
        'description': 'End-to-end ML system for detecting credit card fraud',
        'technologies': [
            'Python', 'Scikit-learn', 'XGBoost', 'TensorFlow',
            'FastAPI', 'Streamlit', 'Pandas', 'NumPy'
        ]
    }


if __name__ == "__main__":
    # Test utilities
    print_banner("Testing Utility Functions")
    
    # Test sample transaction generation
    sample = generate_sample_transaction()
    print("Sample Transaction:")
    print(json.dumps(sample, indent=2))
    
    # Test validation
    is_valid, error = validate_transaction(sample)
    print(f"\nValidation: {'✅ Valid' if is_valid else f'❌ Invalid - {error}'}")
    
    # Test risk level
    for prob in [0.1, 0.4, 0.7, 0.9]:
        level, color = get_risk_level(prob)
        print(f"Probability {prob:.1f}: {level} ({color})")
    
    # Test directory creation
    print("\nCreating directory structure...")
    create_directory_structure()
    
    print("\n✅ All utility functions working correctly!")
