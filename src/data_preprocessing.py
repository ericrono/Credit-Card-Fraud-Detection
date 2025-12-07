"""
Data Preprocessing Module for Credit Card Fraud Detection
Handles data loading, cleaning, and initial preprocessing
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os


class DataPreprocessor:
    """Handles all data preprocessing operations"""
    
    def __init__(self, data_path='Dataset/credit_card_fraud_dataset.csv'):
        self.data_path = data_path
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.df = None
        
    def load_data(self):
        """Load the dataset from CSV"""
        print(f"Loading data from {self.data_path}...")
        self.df = pd.read_csv(self.data_path)
        print(f"Data loaded successfully. Shape: {self.df.shape}")
        return self.df
    
    def explore_data(self):
        """Basic data exploration"""
        print("\n=== Data Overview ===")
        print(self.df.info())
        print("\n=== First Few Rows ===")
        print(self.df.head())
        print("\n=== Statistical Summary ===")
        print(self.df.describe())
        print("\n=== Missing Values ===")
        print(self.df.isnull().sum())
        print("\n=== Class Distribution ===")
        print(self.df['IsFraud'].value_counts())
        print(f"Fraud Percentage: {self.df['IsFraud'].mean() * 100:.2f}%")
        
    def handle_missing_values(self):
        """Handle missing values in the dataset"""
        if self.df.isnull().sum().sum() > 0:
            print("Handling missing values...")
            # Fill numerical columns with median
            numerical_cols = self.df.select_dtypes(include=[np.number]).columns
            for col in numerical_cols:
                if self.df[col].isnull().sum() > 0:
                    self.df[col].fillna(self.df[col].median(), inplace=True)
            
            # Fill categorical columns with mode
            categorical_cols = self.df.select_dtypes(include=['object']).columns
            for col in categorical_cols:
                if self.df[col].isnull().sum() > 0:
                    self.df[col].fillna(self.df[col].mode()[0], inplace=True)
        else:
            print("No missing values found.")
        
        return self.df
    
    def encode_categorical_features(self):
        """Encode categorical features"""
        print("Encoding categorical features...")
        
        # Encode TransactionType
        if 'TransactionType' in self.df.columns:
            le_type = LabelEncoder()
            self.df['TransactionType_Encoded'] = le_type.fit_transform(self.df['TransactionType'])
            self.label_encoders['TransactionType'] = le_type
        
        # Encode Location
        if 'Location' in self.df.columns:
            le_location = LabelEncoder()
            self.df['Location_Encoded'] = le_location.fit_transform(self.df['Location'])
            self.label_encoders['Location'] = le_location
        
        return self.df
    
    def parse_datetime_features(self):
        """Extract features from TransactionDate"""
        print("Parsing datetime features...")
        
        if 'TransactionDate' in self.df.columns:
            self.df['TransactionDate'] = pd.to_datetime(self.df['TransactionDate'])
            
            # Extract temporal features
            self.df['Hour'] = self.df['TransactionDate'].dt.hour
            self.df['DayOfWeek'] = self.df['TransactionDate'].dt.dayofweek
            self.df['Day'] = self.df['TransactionDate'].dt.day
            self.df['Month'] = self.df['TransactionDate'].dt.month
            self.df['IsWeekend'] = (self.df['DayOfWeek'] >= 5).astype(int)
            
            # Time of day categories
            self.df['TimeOfDay'] = pd.cut(self.df['Hour'], 
                                          bins=[0, 6, 12, 18, 24],
                                          labels=['Night', 'Morning', 'Afternoon', 'Evening'],
                                          include_lowest=True)
            self.df['TimeOfDay_Encoded'] = LabelEncoder().fit_transform(self.df['TimeOfDay'])
        
        return self.df
    
    def prepare_features(self):
        """Prepare final feature set for modeling"""
        print("Preparing features for modeling...")
        
        # Define feature columns
        feature_cols = [
            'Amount', 'MerchantID', 'TransactionType_Encoded', 
            'Location_Encoded', 'Hour', 'DayOfWeek', 'Day', 
            'Month', 'IsWeekend', 'TimeOfDay_Encoded'
        ]
        
        # Ensure all feature columns exist
        available_features = [col for col in feature_cols if col in self.df.columns]
        
        X = self.df[available_features]
        y = self.df['IsFraud']
        
        return X, y
    
    def split_data(self, X, y, test_size=0.2, random_state=42):
        """Split data into train and test sets"""
        print(f"Splitting data (test_size={test_size})...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        print(f"Train set: {X_train.shape}, Test set: {X_test.shape}")
        return X_train, X_test, y_train, y_test
    
    def scale_features(self, X_train, X_test):
        """Scale numerical features"""
        print("Scaling features...")
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Convert back to DataFrame
        X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
        X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)
        
        return X_train_scaled, X_test_scaled
    
    def save_preprocessor(self, path='models/preprocessor.pkl'):
        """Save the preprocessor objects"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({
            'scaler': self.scaler,
            'label_encoders': self.label_encoders
        }, path)
        print(f"Preprocessor saved to {path}")
    
    def load_preprocessor(self, path='models/preprocessor.pkl'):
        """Load the preprocessor objects"""
        preprocessor = joblib.load(path)
        self.scaler = preprocessor['scaler']
        self.label_encoders = preprocessor['label_encoders']
        print(f"Preprocessor loaded from {path}")
    
    def run_full_pipeline(self):
        """Execute the complete preprocessing pipeline"""
        print("\n" + "="*50)
        print("STARTING DATA PREPROCESSING PIPELINE")
        print("="*50 + "\n")
        
        # Load data
        self.load_data()
        
        # Explore data
        self.explore_data()
        
        # Handle missing values
        self.handle_missing_values()
        
        # Parse datetime features
        self.parse_datetime_features()
        
        # Encode categorical features
        self.encode_categorical_features()
        
        # Prepare features
        X, y = self.prepare_features()
        
        # Split data
        X_train, X_test, y_train, y_test = self.split_data(X, y)
        
        # Scale features
        X_train_scaled, X_test_scaled = self.scale_features(X_train, X_test)
        
        # Save preprocessor
        self.save_preprocessor()
        
        print("\n" + "="*50)
        print("PREPROCESSING PIPELINE COMPLETED")
        print("="*50 + "\n")
        
        return X_train_scaled, X_test_scaled, y_train, y_test, self.df


if __name__ == "__main__":
    # Run preprocessing pipeline
    preprocessor = DataPreprocessor()
    X_train, X_test, y_train, y_test, df = preprocessor.run_full_pipeline()
    
    # Save processed data
    print("Saving processed data...")
    os.makedirs('data/processed', exist_ok=True)
    X_train.to_csv('data/processed/X_train.csv', index=False)
    X_test.to_csv('data/processed/X_test.csv', index=False)
    y_train.to_csv('data/processed/y_train.csv', index=False)
    y_test.to_csv('data/processed/y_test.csv', index=False)
    print("Processed data saved successfully!")
