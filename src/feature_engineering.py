"""
Feature Engineering Module for Credit Card Fraud Detection
Creates advanced features to improve model performance
"""

import pandas as pd
import numpy as np


class FeatureEngineer:
    """Advanced feature engineering for fraud detection"""
    
    def __init__(self, df):
        self.df = df.copy()
        
    def create_amount_features(self):
        """Create features based on transaction amount"""
        print("Creating amount-based features...")
        
        # Log transformation for amount
        self.df['Amount_Log'] = np.log1p(self.df['Amount'])
        
        # Amount bins
        self.df['Amount_Bin'] = pd.cut(self.df['Amount'], 
                                       bins=[0, 100, 500, 1000, 5000, np.inf],
                                       labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])
        
        # Z-score for amount (outlier detection)
        self.df['Amount_Zscore'] = (self.df['Amount'] - self.df['Amount'].mean()) / self.df['Amount'].std()
        
        return self.df
    
    def create_merchant_features(self):
        """Create merchant-based risk features"""
        print("Creating merchant-based features...")
        
        # Merchant transaction count
        merchant_counts = self.df.groupby('MerchantID').size()
        self.df['Merchant_TransactionCount'] = self.df['MerchantID'].map(merchant_counts)
        
        # Merchant fraud rate
        merchant_fraud_rate = self.df.groupby('MerchantID')['IsFraud'].mean()
        self.df['Merchant_FraudRate'] = self.df['MerchantID'].map(merchant_fraud_rate)
        
        # Merchant average amount
        merchant_avg_amount = self.df.groupby('MerchantID')['Amount'].mean()
        self.df['Merchant_AvgAmount'] = self.df['MerchantID'].map(merchant_avg_amount)
        
        # Deviation from merchant average
        self.df['Amount_DevFromMerchantAvg'] = self.df['Amount'] - self.df['Merchant_AvgAmount']
        
        return self.df
    
    def create_location_features(self):
        """Create location-based risk features"""
        print("Creating location-based features...")
        
        # Location transaction count
        location_counts = self.df.groupby('Location').size()
        self.df['Location_TransactionCount'] = self.df['Location'].map(location_counts)
        
        # Location fraud rate
        location_fraud_rate = self.df.groupby('Location')['IsFraud'].mean()
        self.df['Location_FraudRate'] = self.df['Location'].map(location_fraud_rate)
        
        # Location average amount
        location_avg_amount = self.df.groupby('Location')['Amount'].mean()
        self.df['Location_AvgAmount'] = self.df['Location'].map(location_avg_amount)
        
        return self.df
    
    def create_temporal_features(self):
        """Create advanced temporal features"""
        print("Creating temporal features...")
        
        if 'TransactionDate' not in self.df.columns:
            return self.df
        
        # Ensure datetime format
        if not pd.api.types.is_datetime64_any_dtype(self.df['TransactionDate']):
            self.df['TransactionDate'] = pd.to_datetime(self.df['TransactionDate'])
        
        # Sort by date for rolling features
        self.df = self.df.sort_values('TransactionDate')
        
        # Hour categories (risk-based)
        self.df['IsNightTime'] = ((self.df['Hour'] >= 0) & (self.df['Hour'] < 6)).astype(int)
        self.df['IsBusinessHours'] = ((self.df['Hour'] >= 9) & (self.df['Hour'] < 17)).astype(int)
        
        # Day of month features
        self.df['IsMonthStart'] = (self.df['Day'] <= 5).astype(int)
        self.df['IsMonthEnd'] = (self.df['Day'] >= 25).astype(int)
        
        return self.df
    
    def create_transaction_type_features(self):
        """Create features based on transaction type"""
        print("Creating transaction type features...")
        
        # Refund flag (refunds might have different fraud patterns)
        if 'TransactionType' in self.df.columns:
            self.df['IsRefund'] = (self.df['TransactionType'] == 'refund').astype(int)
            
            # Transaction type fraud rate
            type_fraud_rate = self.df.groupby('TransactionType')['IsFraud'].mean()
            self.df['TransactionType_FraudRate'] = self.df['TransactionType'].map(type_fraud_rate)
        
        return self.df
    
    def create_interaction_features(self):
        """Create interaction features between important variables"""
        print("Creating interaction features...")
        
        # Amount x Hour interaction
        self.df['Amount_Hour_Interaction'] = self.df['Amount'] * self.df['Hour']
        
        # Amount x Weekend interaction
        self.df['Amount_Weekend_Interaction'] = self.df['Amount'] * self.df['IsWeekend']
        
        # Merchant fraud rate x Amount
        if 'Merchant_FraudRate' in self.df.columns:
            self.df['MerchantRisk_Amount'] = self.df['Merchant_FraudRate'] * self.df['Amount']
        
        return self.df
    
    def create_aggregated_features(self):
        """Create aggregated features for risk scoring"""
        print("Creating aggregated risk features...")
        
        # Composite risk score
        risk_features = []
        
        if 'Merchant_FraudRate' in self.df.columns:
            risk_features.append(self.df['Merchant_FraudRate'])
        
        if 'Location_FraudRate' in self.df.columns:
            risk_features.append(self.df['Location_FraudRate'])
        
        if 'Amount_Zscore' in self.df.columns:
            risk_features.append(np.abs(self.df['Amount_Zscore']) / 10)  # Normalize
        
        if risk_features:
            self.df['Composite_RiskScore'] = np.mean(risk_features, axis=0)
        
        return self.df
    
    def run_feature_engineering(self):
        """Execute all feature engineering steps"""
        print("\n" + "="*50)
        print("STARTING FEATURE ENGINEERING")
        print("="*50 + "\n")
        
        self.create_amount_features()
        self.create_merchant_features()
        self.create_location_features()
        self.create_temporal_features()
        self.create_transaction_type_features()
        self.create_interaction_features()
        self.create_aggregated_features()
        
        print("\n" + "="*50)
        print("FEATURE ENGINEERING COMPLETED")
        print(f"Total features: {len(self.df.columns)}")
        print("="*50 + "\n")
        
        return self.df


if __name__ == "__main__":
    # Example usage
    from data_preprocessing import DataPreprocessor
    
    # Load and preprocess data
    preprocessor = DataPreprocessor()
    preprocessor.load_data()
    preprocessor.handle_missing_values()
    preprocessor.parse_datetime_features()
    preprocessor.encode_categorical_features()
    
    # Apply feature engineering
    engineer = FeatureEngineer(preprocessor.df)
    df_engineered = engineer.run_feature_engineering()
    
    print("Engineered features:")
    print(df_engineered.columns.tolist())
