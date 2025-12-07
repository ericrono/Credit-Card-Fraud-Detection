"""
FastAPI Backend for Credit Card Fraud Detection
Provides REST API endpoints for real-time fraud prediction
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
import os

# Initialize FastAPI app
app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Real-time fraud detection API using machine learning",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model and preprocessor
MODEL_PATH = "../models/best_model.pkl"
PREPROCESSOR_PATH = "../models/preprocessor.pkl"

try:
    model = joblib.load(MODEL_PATH)
    preprocessor_data = joblib.load(PREPROCESSOR_PATH)
    scaler = preprocessor_data['scaler']
    label_encoders = preprocessor_data['label_encoders']
    print("✅ Model and preprocessor loaded successfully")
except Exception as e:
    print(f"⚠️ Warning: Could not load model - {e}")
    model = None
    scaler = None
    label_encoders = None


# Pydantic models for request/response
class Transaction(BaseModel):
    Amount: float = Field(..., description="Transaction amount", example=1500.00)
    MerchantID: int = Field(..., description="Merchant identifier", example=123)
    TransactionType: str = Field(..., description="Type of transaction", example="purchase")
    Location: str = Field(..., description="Transaction location", example="New York")
    TransactionDate: str = Field(..., description="Transaction datetime", example="2024-12-06 14:30:00")
    
    class Config:
        schema_extra = {
            "example": {
                "Amount": 1500.00,
                "MerchantID": 123,
                "TransactionType": "purchase",
                "Location": "New York",
                "TransactionDate": "2024-12-06 14:30:00"
            }
        }


class PredictionResponse(BaseModel):
    transaction_id: Optional[str] = None
    is_fraud: bool
    fraud_probability: float
    risk_level: str
    timestamp: str


class BatchPredictionRequest(BaseModel):
    transactions: List[Transaction]


class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]
    total_transactions: int
    fraud_count: int
    fraud_percentage: float


def preprocess_transaction(transaction: Transaction) -> pd.DataFrame:
    """Preprocess a single transaction for prediction"""
    
    # Parse datetime
    trans_date = pd.to_datetime(transaction.TransactionDate)
    
    # Extract temporal features
    hour = trans_date.hour
    day_of_week = trans_date.dayofweek
    day = trans_date.day
    month = trans_date.month
    is_weekend = 1 if day_of_week >= 5 else 0
    
    # Encode transaction type
    trans_type_encoded = 0
    if label_encoders and 'TransactionType' in label_encoders:
        try:
            trans_type_encoded = label_encoders['TransactionType'].transform([transaction.TransactionType])[0]
        except:
            trans_type_encoded = 0
    
    # Encode location
    location_encoded = 0
    if label_encoders and 'Location' in label_encoders:
        try:
            location_encoded = label_encoders['Location'].transform([transaction.Location])[0]
        except:
            location_encoded = 0
    
    # Time of day encoding
    if 0 <= hour < 6:
        time_of_day = 0  # Night
    elif 6 <= hour < 12:
        time_of_day = 1  # Morning
    elif 12 <= hour < 18:
        time_of_day = 2  # Afternoon
    else:
        time_of_day = 3  # Evening
    
    # Create feature dictionary
    features = {
        'Amount': transaction.Amount,
        'MerchantID': transaction.MerchantID,
        'TransactionType_Encoded': trans_type_encoded,
        'Location_Encoded': location_encoded,
        'Hour': hour,
        'DayOfWeek': day_of_week,
        'Day': day,
        'Month': month,
        'IsWeekend': is_weekend,
        'TimeOfDay_Encoded': time_of_day
    }
    
    # Convert to DataFrame
    df = pd.DataFrame([features])
    
    # Scale features
    if scaler:
        df_scaled = scaler.transform(df)
        df = pd.DataFrame(df_scaled, columns=df.columns)
    
    return df


def get_risk_level(probability: float) -> str:
    """Determine risk level based on fraud probability"""
    if probability < 0.3:
        return "Low"
    elif probability < 0.6:
        return "Medium"
    elif probability < 0.8:
        return "High"
    else:
        return "Critical"


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Credit Card Fraud Detection API",
        "version": "1.0.0",
        "status": "active",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "batch_predict": "/predict/batch",
            "docs": "/docs"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "timestamp": datetime.now().isoformat()
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict_fraud(transaction: Transaction):
    """
    Predict fraud for a single transaction
    
    Returns fraud probability and risk level
    """
    
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Preprocess transaction
        features = preprocess_transaction(transaction)
        
        # Make prediction
        prediction = model.predict(features)[0]
        
        # Get probability if available
        if hasattr(model, 'predict_proba'):
            probability = model.predict_proba(features)[0][1]
        else:
            probability = float(prediction)
        
        # Determine risk level
        risk_level = get_risk_level(probability)
        
        return PredictionResponse(
            is_fraud=bool(prediction),
            fraud_probability=round(float(probability), 4),
            risk_level=risk_level,
            timestamp=datetime.now().isoformat()
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_fraud_batch(request: BatchPredictionRequest):
    """
    Predict fraud for multiple transactions
    
    Returns predictions for all transactions with summary statistics
    """
    
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        predictions = []
        fraud_count = 0
        
        for idx, transaction in enumerate(request.transactions):
            # Preprocess transaction
            features = preprocess_transaction(transaction)
            
            # Make prediction
            prediction = model.predict(features)[0]
            
            # Get probability if available
            if hasattr(model, 'predict_proba'):
                probability = model.predict_proba(features)[0][1]
            else:
                probability = float(prediction)
            
            # Determine risk level
            risk_level = get_risk_level(probability)
            
            # Count frauds
            if prediction == 1:
                fraud_count += 1
            
            predictions.append(
                PredictionResponse(
                    transaction_id=f"TRANS_{idx+1}",
                    is_fraud=bool(prediction),
                    fraud_probability=round(float(probability), 4),
                    risk_level=risk_level,
                    timestamp=datetime.now().isoformat()
                )
            )
        
        total_transactions = len(request.transactions)
        fraud_percentage = (fraud_count / total_transactions * 100) if total_transactions > 0 else 0
        
        return BatchPredictionResponse(
            predictions=predictions,
            total_transactions=total_transactions,
            fraud_count=fraud_count,
            fraud_percentage=round(fraud_percentage, 2)
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {str(e)}")


@app.get("/model/info")
async def model_info():
    """Get information about the loaded model"""
    
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "model_type": type(model).__name__,
        "features": [
            "Amount", "MerchantID", "TransactionType_Encoded",
            "Location_Encoded", "Hour", "DayOfWeek", "Day",
            "Month", "IsWeekend", "TimeOfDay_Encoded"
        ],
        "model_loaded": True
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
