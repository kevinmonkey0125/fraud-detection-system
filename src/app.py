from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import pandas as pd
import joblib
import os
import traceback

# Import custom preprocessing module (Modularized code)
from preprocessing import generate_basic_features

# Initialize the Application
app = FastAPI(title="Fraud Detection API", version="1.0")

# --- 1. Define Input Data Schema ---
# This class defines the expected data types for the API request body.
# In a production environment, this should include all raw fields from the dataset.
class TransactionInput(BaseModel):
    TransactionID: int
    TransactionDT: int
    TransactionAmt: float
    ProductCD: str
    card1: int
    card2: Optional[float] = None
    card3: Optional[float] = None
    addr1: Optional[float] = None
    addr2: Optional[float] = None
    dist1: Optional[float] = None
    P_emaildomain: Optional[str] = None
    R_emaildomain: Optional[str] = None  # <--- 關鍵就是這裡！
    D1: Optional[float] = None
    # Add other necessary fields here as per your dataset...

# --- 2. Load Model and Artifacts on Startup ---
# Global variables to store the model and feature list in memory
model = None
model_features = None

@app.on_event("startup")
def load_artifacts():
    global model, model_features
    
    # Define paths relative to the src directory
    model_path = "../models/lgbm_fraud_model.pkl"
    features_path = "../models/model_features.pkl"
    
    # Load the trained model
    if os.path.exists(model_path):
        model = joblib.load(model_path)
        print(f"[INFO] Model loaded successfully from {model_path}")
    else:
        print("[ERROR] Model file not found! Please train the model first.")

    # Load the list of features used during training
    # This is crucial for aligning the input columns with the model's expectations
    if os.path.exists(features_path):
        model_features = joblib.load(features_path)
        print(f"[INFO] Feature list loaded ({len(model_features)} features)")
    else:
        print("[ERROR] Feature list not found! Inference might fail due to column mismatch.")

# --- 3. Prediction Endpoint ---
@app.post("/predict")
def predict(input_data: TransactionInput):
    # Ensure the model is loaded before processing
    if not model:
        raise HTTPException(status_code=500, detail="Model is not loaded")

    try:
        # A. Convert input data to DataFrame
        data_dict = input_data.dict()
        df = pd.DataFrame([data_dict])

        # B. Execute Basic Feature Engineering
        # Note: We only run basic features here. 
        # Aggregated features (UID statistics) are skipped because they require historical data 
        # which is usually retrieved from a Feature Store (e.g., Redis) in production.
        df = generate_basic_features(df)
        
        # C. Column Alignment (Crucial Step)
        # The model expects specific columns (e.g., 50 features).
        # The current dataframe might only have 10 features derived from input.
        # We must fill missing features with 0 (or NaN) to prevent model errors.
        if model_features is not None:
            for col in model_features:
                if col not in df.columns:
                    df[col] = 0  # Fill missing features with 0
            
            # Reorder columns to match the training data structure exactly
            df = df[model_features]

            ########這一小段for是硬加的 讓gamil的資料前處理失誤可以執行
            for col in df.columns:
                if df[col].dtype == 'object':
                    # 簡單粗暴：如果有文字，就填 -1，並轉成 int
                    df[col] = -1 
                    df[col] = df[col].astype(int)

        # D. Perform Prediction
        # [0] is used to get the first (and only) prediction result
        prob = model.predict(df)[0]
        
        # E. Construct Response
        # Fraud threshold is set to 0.5
        result = {
            "transaction_id": input_data.TransactionID,
            "fraud_probability": round(float(prob), 4),
            "is_fraud": bool(prob > 0.5),
            "risk_level": "HIGH" if prob > 0.8 else ("MEDIUM" if prob > 0.5 else "LOW")
        }
        return result

    except Exception as e:
        # Log the full error trace to the console for debugging
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

# --- 4. Health Check Endpoint ---
@app.get("/")
def health_check():
    return {
        "status": "online", 
        "model_loaded": model is not None
    }