"""
Module for predicting risk scenarios based on sensor data.
Provides batch-level risk assessment functionality.
"""

import os
import joblib
import pandas as pd

def predict_batch_average(batch_df):
    """
    Predicts the risk scenario for a batch of readings by using the average values.
    
    Args:
        batch_df (pandas.DataFrame): DataFrame containing batch readings
        
    Returns:
        dict: Dictionary with predicted_label ('SAFE' or 'HIGH RISK') and risk_probability
    """
    # Calculate averages for the batch
    avg_vals = batch_df[["inside_temp", "outside_temp", "pressure", "vibration", "speed"]].mean()
    
    # Calculate temperature difference for model input
    temp_diff = float(avg_vals["inside_temp"]) - float(avg_vals["outside_temp"])
    
    try:
        # Load the risk prediction model
        model_path = os.path.join("models", "risk_predictor.pkl")
        model = joblib.load(model_path)
        
        # Prepare input features
        X = pd.DataFrame([{
            'inside_temp': float(avg_vals["inside_temp"]),
            'outside_temp': float(avg_vals["outside_temp"]),
            'temp_diff': temp_diff,
            'pressure': float(avg_vals["pressure"]),
            'vibration': float(avg_vals["vibration"]),
            'speed': float(avg_vals["speed"])
        }])
        
        # Make prediction
        pred_val = int(model.predict(X)[0])
        
        # Get probability if available (for random forest or other models that support predict_proba)
        risk_probability = 0.0
        try:
            # Get probability of the positive class (high risk)
            proba = model.predict_proba(X)[0]
            risk_probability = float(proba[1])  # Probability of class 1 (high risk)
        except (AttributeError, IndexError):
            # If model doesn't support predict_proba or other error
            risk_probability = float(pred_val)  # Use binary prediction as fallback
        
        # Determine label
        predicted_label = "HIGH RISK" if pred_val == 1 else "SAFE"
        
        return {
            "predicted_label": predicted_label,
            "risk_probability": risk_probability
        }
        
    except Exception as e:
        # Return safe default if model fails
        return {
            "predicted_label": "UNKNOWN",
            "risk_probability": 0.0
        }