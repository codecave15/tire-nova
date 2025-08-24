"""
Train a RandomForestClassifier on synthetic sensor data to predict risk.

Risk label (1 = High Risk, 0 = Safe):
- 1 if (inside_temp > 80) or (outside_temp > 45) or (pressure > 40) or (vibration > 5) or (speed > 120)
- 0 otherwise

Saves the trained model to `models/risk_predictor.pkl`.
"""

from __future__ import annotations

import os
from typing import List

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from modules.data_handler import simulate_reading


MODEL_PATH = os.path.join("models", "risk_predictor.pkl")


def generate_synthetic_dataset(num_samples: int = 1000) -> pd.DataFrame:
	rows: List[dict] = []
	for _ in range(num_samples):
		reading = simulate_reading()
		risk = int(
			(reading["inside_temp"] > 80.0)
			or (reading["outside_temp"] > 45.0)
			or (reading["pressure"] > 40.0)
			or (reading["vibration"] > 5.0)
			or (reading["speed"] > 120.0)
		)
		reading_with_label = {**reading, "risk": risk}
		rows.append(reading_with_label)
	return pd.DataFrame(rows)


def train_and_save_risk_model(num_samples: int = 1000, model_path: str = MODEL_PATH) -> str:
	df = generate_synthetic_dataset(num_samples)
	
	# Add engineered features
	df["temp_diff"] = df["inside_temp"] - df["outside_temp"]  # Temperature difference
	
	# Use both original and engineered features
	feature_columns = ["inside_temp", "outside_temp", "temp_diff", "pressure", "vibration", "speed"]
	X = df[feature_columns]
	y = df["risk"]

	model = RandomForestClassifier(n_estimators=200, max_depth=None, random_state=42, n_jobs=-1)
	model.fit(X, y)

	os.makedirs(os.path.dirname(model_path), exist_ok=True)
	joblib.dump(model, model_path)
	return model_path


if __name__ == "__main__":
	path = train_and_save_risk_model(1000, MODEL_PATH)
	print(f"Saved risk model to: {path}")
