"""
Legacy Sensor Simulation Demo (Tri-axial Accelerometer & Gyroscope)
Demonstration script for synthetic 50Hz IMU sensor classification using Random Forest.
NOTE: This is a standalone simulation demo retained for legacy reference.
The primary project pipeline is Camera-Based MoveNet Pose Estimation (ml_pipeline/train_model.py).
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import json

ACTIVITIES = ["WALKING", "RUNNING", "SITTING", "STANDING", "FALLING", "JUMPING"]

def generate_synthetic_sensor_data(n_samples_per_activity=200, window_size=50):
    np.random.seed(42)
    records = []
    
    activity_profiles = {
        "WALKING":  {"mean": [0.2, 0.8, 0.3],  "var": [0.4, 0.5, 0.3],  "freq": 1.8},
        "RUNNING":  {"mean": [0.5, 1.6, 0.8],  "var": [1.2, 1.5, 1.1],  "freq": 3.2},
        "SITTING":  {"mean": [0.02, 0.98, 0.05], "var": [0.02, 0.03, 0.02], "freq": 0.1},
        "STANDING": {"mean": [0.01, 1.0, 0.02],  "var": [0.03, 0.02, 0.03], "freq": 0.1},
        "FALLING":  {"mean": [2.5, 0.1, 2.2],  "var": [2.8, 3.1, 2.5],  "freq": 0.5},
        "JUMPING":  {"mean": [0.3, 2.1, 0.4],  "var": [1.8, 2.4, 1.5],  "freq": 2.2},
    }

    for label_idx, activity in enumerate(ACTIVITIES):
        profile = activity_profiles[activity]
        for _ in range(n_samples_per_activity):
            t = np.linspace(0, 1, window_size)
            ax = profile["mean"][0] + profile["var"][0] * np.sin(2 * np.pi * profile["freq"] * t) + np.random.normal(0, 0.1, window_size)
            ay = profile["mean"][1] + profile["var"][1] * np.cos(2 * np.pi * profile["freq"] * t) + np.random.normal(0, 0.1, window_size)
            az = profile["mean"][2] + profile["var"][2] * np.sin(2 * np.pi * profile["freq"] * t + 1) + np.random.normal(0, 0.1, window_size)
            
            gx = profile["var"][0] * 0.5 * np.cos(2 * np.pi * profile["freq"] * t) + np.random.normal(0, 0.05, window_size)
            gy = profile["var"][1] * 0.5 * np.sin(2 * np.pi * profile["freq"] * t) + np.random.normal(0, 0.05, window_size)
            gz = profile["var"][2] * 0.5 * np.cos(2 * np.pi * profile["freq"] * t + 0.5) + np.random.normal(0, 0.05, window_size)
            
            features = {
                "ax_mean": np.mean(ax), "ax_std": np.std(ax), "ax_max": np.max(ax), "ax_min": np.min(ax),
                "ay_mean": np.mean(ay), "ay_std": np.std(ay), "ay_max": np.max(ay), "ay_min": np.min(ay),
                "az_mean": np.mean(az), "az_std": np.std(az), "az_max": np.max(az), "az_min": np.min(az),
                "gx_mean": np.mean(gx), "gx_std": np.std(gx),
                "gy_mean": np.mean(gy), "gy_std": np.std(gy),
                "gz_mean": np.mean(gz), "gz_std": np.std(gz),
                "sma": np.mean(np.abs(ax) + np.abs(ay) + np.abs(az)),
                "svm_mean": np.mean(np.sqrt(ax**2 + ay**2 + az**2)),
                "svm_std": np.std(np.sqrt(ax**2 + ay**2 + az**2)),
                "energy_ax": np.sum(np.square(np.fft.rfft(ax))) / window_size,
                "energy_ay": np.sum(np.square(np.fft.rfft(ay))) / window_size,
                "energy_az": np.sum(np.square(np.fft.rfft(az))) / window_size,
                "activity": activity,
                "label": label_idx
            }
            records.append(features)
            
    return pd.DataFrame(records)

def run_sensor_demo():
    print("=" * 60)
    print("SENSOR SIMULATION DEMO (LEGACY BENCHMARK)")
    print("=" * 60)
    print("WARNING: This is a synthetic sensor demonstration only.")
    print("It does NOT represent camera-based or real-world model accuracy.\n")
    df = generate_synthetic_sensor_data()
    feature_cols = [c for c in df.columns if c not in ["activity", "label"]]
    X = df[feature_cols]
    y = df["label"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    rf = RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Synthetic Sensor Test Accuracy: {acc * 100:.2f}% (Synthetic Demo Result)\n")
    print(classification_report(y_test, y_pred, target_names=ACTIVITIES))

if __name__ == "__main__":
    run_sensor_demo()

