# Human Activity Recognition (HAR) - Machine Learning Pipeline

This module implements the complete machine learning workflow corresponding to the **Human Activity Recognition System** project featured in Logith's portfolio and resume.

## Pipeline Architecture
1. **Sensor Ingestion**: Tri-axial Accelerometer ($a_x, a_y, a_z$) & Gyroscope ($g_x, g_y, g_z$) data sampled at 50Hz.
2. **Feature Engineering**:
   - Time-domain: Mean, standard deviation, min, max, Signal Magnitude Area (SMA), Signal Vector Magnitude (SVM).
   - Frequency-domain: Fast Fourier Transform (FFT) spectral energy.
3. **Classifiers**:
   - Random Forest Classifier (100 estimators, max depth 12).
   - Gradient Boosting / Ensemble methods.
4. **Target Classes**:
   - `WALKING`
   - `RUNNING`
   - `SITTING`
   - `STANDING`
   - `FALLING`
   - `JUMPING`

## Quick Start
```bash
# 1. Create a virtual environment
python3 -m venv venv
source venv/bin/activate

# 2. Install dependencies
pip install -r ml_pipeline/requirements.txt

# 3. Train and evaluate
python3 ml_pipeline/train_model.py
```
