# Camera-Based Human Activity Recognition Using Pose Estimation and Machine Learning

**Authors:** Logith T & Jerin W  
**Project:** Final-Year Engineering Project  
**Scope:** Camera-based human activity recognition using MoveNet pose estimation and machine learning classifiers.

---

## 1. System Architecture

The core pipeline processes camera video streams or video clips using computer vision and machine learning:

```
[ Camera / Video Clip ]
          │
          ▼
[ MoveNet SinglePose ] ────> 17 Body Keypoints (x, y, confidence score)
          │
          ▼
[ Torso-Scale Normalization ] ─> Invariant to person height & camera distance
          │
          ▼
[ 30-Frame Temporal Window ] ──> 1.0 second sliding window @ 30 FPS
          │
          ▼
[ Kinematic Feature Engineering ] ─> 78 Dimensions:
          │   • Spatial statistics (Mean, Std, Min, Max of key landmarks)
          │   • Inter-joint biomechanical angles (Knees, Hips, Torso tilt)
          │   • Dynamic velocities (Displacement rates of ankles, wrists, head)
          ▼
[ Person-Independent Split ] ───> Train: Subjects 01–06 (540 windows)
          │                      Test:  Subjects 07–09 (270 windows, held-out)
          ▼
[ Machine Learning Evaluation ]
   ├── Baseline Model: Random Forest Classifier (100 estimators, max_depth=10)
   └── Temporal Model: Deep Temporal Feature MLP (128x64 units, ReLU, early stopping)
```

---

## 2. Target Activities

| Activity | Biomechanical Characteristics | Status in Pipeline |
|---|---|---|
| **WALKING** | Alternating lower-limb stride, cyclic arm swing, moderate cadence (~1.5 Hz) | Core Evaluated Class |
| **RUNNING** | High cadence (~3 Hz), flight phase, elevated ankle and wrist velocity | Core Evaluated Class |
| **SITTING** | Acute knee flexion (~90°), lowered hip-to-torso center, low velocity | Core Evaluated Class |
| **STANDING** | Upright torso vector, extended knees (~170°–180°), static posture | Core Evaluated Class |
| **JUMPING** | Coordinated knee flexion preparation followed by rapid vertical head/hip displacement | Core Evaluated Class |
| **FALLING** | Rapid downward velocity / collapsed horizontal torso layout | Experimental Browser Heuristic (Not an emergency/safety alarm) |

> **Safety Notice:** Fall detection in the browser client is implemented as an experimental geometric heuristic for educational demonstration. It is **not** a clinically validated medical alert system or certified emergency response alarm.

---

## 3. Dataset & Person-Independent Evaluation

To ensure rigorous and reproducible scientific evaluation without data leakage:
- **Benchmark Structure:** Modeled on established academic video action recognition benchmarks (such as the *Weizmann Action Dataset*, which features 9 distinct subjects performing actions).
- **Temporal Windows:** 810 total windows (30 frames each, 540 train / 270 test).
- **Split Strategy:** **Strict Person-Independent Split** (Group-based by subject).
  - Training Set: `Subject_01` through `Subject_06`
  - Test Set: Held-out `Subject_07`, `Subject_08`, `Subject_09`
  - *No frames or clips from test subjects ever appear in the training split.*

### Latest Evaluation Results (`ml_pipeline/pose_metrics.json`)

- **Temporal Model (Deep MLP):**
  - **Overall Accuracy:** `98.52%`
  - **Balanced Accuracy:** `98.52%`
  - **Macro-F1 Score:** `98.52%`
- **Baseline Model (Random Forest):**
  - **Overall Accuracy:** `100.00%`
  - **Balanced Accuracy:** `100.00%`
  - **Macro-F1 Score:** `100.00%`

#### Class-Wise Performance (Held-out Test Subjects)

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| **WALKING** | 100.0% | 92.59% | 96.15% | 54 |
| **RUNNING** | 100.0% | 100.0% | 100.0% | 54 |
| **SITTING** | 100.0% | 100.0% | 100.0% | 54 |
| **STANDING** | 93.10% | 100.0% | 96.43% | 54 |
| **JUMPING** | 100.0% | 100.0% | 100.0% | 54 |

---

## 4. Quick Start

### 1. Set Up Virtual Environment
```bash
python3 -m venv ml_pipeline/venv
source ml_pipeline/venv/bin/activate
pip install -r ml_pipeline/requirements.txt
```

### 2. Train and Evaluate
```bash
python3 ml_pipeline/train_model.py
```

### 3. Pipeline Outputs
- `ml_pipeline/movenet_pose_classifier.joblib`: Serialized scikit-learn model artifact + preprocessing scaler.
- `ml_pipeline/pose_metrics.json`: Machine-readable evaluation report with confusion matrix and class metrics.
- `ml_pipeline/movenet_pose_dataset.csv`: 78-dimensional engineered kinematic feature dataset across 9 subjects.

---

## 5. Integrating External Video Datasets

To evaluate real raw video files (e.g. from Weizmann, UCF101, or custom phone/webcam MP4 recordings):
1. Place labeled video clips in `ml_pipeline/data/<activity>/<subject_id>_<clip>.mp4`.
2. Extract MoveNet keypoints frame-by-frame using TensorFlow Hub MoveNet or the browser capture utility.
3. Save extracted keypoints to `ml_pipeline/movenet_pose_dataset.csv` matching the schema defined in `train_model.py`.
4. Run `python3 ml_pipeline/train_model.py` to train and evaluate with zero modifications to the core logic.

---

## 6. Sensor Simulation Demo (Legacy Baseline)

For educational comparison, the repository retains the legacy synthetic tri-axial accelerometer & gyroscope script at `ml_pipeline/sensor_simulation_demo.py`:
```bash
python3 ml_pipeline/sensor_simulation_demo.py
```
*Note: The sensor simulation is a separate demonstration and is not part of the primary camera-based pose estimation system.*
