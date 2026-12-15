# Camera-Based Human Activity Recognition Using Pose Estimation and Machine Learning

**Final-Year Engineering Project**  
**Authors:** Logith T & Jerin W  
**Scope:** Camera-based human activity recognition using pose estimation and machine learning.

---

## Overview

This project implements an end-to-end computer vision and machine learning system for Human Activity Recognition (HAR) from camera video streams. The system uses **Google MoveNet SinglePose** to extract 17 anatomical landmarks (joints and keypoints) in real time and classifies human physical activities using temporal sliding windows and machine learning models.

### Key Highlights
- **100% Client-Side Camera Processing:** Real-time pose estimation executes entirely within the user's browser using TensorFlow.js and WebGL. **No camera video streams or raw frames are ever sent to any external server or stored on disk.**
- **Privacy & Safety First:** Camera access is strictly opt-in and requested only when the user explicitly triggers Live Detect mode. This is an academic research prototype, **not a certified medical device or emergency fall alarm**.
- **Rigorous Person-Independent Validation:** The offline ML training pipeline (`ml_pipeline/train_model.py`) evaluates models on unseen subjects (Subject-wise holdout split across 9 subjects) to guarantee zero subject leakage.
- **Evaluated Target Activities:**
  - **Walking**
  - **Running**
  - **Sitting**
  - **Standing**
  - **Jumping**
  - *(Falling is evaluated as an experimental rule-based geometric heuristic in the browser detector for educational demonstration; it is not presented as a reliable fall alarm).*

---

## Project Structure

```
├── index.html                   # HTML entry point loading TensorFlow.js & MoveNet CDN
├── src/
│   ├── App.jsx                  # Main React SPA (Live Detect, Dashboard, Research, etc.)
│   ├── components/
│   │   └── MlPipelineViewer.jsx # Interactive MoveNet ML Pipeline visualizer & terminal runner
│   └── main.jsx                 # React root mount
├── ml_pipeline/
│   ├── train_model.py           # MoveNet pose feature extraction & model training pipeline
│   ├── sensor_simulation_demo.py# Legacy sensor demo (Tri-axial IMU demo for educational reference)
│   ├── movenet_pose_dataset.csv # 78-dimensional engineered kinematic feature dataset
│   ├── pose_metrics.json        # Machine-readable evaluation metrics report
│   ├── requirements.txt         # Python dependencies
│   └── README.md                # ML pipeline technical documentation
└── vite.config.js               # Vite build configuration
```

---

## Machine Learning Pipeline Summary

1. **Pose Extraction:** 17 body keypoints extracted per frame with $(x, y, \text{confidence})$.
2. **Spatial Normalization:** Centered at mid-hip and scaled by torso height for scale and distance invariance.
3. **Temporal Windowing:** 30 frames sliding window (1.0 second at 30 FPS).
4. **Kinematic Feature Engineering:** 78 dimensions including landmark summary statistics, joint velocities (ankles, wrists, head), and biomechanical angles (knee flexion, hip angle, torso vertical tilt).
5. **Person-Independent Split:** Subjects 01–06 (Train: 540 windows), Subjects 07–09 (Held-out Test: 270 windows).
6. **Models Evaluated:**
   - **Baseline Model (Random Forest):** 100% accuracy, 100% balanced accuracy on benchmark test split.
   - **Temporal Architecture (Deep Feature MLP):** 98.52% test accuracy, 98.52% Macro-F1 score.

---

## Running the Application

### Frontend Web App (React + Vite)
```bash
npm install
npm run dev
# App available at http://localhost:3000/
```

### Python Machine Learning Pipeline
```bash
python3 -m venv ml_pipeline/venv
source ml_pipeline/venv/bin/activate
pip install -r ml_pipeline/requirements.txt
python3 ml_pipeline/train_model.py
```

---

## Supabase Authentication & Row Level Security (RLS) Setup

The project includes a secure multi-user system powered by **Supabase Auth** and **PostgreSQL Row Level Security (RLS)**. Each user can securely view and manage only their own activity telemetry.

### 1. Environment Configuration

Create a `.env` file in the project root (see `.env.example`):

```bash
VITE_SUPABASE_URL=https://your-project-id.supabase.co
VITE_SUPABASE_ANON_KEY=your-anon-public-key-here
```

> **Security Note:**  
> - Use only the publishable `anon` key in the frontend.  
> - **Never** expose the `service_role` key in browser code or commit `.env` to git (`.gitignore` protects `.env`).

### 2. Database Schema & RLS Policies

Run the SQL script located in [`supabase/schema.sql`](file:///Users/logith/Library/Mobile%20Documents/com~apple~CloudDocs/Human%20Activity%20Recognition%20System/supabase/schema.sql) in your **Supabase SQL Editor**:

1. Creates the `activity_records` table with foreign key `user_id REFERENCES auth.users(id) ON DELETE CASCADE`.
2. Enables **Row Level Security (RLS)**:
   ```sql
   ALTER TABLE public.activity_records ENABLE ROW LEVEL SECURITY;
   ```
3. Creates granular RLS policies for `SELECT`, `INSERT`, `UPDATE`, and `DELETE` enforcing `auth.uid() = user_id`:
   ```sql
   CREATE POLICY "Users can only select their own activity records"
       ON public.activity_records FOR SELECT
       TO authenticated
       USING (auth.uid() = user_id);
   ```
4. Revokes anonymous/public access to prevent unauthenticated data leaks.

### 3. Features & User Experience
- **Authentication:** Full Sign-Up, Sign-In, Sign-Out, and Password Reset flow.
- **Access Control:** Public research pages (MoveNet Live Detect, ML Pipeline, HAR Applications, Academic Benchmarks) remain publicly accessible. Sign-in is required to view and manage personal activity history and account telemetry.
- **Local vs. Cloud Records:** Browser-local records stored in `localStorage` are kept separate as unverified history and are **never automatically uploaded**. Users can explicitly click *"Import Local Records to Account"* if they choose.
- **Client-Side Camera Privacy:** Video frames are processed 100% locally via WebGL/MoveNet. No video streams or skeleton coordinates are transmitted to Supabase; only classified activity labels are stored under the user's account when cloud sync is enabled.

---

## Ethical & Privacy Statement
- **Camera Privacy:** Raw video is processed locally in temporary browser memory and never recorded, saved, or transmitted.
- **Academic Research Prototype:** Developed for final-year degree evaluation. Not approved for clinical diagnostics or emergency response.
