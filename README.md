# 🚗 DriveVector — Smart Car Maneuver System

> **Intelligent trajectory prediction and simulation for vehicles cut-in, cut-out, and lane-change maneuvers**

---

## 📌 Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Solution Approach](#solution-approach)
- [Model Details](#model-details)
- [Project Architecture](#project-architecture)
- [Folder Structure](#folder-structure)
- [Getting Started](#getting-started)
- [Input & Output Data](#input--output-data)
- [Final Deliverables](#final-deliverables)
- [Contributors](#contributors)

---

## Overview

**DriveVector** is a smart car maneuver analysis system designed to detect, predict, and simulate dangerous driving scenarios involving an **ego vehicle** , specifically cases where surrounding vehicles perform **cut-in**, **cut-out**, and **lane-change** maneuvers. The system extracts structured trajectory data and exports it as **JSON files** compatible with car simulation environments.

---

## Problem Statement

Modern autonomous driving systems must respond safely to unpredictable behavior from surrounding vehicles. The key scenarios addressed by DriveVector are:

| Scenario | Description |
|---|---|
| **Cut-In** | A vehicle from an adjacent lane merges into the ego vehicle's lane, reducing the safety buffer |
| **Cut-Out** | A vehicle ahead moves out of the ego vehicle's lane, suddenly exposing new road ahead |
| **Lane Change** | A neighboring vehicle performs a lateral lane transition, affecting traffic flow and ego vehicle trajectory |

These maneuvers represent critical edge cases for ADAS (Advanced Driver Assistance Systems) and autonomous vehicle pipelines.

---

## Solution Approach

DriveVector processes real-world driving data through a pipeline that:

1. **Detects maneuver events** (cut-in, cut-out, lane change) from vehicle trajectory data
2. **Classifies and labels** each scenario with contextual metadata
3. **Computes predicted trajectories** for the ego vehicle's planned response
4. **Exports structured JSON files** that can be directly fed into car simulators for replay and validation

The JSON output format is designed to be simulator-agnostic, allowing integration with tools such as CARLA, SUMO, or custom simulation environments.

---

## Model Details

### Detection Model — YOLOv8 Nano (`yolov8n.pt`)

Vehicle detection is powered by **YOLOv8 Nano**, a lightweight real-time object detection model. It processes each frame of the input `.mp4` videos to identify and track surrounding vehicles with bounding boxes, which are then used to compute trajectory data.

### Input

The system takes **MP4 video files** of real driving scenarios (`input_videos/`) as raw input. Per-frame vehicle detections are extracted and converted into positional time-series data:

- Bounding box centroid `(x, y)` per frame
- Frame-to-frame displacement (used to derive velocity)
- Relative position to the ego vehicle
- Lane occupancy inferred from horizontal position

### Maneuver Detection Logic

Maneuvers are identified by analyzing vehicle trajectories across frames:

- **Cut-In** — A vehicle from an adjacent lane crosses into the ego vehicle's lane, detected via sustained lateral displacement toward the ego lane
- **Cut-Out** — The lead vehicle ahead moves laterally out of the ego lane, detected via diverging centroid trajectory
- **Lane Change** — A smooth lateral transition of a neighboring vehicle across a lane boundary

### Trajectory Mapping

Once a maneuver event is detected:
- A **prediction horizon** window is applied to the surrounding vehicle's trajectory
- The ego vehicle's **planned response trajectory** is computed (braking, evasion, or follow)
- Both trajectories are serialized into a structured **JSON schema** for simulator ingestion

### Output JSON Schema (per event)

```json
{
  "event_id": "string",
  "maneuver_type": "cut_in | cut_out | lane_change",
  "timestamp_start": 0.0,
  "timestamp_end": 0.0,
  "ego_vehicle": {
    "trajectory": [{ "t": 0.0, "x": 0.0, "y": 0.0, "vx": 0.0, "vy": 0.0 }]
  },
  "target_vehicle": {
    "trajectory": [{ "t": 0.0, "x": 0.0, "y": 0.0, "vx": 0.0, "vy": 0.0 }]
  },
  "lane_info": {
    "ego_lane_id": 0,
    "target_lane_id": 0
  }
}
```

---

## Project Architecture

```
Raw Driving Data
       │
       ▼
┌──────────────────────┐
│  Data Preprocessing  │  ← Cleaning, resampling, coordinate normalization
└──────────────────────┘
       │
       ▼
┌──────────────────────┐
│  Maneuver Detector   │  ← Cut-In / Cut-Out / Lane Change classification
└──────────────────────┘
       │
       ▼
┌──────────────────────┐
│ Trajectory Extractor │  ← Ego + Target vehicle trajectory computation
└──────────────────────┘
       │
       ▼
┌──────────────────────┐
│    JSON Exporter     │  ← Simulator-ready structured output files
└──────────────────────┘
       │
       ▼
  Car Simulator (CARLA / SUMO / Custom)
```

---

## Folder Structure

```
DriveVector---Smart-Car-Maneuver-System/    
│
├── input_videos/                  ← Raw input driving scenario recordings
│   ├── vid_1.mp4            
│   ├── vid_2.mp4            
│   └── vid_3.mp4           
│
├── models/                        ← Pre-trained model weights
│   └── yolov8n.pt                 ← YOLOv8 Nano — vehicle detection model
│
├── scripts/                       ← Core processing pipeline
│   ├── finalcutin.py              ← Cut-in maneuver detection & trajectory extraction
│   ├── finalcutout.py             ← Cut-out maneuver detection & trajectory extraction
│   ├── finalmerge.py              ← Merges all scenario trajectories into unified output
│   └── generate_scenario_json.py  ← Exports structured JSON files for car simulator
│
├── .gitignore
└── yolov8n.pt                     ← Model weights (root-level copy)
```

---

## Getting Started

### Prerequisites

- Python 3.8+
- Install dependencies:

```bash
pip install ultralytics opencv-python numpy pandas
```

> The pipeline uses **YOLOv8** (`ultralytics`), **OpenCV** for video frame processing, `numpy`, and `pandas` for data handling.

### Running the Pipeline

```bash
# Step 1: Run Cut-In detection and trajectory extraction
python scripts/finalcutin.py

# Step 2: Run Cut-Out detection and trajectory extraction
python scripts/finalcutout.py

# Step 3: Merge all scenario trajectories into a unified dataset
python scripts/finalmerge.py

# Step 4: Generate simulator-ready JSON files from merged trajectories
python scripts/generate_scenario_json.py
```

> Input videos are read from the `input_videos/` folder. The YOLOv8 model (`yolov8n.pt`) is loaded automatically from the `models/` directory.

---

## Input & Output Data

All datasets and generated outputs are hosted on Google Drive.

### 📥 Input Data

> Raw driving scenario recordings, vehicle telemetry, and reference datasets used for maneuver detection.

🔗 **[Input Videos](https://drive.google.com/drive/folders/1Lh9_oY4NSjK3ciCs56YcblMxpVWNPWq5?usp=drive_link)**

---

### 📤 Output Data

> Processed JSON trajectory files for each detected maneuver event, ready for simulator ingestion.

🔗 **[Output Videos](https://drive.google.com/drive/folders/1Lh9_oY4NSjK3ciCs56YcblMxpVWNPWq5?usp=drive_link)**

---

## Final Deliverables

| Deliverable | Description | Status |
|---|---|---|
| Maneuver Detection Scripts | Python scripts for cut-in, cut-out, and lane-change detection | ✅ Done |
| Trajectory Extractor | Ego & target vehicle trajectory computation module | ✅ Done |
| JSON Exporter | Simulator-compatible structured JSON output pipeline | ✅ Done |
| Extracted JSON Files | Output event files for all detected maneuver scenarios | ✅ Done |

---

## Contributors

| Name |
|---|
| Adish Pandya |
| Ankit Sarkar |
| Anushka Rakesh |
| Daksh Bumb |
| Devanshu Lingwal |

---

> 💡 For any issues or queries, open a [GitHub Issue](https://github.com/AnkitS-07/DriveVector---Smart-Car-Maneuver-System/issues) or reach out via the repository.
