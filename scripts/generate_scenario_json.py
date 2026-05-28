import cv2
import numpy as np
import json
import os
from ultralytics import YOLO
from collections import defaultdict

# -----------------------------
# BASE PATH
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

VIDEO_FOLDER = os.path.join(BASE_DIR, "input_videos")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "outputs")
MODEL_PATH = os.path.join(BASE_DIR, "yolov8n.pt")

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# -----------------------------
# LOAD MODEL
# -----------------------------
model = YOLO(MODEL_PATH)

# -----------------------------
# HELPERS
# -----------------------------

# 🔥 Smooth trajectory (moving average)
def smooth(values, window=5):
    if len(values) < window:
        return values
    smoothed = []
    for i in range(len(values)):
        start = max(0, i - window)
        end = min(len(values), i + window)
        smoothed.append(np.mean(values[start:end]))
    return smoothed

# 🔥 Pixel → road conversion
def pixel_to_road(cx, cy, W, H):
    s = (H - cy) * 0.4   # tuned scale
    offset = ((cx - W/2) / (W/2)) * 3.7
    return s, offset

# 🔥 Better lane estimation
def get_lane(offset):
    if offset < -1.2:
        return 1
    elif offset < 1.2:
        return 2
    else:
        return 3

# 🔥 Speed estimation
def estimate_speed(positions):
    if len(positions) < 2:
        return 10.0

    distances = []
    for i in range(1, len(positions)):
        dx = positions[i][0] - positions[i-1][0]
        dy = positions[i][1] - positions[i-1][1]
        dist = np.sqrt(dx*dx + dy*dy)
        distances.append(dist)

    avg = np.mean(distances)
    return round(avg * 0.2, 2)  # scaling factor

def get_asset(cls_name):
    if cls_name == "CAR":
        return "VEHICLE_SEDAN"
    elif cls_name == "BUS":
        return "VEHICLE_BUS"
    elif cls_name == "TRUCK":
        return "VEHICLE_TRUCK"
    elif cls_name == "MOTORBIKE":
        return "VEHICLE_BIKE"
    else:
        return "VEHICLE_SEDAN"

CLASS_NAMES = {
    0:"PERSON",1:"BICYCLE",2:"CAR",3:"MOTORBIKE",5:"BUS",7:"TRUCK"
}

IGNORE_CLASSES = {9}

# -----------------------------
# PROCESS VIDEOS
# -----------------------------
for video_file in os.listdir(VIDEO_FOLDER):

    if not video_file.endswith(".mp4"):
        continue

    print(f"\n🎬 Processing: {video_file}")

    cap = cv2.VideoCapture(os.path.join(VIDEO_FOLDER, video_file))

    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    SCREEN_AREA = W * H

    lane = np.array([
        (int(0.25*W), int(0.90*H)),
        (int(0.78*W), int(0.90*H)),
        (int(0.53*W), int(0.55*H)),
        (int(0.50*W), int(0.55*H))
    ], dtype=np.int32)

    vehicle_data = {}
    track_centers = defaultdict(list)
    direction_memory = defaultdict(list)

    while cap.isOpened():

        ret, frame = cap.read()
        if not ret:
            break

        results = model.track(frame, persist=True, tracker="bytetrack.yaml", conf=0.35)

        if results[0].boxes.id is None:
            continue

        boxes = results[0].boxes.xyxy.cpu().numpy()
        clss = results[0].boxes.cls.cpu().numpy()
        ids = results[0].boxes.id.cpu().numpy()

        for box, cls, tid in zip(boxes, clss, ids):

            cls, tid = int(cls), int(tid)

            if cls not in CLASS_NAMES or cls in IGNORE_CLASSES:
                continue

            x1,y1,x2,y2 = map(int, box)

            if (x2-x1)*(y2-y1) > 0.30 * SCREEN_AREA:
                continue

            cx = (x1+x2)//2
            cy = (y1+y2)//2

            if tid not in vehicle_data:
                vehicle_data[tid] = {
                    "class": CLASS_NAMES[cls],
                    "positions": [],
                    "maneuver": None
                }

            vehicle_data[tid]["positions"].append((cx, cy))

            # 🚨 KEEP ORIGINAL DETECTION
            track_centers[tid].append(cx)
            track_centers[tid] = track_centers[tid][-6:]

            if len(track_centers[tid]) >= 2:
                move = track_centers[tid][-1] - track_centers[tid][-2]
                direction_memory[tid].append(move)
                direction_memory[tid] = direction_memory[tid][-5:]

            direction = np.mean(direction_memory[tid]) if direction_memory[tid] else 0

            bw = x2-x1
            bh = y2-y1
            ref = int(bh*0.1)

            if direction >= 0:
                blue = (x2 - int(bw*0.15), y2-ref)
                white = (x2 - int(bw*0.10), y2-ref)
                green = (cx - int(bw*0.12), y2-ref)
            else:
                blue = (x1 + int(bw*0.15), y2-ref)
                white = (x1 + int(bw*0.10), y2-ref)
                green = (cx + int(bw*0.12), y2-ref)

            blue_in = cv2.pointPolygonTest(lane, blue, False) >= 0
            green_in = cv2.pointPolygonTest(lane, green, False) >= 0
            white_in = cv2.pointPolygonTest(lane, white, False) >= 0

            if (not blue_in) and green_in:
                vehicle_data[tid]["maneuver"] = "cutout"

            elif white_in and (not green_in):
                vehicle_data[tid]["maneuver"] = "cutin"

    cap.release()

    # -----------------------------
    # CREATE ACTORS
    # -----------------------------
    actors = []

    # Ego
    actors.append({
        "name": "ego",
        "actorID": 1,
        "assetKey": "VEHICLE_SEDAN",
        "laneIndex": 2,
        "reverseRoute": False,
        "speed_mps": 11.1,
        "numWaypoints": 140,
        "sStart_m": 8.0,
        "sEnd_m": 1000.0
    })

    actor_id = 2

    for tid, data in vehicle_data.items():

        if len(data["positions"]) < 10:
            continue

        positions = data["positions"]

        # Convert to road
        s_vals = []
        offset_vals = []

        for cx, cy in positions:
            s, offset = pixel_to_road(cx, cy, W, H)
            s_vals.append(s)
            offset_vals.append(offset)

        # Smooth
        s_vals = smooth(s_vals)
        offset_vals = smooth(offset_vals)

        # Downsample
        points = []
        for i in range(0, len(s_vals), 5):
            points.append({
                "s": float(round(s_vals[i], 2)),
                "offset_m": float(round(offset_vals[i], 2))
            })

        lane_idx = get_lane(np.mean(offset_vals))

        actor = {
            "name": f"{video_file}_vehicle_{tid}",
            "actorID": actor_id,
            "assetKey": get_asset(data["class"]),
            "laneIndex": lane_idx,
            "reverseRoute": False,
            "speed_mps": estimate_speed(positions),
            "numWaypoints": len(points),
            "sStart_m": points[0]["s"],
            "sEnd_m": points[-1]["s"],
            "offsetProfile": {
                "type": "piecewiseLinear_s",
                "points": points
            }
        }

        actors.append(actor)
        actor_id += 1

    # -----------------------------
    # JSON
    # -----------------------------
    final_json = {
        "road": {
            "laneCount": 3,
            "laneWidth": 3.7,
            "stepMeters": 0.5,
            "segments": [{"type": "straight", "length": 1000}],
            "markings": {
                "solidWhiteKey": "MARKING_SOLID_WHITE",
                "doubleYellowKey": "MARKING_DOUBLE_YELLOW"
            }
        },
        "scene": {
            "rrhdName": "generated.rrhd",
            "sceneName": "GeneratedScene.rrscene"
        },
        "signs": [],
        "scenery": [],
        "scenario": {
            "scenarioName": "GeneratedScenario.rrscenario",
            "actors": actors,
            "endTime_s": 25.0
        }
    }

    out_path = os.path.join(OUTPUT_FOLDER, video_file.replace(".mp4", ".json"))

    with open(out_path, "w") as f:
        json.dump(final_json, f, indent=4)

    print(f"✅ Saved: {out_path}")