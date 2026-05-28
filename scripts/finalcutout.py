import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict

# -----------------------------
# Load model and video
# -----------------------------
model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture("WIN_Cutin_1.mp4")

if not cap.isOpened():
    print("Error opening video")
    exit()

W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

FPS = cap.get(cv2.CAP_PROP_FPS)
FRAME_DELAY = int(1000 / FPS) if FPS > 0 else 30

DISPLAY_W = 1280
DISPLAY_H = int(H * (DISPLAY_W / W))

SCREEN_AREA = W * H

# -----------------------------
# Static lane
# -----------------------------
def get_static_lane():

    bottom_y = int(0.90 * H)
    top_y = int(0.55 * H)

    bottom_left = int(0.25 * W)
    bottom_right = int(0.78 * W)

    top_left = int(0.50 * W)
    top_right = int(0.53 * W)

    return np.array([
        (bottom_left, bottom_y),
        (bottom_right, bottom_y),
        (top_right, top_y),
        (top_left, top_y)
    ], dtype=np.int32)

static_lane = get_static_lane()

# -----------------------------
# Classes
# -----------------------------
CLASS_NAMES = {
    0: "PERSON",
    1: "BICYCLE",
    2: "CAR",
    3: "MOTORBIKE",
    5: "BUS",
    7: "TRUCK"
}

IGNORE_CLASSES = {9}

track_centers = defaultdict(list)
direction_memory = defaultdict(list)
vehicle_state = {}

# -----------------------------
# Main loop
# -----------------------------
while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    raw = frame.copy()

    # Draw static lane only
    cv2.polylines(frame,[static_lane],True,(0,255,255),2)

    # -----------------------------
    # YOLO detection
    # -----------------------------
    results = model.track(raw, persist=True, tracker="bytetrack.yaml", conf=0.35)

    if results[0].boxes.id is not None:

        boxes = results[0].boxes.xyxy.cpu().numpy()
        clss = results[0].boxes.cls.cpu().numpy()
        ids = results[0].boxes.id.cpu().numpy()

        for box, cls, tid in zip(boxes, clss, ids):

            cls = int(cls)
            tid = int(tid)

            if cls in IGNORE_CLASSES or cls not in CLASS_NAMES:
                continue

            x1,y1,x2,y2 = map(int, box)

            if y2 > int(0.97 * H):
                continue

            bbox_area = (x2-x1)*(y2-y1)

            if bbox_area > 0.30 * SCREEN_AREA:
                continue

            cx = (x1+x2)//2

            track_centers[tid].append(cx)
            track_centers[tid] = track_centers[tid][-6:]

            if len(track_centers[tid]) >= 2:
                move = track_centers[tid][-1] - track_centers[tid][-2]
                direction_memory[tid].append(move)
                direction_memory[tid] = direction_memory[tid][-5:]

            direction = np.mean(direction_memory[tid]) if direction_memory[tid] else 0

            bbox_width = x2-x1
            bbox_height = y2-y1
            ref_height = int(bbox_height*0.1)

            # 🔵 Blue dot (closer to edge)
            blue_offset = int(bbox_width * 0.15)

            # 🟢 Green dot (12% opposite side from center)
            shift = int(bbox_width * 0.12)

            if direction >= 0:
                blue_dot = (x2 - blue_offset, y2 - ref_height)
                green_dot = (cx - shift, y2 - ref_height)
            else:
                blue_dot = (x1 + blue_offset, y2 - ref_height)
                green_dot = (cx + shift, y2 - ref_height)

            blue_inside = cv2.pointPolygonTest(static_lane, blue_dot, False) >= 0
            green_inside = cv2.pointPolygonTest(static_lane, green_dot, False) >= 0

            if tid not in vehicle_state:
                vehicle_state[tid] = "inside"

            color = (0,255,0)
            label = f"{CLASS_NAMES[cls]} ID {tid}"

            # ✅ ORIGINAL LOGIC PRESERVED (no change)
            if vehicle_state[tid] == "inside" and (not blue_inside) and green_inside:
                vehicle_state[tid] = "cutout"

            if vehicle_state[tid] == "cutout":
                color = (255,0,0)
                label += " CUT-OUT"

            if vehicle_state[tid] == "cutout" and not green_inside:
                vehicle_state[tid] = "outside"

            if vehicle_state[tid] == "outside":
                color = (0,255,0)
                label = f"{CLASS_NAMES[cls]} ID {tid}"

            # Draw dots
            cv2.circle(frame,blue_dot,6,(255,0,0),-1)
            cv2.circle(frame,green_dot,5,(0,255,0),-1)

            cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
            cv2.putText(frame,label,(x1,y1-8),
                        cv2.FONT_HERSHEY_SIMPLEX,0.6,color,2)

    out = cv2.resize(frame,(DISPLAY_W,DISPLAY_H))
    cv2.imshow("Static Lane Cut-Out Detection", out)

    key = cv2.waitKey(FRAME_DELAY) & 0xFF

    if key in [27, ord('q')]:
        break

cap.release()
cv2.destroyAllWindows()