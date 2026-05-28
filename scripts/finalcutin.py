import cv2
import numpy as np
import os
from ultralytics import YOLO
from collections import defaultdict

# -----------------------------
# Load model and video
# -----------------------------
model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture("WIN_Cutout.mp4")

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
# CREATE OUTPUT VIDEO
# -----------------------------
os.makedirs("outputs", exist_ok=True)

output_path = "outputs/cutin_video3.mp4"

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out_video = cv2.VideoWriter(output_path, fourcc, FPS if FPS>0 else 30, (W,H))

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

LANE_TOP_Y = int(0.55 * H)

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
dot_side_memory = {}

# -----------------------------
# Main loop
# -----------------------------
while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    raw = frame.copy()

    cv2.polylines(frame,[static_lane],True,(0,255,255),2)

    ego_center_x = W // 2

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

            skip_cutin = bbox_area > 0.30 * SCREEN_AREA

            cx, cy = (x1+x2)//2, (y1+y2)//2

            track_centers[tid].append((cx,cy))
            track_centers[tid] = track_centers[tid][-10:]

            color = (0,255,0)
            label = f"{CLASS_NAMES[cls]} ID {tid}"

            bbox_width = x2-x1
            bbox_height = y2-y1
            ref_height = int(bbox_height * 0.10)

            # -----------------------------
            # PERSON / BICYCLE / MOTORBIKE
            # -----------------------------
            if cls in [0,1,3]:

                if cx < ego_center_x:
                    white_dot = (x2 - int(bbox_width*0.10), y2-ref_height)
                    green_dot = (x1 + int(bbox_width*0.10), y2-ref_height)
                else:
                    white_dot = (x1 + int(bbox_width*0.10), y2-ref_height)
                    green_dot = (x2 - int(bbox_width*0.10), y2-ref_height)

                if not skip_cutin and white_dot[1] > LANE_TOP_Y:

                    if cv2.pointPolygonTest(static_lane, white_dot, False) >= 0:
                        color = (0,0,255)
                        label += " CUT-IN"

                    if cv2.pointPolygonTest(static_lane, green_dot, False) >= 0:
                        color = (0,255,0)

                cv2.circle(frame, white_dot,5,(255,255,255),-1)
                cv2.circle(frame, green_dot,5,(0,255,0),-1)

            # -----------------------------
            # VEHICLES (CAR / BUS / TRUCK)
            # -----------------------------
            else:

                move_dir = 0
                if len(track_centers[tid]) >= 2:
                    move_dir = track_centers[tid][-1][0] - track_centers[tid][-2][0]

                if move_dir > 2:
                    dot_side_memory[tid] = "right"
                elif move_dir < -2:
                    dot_side_memory[tid] = "left"

                if tid not in dot_side_memory:
                    dot_side_memory[tid] = "right"

                if dot_side_memory[tid] == "right":
                    white_dot = (x2 - int(bbox_width*0.10), y2-ref_height)
                else:
                    white_dot = (x1 + int(bbox_width*0.10), y2-ref_height)

                green_dot = (cx, y2-ref_height)

                if not skip_cutin and white_dot[1] > LANE_TOP_Y:

                    white_inside = cv2.pointPolygonTest(static_lane, white_dot, False) >= 0
                    green_inside = cv2.pointPolygonTest(static_lane, green_dot, False) >= 0

                    if white_inside:
                        color = (0,0,255)
                        label += " CUT-IN"

                    if green_inside:
                        color = (0,255,0)

                cv2.circle(frame, white_dot,5,(255,255,255),-1)
                cv2.circle(frame, green_dot,5,(0,255,0),-1)

            cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)

            cv2.putText(frame,label,(x1,y1-8),
                        cv2.FONT_HERSHEY_SIMPLEX,0.6,color,2)

    # SAVE FRAME
    out_video.write(frame)

    out = cv2.resize(frame,(DISPLAY_W,DISPLAY_H))
    cv2.imshow("Static Lane Cut-In Detection", out)

    key = cv2.waitKey(FRAME_DELAY) & 0xFF

    if key in [27, ord('q')]:
        break

cap.release()
out_video.release()
cv2.destroyAllWindows()