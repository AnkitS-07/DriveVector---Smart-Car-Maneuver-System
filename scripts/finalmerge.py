import cv2
import numpy as np
import os
from ultralytics import YOLO
from collections import defaultdict

model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture("WIN_Cutin_2.mp4")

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

os.makedirs("outputs", exist_ok=True)
out_video = cv2.VideoWriter(
    "outputs/final_output.mp4",
    cv2.VideoWriter_fourcc(*'mp4v'),
    FPS if FPS > 0 else 30,
    (W, H)
)

def get_static_lane():
    return np.array([
        (int(0.25*W), int(0.90*H)),
        (int(0.78*W), int(0.90*H)),
        (int(0.53*W), int(0.55*H)),
        (int(0.50*W), int(0.55*H))
    ], dtype=np.int32)

lane = get_static_lane()

CLASS_NAMES = {
    0:"PERSON",1:"BICYCLE",2:"CAR",3:"MOTORBIKE",5:"BUS",7:"TRUCK"
}

IGNORE_CLASSES = {9}

track_centers = defaultdict(list)
direction_memory = defaultdict(list)

while cap.isOpened():

    ret, frame = cap.read()
    if not ret:
        break

    raw = frame.copy()
    cv2.polylines(frame,[lane],True,(0,255,255),2)

    results = model.track(raw, persist=True, tracker="bytetrack.yaml", conf=0.35)

    if results[0].boxes.id is not None:

        boxes = results[0].boxes.xyxy.cpu().numpy()
        clss = results[0].boxes.cls.cpu().numpy()
        ids = results[0].boxes.id.cpu().numpy()

        for box, cls, tid in zip(boxes, clss, ids):

            cls, tid = int(cls), int(tid)

            if cls not in CLASS_NAMES or cls in IGNORE_CLASSES:
                continue

            x1,y1,x2,y2 = map(int, box)

            if y2 > int(0.97 * H):
                continue

            if (x2-x1)*(y2-y1) > 0.30 * SCREEN_AREA:
                continue

            cx = (x1+x2)//2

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

            # -----------------------------
            # DOTS
            # -----------------------------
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

            color = (0,255,0)
            label = f"{CLASS_NAMES[cls]} ID {tid}"

            # =====================================================
            # ✅ SIMPLE LOGIC
            # =====================================================

            # CUT-OUT
            if (not blue_in) and green_in:
                color = (255,0,0)
                label += " CUT-OUT"

            # CUT-IN
            elif white_in and (not green_in):
                color = (0,0,255)
                label += " CUT-IN"

            # ELSE NORMAL (no label change)

            # -----------------------------
            # DRAW DOTS
            # -----------------------------
            if green_in:
                cv2.circle(frame, blue, 6, (255,0,0), -1)
            else:
                cv2.circle(frame, white, 6, (255,255,255), -1)

            cv2.circle(frame, green, 5, (0,255,0), -1)

            cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
            cv2.putText(frame,label,(x1,y1-8),
                        cv2.FONT_HERSHEY_SIMPLEX,0.6,color,2)

    out_video.write(frame)

    out = cv2.resize(frame,(DISPLAY_W,DISPLAY_H))
    cv2.imshow("FINAL LOGIC", out)

    if cv2.waitKey(FRAME_DELAY) & 0xFF in [27, ord('q')]:
        break

cap.release()
out_video.release()
cv2.destroyAllWindows()