# import cv2
# from ultralytics import YOLO
#
# # Load your model
# model = YOLO("yolov8n.pt")  # or yolov8s.pt etc.
#
# # # Initialize camera sources (0 to 7 for 8 cameras)
# # camera_indexes = [0, 1, 2, 3, 4, 5, 6, 7]
# # caps = [cv2.VideoCapture(i) for i in camera_indexes]
# video_paths = [
#     "3.mp4"
# ]
#
# caps = [cv2.VideoCapture(path) for path in video_paths]
#
# detect_enabled = False  # Global toggle
#
# def detect_all_objects(frame, model):
#     results = model(frame)
#     for r in results:
#         for box in r.boxes:
#             x1, y1, x2, y2 = map(int, box.xyxy[0])
#             cls = int(box.cls[0])
#             conf = float(box.conf[0])
#             label = f"{model.names[cls]} {conf:.2f}"
#             cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
#             cv2.putText(frame, label, (x1, y1 - 5),
#                         cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
#     return frame
#
# #for gpu

# while True:
#     for i, cap in enumerate(caps):
#         ret, frame = cap.read()
#         if not ret:
#             continue
#
#         if detect_enabled:
#             frame = detect_all_objects(frame, model)
#
#         # cv2.imshow(f'Camera {i}', frame)                         # for gpu not on cpu
#
#
#     key = cv2.waitKey(1) & 0xFF
#
#     # Toggle detection using "1"
#     if key == ord('1'):
#         detect_enabled = not detect_enabled
#         print("Detection:", "ON" if detect_enabled else "OFF")
#
#     if key == ord('q'):
#         break
#
# # Release all cameras
# for cap in caps:
#     cap.release()
# cv2.destroyAllWindows()



import cv2
from ultralytics import YOLO

# Fix: Restore original cv2.imshow to avoid ultralytics patch error on Windows
import builtins
cv2.imshow = builtins.__import__('cv2').imshow

# Load the YOLOv8 model
model = YOLO("yolov8n.pt")

# Video paths (replace "3.mp4" with your video or use 0 for webcam)
video_paths = ["3.mp4"]
caps = [cv2.VideoCapture(path) for path in video_paths]

detect_enabled = False

def detect_all_objects(frame, model):
    results = model(frame)
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            label = f"{model.names[cls]} {conf:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return frame

while True:
    for i, cap in enumerate(caps):
        ret, frame = cap.read()
        if not ret:
            print(f"Camera/video {i} ended or failed. Restarting...")
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # loop video
            continue

        if detect_enabled:
            frame = detect_all_objects(frame, model)

        cv2.imshow(f"Camera {i}", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('1'):
        detect_enabled = not detect_enabled
        print("Detection:", "ON" if detect_enabled else "OFF")
    elif key == ord('q'):
        break

for cap in caps:
    cap.release()

cv2.destroyAllWindows()
