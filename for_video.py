import os
import cv2
import torch
import numpy as np
from ultralytics import YOLO
import csv
from datetime import datetime
from collections import defaultdict, deque
import logging
import time
import threading
import queue
import argparse
import sys

# IST offset (5 hours 30 minutes in seconds)
IST_offset = 5 * 3600 + 30 * 60

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("camera_system.log")
    ]
)

# -----------------------------------------------------------------------------
# 1. LOAD Caffe Age Model and Define Age Prediction
# -----------------------------------------------------------------------------
age_proto = r"C:\Users\vishal\PycharmProjects\ai video analysis\deploy_age2.prototxt"
age_model = r"C:\Users\vishal\PycharmProjects\ai video analysis\age_net.caffemodel"
age_net = cv2.dnn.readNet(age_model, age_proto)

# Default buckets from the pretrained model
DEFAULT_BUCKETS = ["0-2", "4-6", "8-12", "15-20", "25-32", "38-43", "48-53", "60+"]

# Custom buckets matching your desired age ranges
CUSTOM_BUCKETS = ["0_18", "19_24", "25_35", "36_55", "55_plus"]


def map_to_custom_bucket(age_preds):
    """
    Maps the predicted age distribution (for 8 default buckets)
    into the custom buckets you desire.
    """
    default_bucket = DEFAULT_BUCKETS[age_preds.argmax()]
    # Extract the lower bound as an integer; remove '+' if present.
    age_value = int(default_bucket.split('-')[0].replace('+', ''))

    if age_value <= 18:
        return CUSTOM_BUCKETS[0]
    elif age_value <= 24:
        return CUSTOM_BUCKETS[1]
    elif age_value <= 35:
        return CUSTOM_BUCKETS[2]
    elif age_value <= 55:
        return CUSTOM_BUCKETS[3]
    else:
        return CUSTOM_BUCKETS[4]


def predict_age(face):
    """
    Takes a cropped face image (BGR, NumPy array), runs it through
    the Caffe age model, and returns the mapped custom bucket.
    """
    blob = cv2.dnn.blobFromImage(
        face,
        scalefactor=1.0,
        size=(227, 227),
        mean=(78.4263377603, 87.7689143744, 114.895847746),
        swapRB=False
    )
    age_net.setInput(blob)
    age_preds = age_net.forward()
    # age_preds[0] is the distribution across the 8 default buckets
    return map_to_custom_bucket(age_preds[0])


# -----------------------------------------------------------------------------
# Simple Camera Functions
# -----------------------------------------------------------------------------
def open_camera(url):
    """Simple function to open a camera connection"""
    try:
        camera = cv2.VideoCapture(url)
        if not camera.isOpened():
            logging.error(f"Failed to open camera: {url}")
            return None
        return camera
    except Exception as e:
        logging.error(f"Error opening camera {url}: {e}")
        return None


def get_frame(camera):
    """Simple function to get a frame from a camera"""
    if camera is None:
        return None

    ret, frame = camera.read()
    if not ret or frame is None or frame.size == 0:
        return None
    return frame


# -----------------------------------------------------------------------------
# Simplified Object Tracking
# -----------------------------------------------------------------------------
class SimpleObjectTracking:
    def __init__(
            self,
            stream_url,
            demographics_csv_path,
            csv_lock,
            display_queue,
            show_video,
            enable_frame_skip,
            is_main_stream,
            image_save_dir,
            temp_grid_counts_path,
            custom_camera_id=None
    ):
        self.stream_url = stream_url
        self.camera = None

        # Use custom camera ID if provided; otherwise derive from the URL
        if custom_camera_id is not None:
            self.camera_id = custom_camera_id
        else:
            self.camera_id = stream_url.split('/')[-1]

        self.demographics_csv_path = demographics_csv_path
        self.csv_lock = csv_lock
        self.display_queue = display_queue
        self.show_video = show_video
        self.enable_frame_skip = enable_frame_skip
        self.is_main_stream = is_main_stream
        self.image_save_dir = image_save_dir
        self.temp_grid_counts_path = temp_grid_counts_path
        self.is_running = True
        logging.info(f"Camera {self.camera_id} using image save directory: {self.image_save_dir}")

        # Load models
        try:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            weights_path = os.path.join(base_dir, r'yolov8m.pt')
            self.bytetrack_yaml_path = r'bytetrack.yaml'

            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.model = YOLO(weights_path).to(self.device)
            self.model.fuse()

            if self.is_main_stream:
                # Face detection YOLO model
                self.face_model = YOLO(r'yolov8m-face-lindevs.pt').to(self.device)
                # Gender detection YOLO model
                self.gender_model = YOLO(r'best_yolov8_model_train24.pt').to(self.device)
                self.gender_threshold = 0.4
                logging.info("Face and gender models initialized for main stream")
        except Exception as e:
            logging.error(f"Error initializing models: {e}")
            self.is_running = False

        # Initialize tracking parameters
        self.target_size = (640, 480)
        self.grid_rows = 6
        self.grid_cols = 6
        self.grid_counts = np.zeros((self.grid_rows, self.grid_cols), dtype=int)
        self.grid_ids = [[set() for _ in range(self.grid_cols)] for _ in range(self.grid_rows)]

        self.start_time = time.time()
        self.interval = 60
        self.frame_skip = 3
        self.frame_count = 0

        # Main stream–specific variables
        if self.is_main_stream:
            self.total_count_in = 0
            self.total_count_out = 0
            self.prev_positions = {}
            self.detected_persons = {}
            self.total_gender_age_count = {
                'Male': defaultdict(int),
                'Female': defaultdict(int)
            }
            # ROI line defined as two points
            self.roi_line = [(34, 197), (389, 251)]
            self.line_crossers = set()
            self.window_size = 5
            self.confidence_threshold = 0.2

        # Image saving parameters
        self.image_save_delay = 60
        self.image_saved = False

    def detect_gender(self, person_crop, id):
        """
        Runs the custom YOLO model to detect gender on a cropped person image.
        """
        if not self.is_running:
            return
        try:
            gender_results = self.gender_model(person_crop)
            if gender_results and len(gender_results[0].boxes) > 0:
                scores = gender_results[0].boxes.conf.cpu().numpy()
                classes = gender_results[0].boxes.cls.cpu().numpy().astype(int)
                confidence = max(scores)
                gender = 'Male' if classes[scores.argmax()] == 1 else 'Female'
            else:
                gender = 'Unknown'
                confidence = 0

            if id not in self.detected_persons:
                self.detected_persons[id] = {
                    'gender_history': deque(maxlen=self.window_size),
                    'male_confidence': 0.0,
                    'female_confidence': 0.0,
                    'recorded': False
                }

            person = self.detected_persons[id]
            person['gender_history'].append((gender, confidence))

            if confidence > self.confidence_threshold:
                if gender == 'Male':
                    person['male_confidence'] += confidence
                elif gender == 'Female':
                    person['female_confidence'] += confidence

            if person['male_confidence'] > person['female_confidence']:
                current_gender = 'Male'
            elif person['female_confidence'] > person['male_confidence']:
                current_gender = 'Female'
            else:
                recent_genders = [g for g, c in person['gender_history'] if c > self.confidence_threshold]
                if recent_genders:
                    # Fixed the typo in 'rcent_genders' to 'recent_genders'
                    current_gender = max(set(recent_genders), key=recent_genders.count)
                else:
                    current_gender = 'Unknown'

            person['gender'] = current_gender
            logging.debug(f"Updated gender for person {id}: {current_gender}")
        except Exception as e:
            logging.error(f"Error in gender detection: {e}")

    def detect_age(self, person_crop, id):
        """
        Uses YOLO face detection to locate the face,
        then uses the Caffe age model to predict age class.
        """
        if not self.is_running:
            return
        try:
            face_results = self.face_model(person_crop, device=self.device)
            if face_results and len(face_results[0].boxes) > 0:
                face_box = face_results[0].boxes[0].xyxy.cpu().numpy().astype(int)[0]
                face = person_crop[face_box[1]:face_box[3], face_box[0]:face_box[2]]
                if face.size == 0:
                    return

                age_class = predict_age(face)
                self.detected_persons[id]['age_class'] = age_class
                logging.info(f"Detected age for person {id}, Class: {age_class}")
        except Exception as e:
            logging.error(f"Error in age detection: {e}")

    def line_crossing(self, prev_point, current_point, line_start, line_end):
        """
        Determine if the movement from prev_point to current_point crosses the ROI line segment.
        """
        p = np.array(prev_point, dtype=float)
        r = np.array(current_point, dtype=float) - p
        q = np.array(line_start, dtype=float)
        s = np.array(line_end, dtype=float) - q

        r_cross_s = np.cross(r, s)
        if np.isclose(r_cross_s, 0):
            return False

        q_p = q - p
        t = np.cross(q_p, s) / r_cross_s
        u = np.cross(q_p, r) / r_cross_s

        if 0 <= t <= 1 and 0 <= u <= 1:
            return True
        return False

    def save_raw_camera_image(self, frame):
        if not self.is_running:
            return
        current_time = time.time()
        if not self.image_saved and current_time - self.start_time >= self.image_save_delay:
            try:
                image_sequence = "demo00001"
                filename = os.path.join(self.image_save_dir, f"{image_sequence}-{self.camera_id}.jpg")
                success = cv2.imwrite(filename, frame)
                if success:
                    logging.info(f"Saved raw image for Camera {self.camera_id}: {filename}")
                    self.image_saved = True
                else:
                    logging.error(f"Failed to save raw image for Camera {self.camera_id}: {filename}")
            except Exception as e:
                logging.error(f"Error saving raw image for Camera {self.camera_id}: {str(e)}")

    def update_latest_raw_image(self, frame):
        if not self.is_running:
            return
        try:
            image_sequence = " "
            filename = os.path.join(self.image_save_dir, f"{image_sequence}-{self.camera_id}_latest_raw.jpg")
            success = cv2.imwrite(filename, frame)
            if success:
                logging.debug(f"Updated latest raw image for Camera {self.camera_id}: {filename}")
            else:
                logging.error(f"Failed to update latest raw image for Camera {self.camera_id}: {filename}")
        except Exception as e:
            logging.error(f"Error updating latest raw image for Camera {self.camera_id}: {str(e)}")

    def process_frame(self, frame):
        """Process a single frame with detection and tracking."""
        if not self.is_running or frame is None or frame.size == 0:
            return None
        try:
            self.save_raw_camera_image(frame)
            self.update_latest_raw_image(frame)

            frame = cv2.resize(frame, self.target_size)
            display_frame = frame.copy()
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_tensor = torch.from_numpy(frame_rgb).to(self.device).float().permute(2, 0, 1).unsqueeze(0) / 255.0

            with torch.no_grad():
                results = self.model.track(
                    source=frame_tensor,
                    persist=True,
                    tracker=self.bytetrack_yaml_path,
                    device=self.device,
                    classes=[0]  # Only detect persons
                )

                if results and len(results) > 0 and results[0].boxes is not None:
                    boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
                    ids = results[0].boxes.id
                    if ids is not None:
                        ids = ids.cpu().numpy().astype(int)
                    else:
                        ids = []

                    for box, id in zip(boxes, ids):
                        cv2.rectangle(display_frame, (box[0], box[1]), (box[2], box[3]), (255, 0, 255), 2)
                        cv2.putText(display_frame, f"Id{id}", (box[0], box[1] - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)

                        center_point = ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2)
                        grid_x = center_point[0] // (self.target_size[0] // self.grid_cols)
                        grid_y = center_point[1] // (self.target_size[1] // self.grid_rows)

                        if id not in self.grid_ids[grid_y][grid_x]:
                            self.grid_counts[grid_y, grid_x] += 1
                            self.grid_ids[grid_y][grid_x].add(id)

                        if self.is_main_stream:
                            person_crop = frame[box[1]:box[3], box[0]:box[2]]
                            self.detect_gender(person_crop, id)

                            if id in self.prev_positions:
                                prev_point = self.prev_positions[id]
                                if self.line_crossing(prev_point, center_point, self.roi_line[0], self.roi_line[1]):
                                    if center_point[1] > prev_point[1]:
                                        self.total_count_in += 1
                                        if id not in self.line_crossers:
                                            self.detect_age(person_crop, id)
                                            self.line_crossers.add(id)
                                    else:
                                        self.total_count_out += 1

                                    if id in self.detected_persons and not self.detected_persons[id]['recorded']:
                                        demographics = self.detected_persons[id]
                                        gender = demographics.get('gender', 'Unknown')
                                        age_class = demographics.get('age_class', 'Unknown')
                                        if gender != 'Unknown' and age_class != 'Unknown':
                                            self.total_gender_age_count[gender][age_class] += 1
                                            self.detected_persons[id]['recorded'] = True
                                            logging.info(
                                                f"Recorded demographics for person {id} crossing line: {demographics}")

                            self.prev_positions[id] = center_point

                            if id in self.detected_persons:
                                demographics = self.detected_persons[id]
                                gender = demographics.get('gender', 'Unknown')
                                age_class = demographics.get('age_class', 'Unknown')
                                cv2.putText(display_frame, f"Id{id}: {gender}, {age_class}",
                                            (box[0], box[1] - 25),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

                    if self.is_main_stream:
                        tracked_ids = set(ids)
                        ids_to_remove = [pid for pid in self.detected_persons if pid not in tracked_ids]
                        for pid in ids_to_remove:
                            del self.detected_persons[pid]

            # Draw grid lines
            for i in range(1, self.grid_rows):
                y = i * (self.target_size[1] // self.grid_rows)
                cv2.line(display_frame, (0, y), (self.target_size[0], y), (0, 255, 0), 1)
            for i in range(1, self.grid_cols):
                x = i * (self.target_size[0] // self.grid_cols)
                cv2.line(display_frame, (x, 0), (x, self.target_size[1]), (0, 255, 0), 1)

            # Add grid counts
            for i in range(self.grid_rows):
                for j in range(self.grid_cols):
                    x = j * (self.target_size[0] // self.grid_cols) + 5
                    y = i * (self.target_size[1] // self.grid_rows) + 20
                    cv2.putText(display_frame, str(self.grid_counts[i, j]), (x, y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            if self.is_main_stream:
                cv2.line(display_frame, self.roi_line[0], self.roi_line[1], (0, 255, 0), 2)

            if time.time() - self.start_time >= self.interval:
                self.save_counts()

            logging.debug(f"Processed frame for Camera {self.camera_id}")
            return display_frame
        except Exception as e:
            logging.error(f"Error processing frame for camera {self.camera_id}: {e}")
            return None

    def save_counts(self):
        """Save detection counts and demographics to CSV files."""
        if not self.is_running:
            return
        try:
            current_time = int(time.time()) + IST_offset

            with self.csv_lock:
                csv_row = [current_time, self.camera_id] + list(self.grid_counts.flatten())
                with open(self.temp_grid_counts_path, 'a', newline='') as csvfile:
                    writer = csv.writer(csvfile)
                    writer.writerow(csv_row)
                logging.info(f"Wrote grid counts for camera {self.camera_id} to {self.temp_grid_counts_path}")

                if self.is_main_stream:
                    total_demographics_in = (
                            sum(self.total_gender_age_count['Male'].values()) +
                            sum(self.total_gender_age_count['Female'].values())
                    )
                    total_out = 0

                    male_counts = {k: self.total_gender_age_count['Male'][k] for k in
                                   self.total_gender_age_count['Male']}
                    female_counts = {k: self.total_gender_age_count['Female'][k] for k in
                                     self.total_gender_age_count['Female']}

                    demographics_row = [
                        current_time, self.camera_id,
                        total_demographics_in, total_out,
                        male_counts.get("0_18", 0), male_counts.get("19_24", 0), male_counts.get("25_35", 0),
                        male_counts.get("36_55", 0), male_counts.get("55_plus", 0),
                        female_counts.get("0_18", 0), female_counts.get("19_24", 0),
                        female_counts.get("25_35", 0), female_counts.get("36_55", 0),
                        female_counts.get("55_plus", 0)
                    ]

                    with open(self.demographics_csv_path, 'a', newline='') as csvfile:
                        writer = csv.writer(csvfile)
                        writer.writerow(demographics_row)
                    logging.info(f"Wrote demographics to {self.demographics_csv_path}: {demographics_row}")

            logging.info(f"Data saved to CSVs for camera {self.camera_id}")
            self.reset_counters()
            logging.info(f"Reset counters for camera {self.camera_id}")
        except Exception as e:
            logging.error(f"Error saving counts for camera {self.camera_id}: {e}")

    def reset_counters(self):
        """Reset all counters and tracking data."""
        self.grid_counts.fill(0)
        self.grid_ids = [[set() for _ in range(self.grid_cols)] for _ in range(self.grid_rows)]
        if self.is_main_stream:
            self.total_count_in = 0
            self.total_count_out = 0
            self.prev_positions.clear()
            self.detected_persons.clear()
            self.total_gender_age_count = {'Male': defaultdict(int), 'Female': defaultdict(int)}
            self.line_crossers.clear()
        self.start_time = time.time()

    def process_stream(self):
        """Main processing loop for the camera stream."""
        self.camera = open_camera(self.stream_url)
        if self.camera is None:
            logging.error(f"Failed to open camera {self.camera_id}, exiting thread")
            return

        logging.info(f"Started processing stream for camera {self.camera_id}")
        while self.is_running:
            frame = get_frame(self.camera)
            if frame is None:
                # If we failed to get a frame, try to reopen the camera
                logging.warning(f"Lost connection to camera {self.camera_id}, attempting to reconnect")
                if self.camera is not None:
                    self.camera.release()
                time.sleep(2)  # Wait a bit before trying to reconnect
                self.camera = open_camera(self.stream_url)
                if self.camera is None:
                    time.sleep(5)  # Wait longer if reconnection failed
                continue

            self.frame_count += 1
            if self.enable_frame_skip and self.frame_count % self.frame_skip != 0:
                continue

            processed_frame = self.process_frame(frame)
            if self.show_video and processed_frame is not None:
                self.display_queue.put((self.camera_id, processed_frame))

        # Clean up when thread exits
        if self.camera is not None:
            self.camera.release()


# -----------------------------------------------------------------------------
# Simple Display Function
# -----------------------------------------------------------------------------
def display_frames(display_queue):
    """Simple function to display frames from multiple cameras"""
    windows = {}
    try:
        while True:
            try:
                camera_id, frame = display_queue.get(timeout=1)
                if frame is None or frame.size == 0:
                    continue

                window_name = f"Camera {camera_id}"
                if window_name not in windows:
                    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
                    cv2.resizeWindow(window_name, 640, 480)
                    windows[window_name] = True

                cv2.imshow(window_name, frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
            except queue.Empty:
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
    finally:
        # Clean up all windows
        for window in windows:
            cv2.destroyWindow(window)


# -----------------------------------------------------------------------------
# Main Function
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='Run simplified object tracking')
    parser.add_argument('--show_video', action='store_true', help='Display video output')
    parser.add_argument('--enable_frame_skip', action='store_true', help='Enable frame skipping')
    args = parser.parse_args()

    # Create necessary directories
    base_dir = os.getcwd()
    grid_counts_csv_dir = os.path.join(base_dir, 'grid_counts_csv')
    demographics_csv_dir = os.path.join(base_dir, 'demographics_csv')
    image_save_dir = os.path.join(base_dir, 'camera_images')

    for directory in [grid_counts_csv_dir, demographics_csv_dir, image_save_dir]:
        os.makedirs(directory, exist_ok=True)

    # Initialize CSV files
    demographics_csv_path = os.path.join(base_dir, 'demographics.csv')
    temp_grid_counts_path = 'temp_grid_counts_all.csv'

    # Clear existing CSV files
    open(demographics_csv_path, 'w').close()
    open(temp_grid_counts_path, 'w').close()

    # CSV lock for thread safety
    csv_lock = threading.Lock()

    # Display queue for showing camera feeds
    display_queue = queue.Queue()

    # List of camera URLs
    rtsp_urls = [
        r"Retail.mp4",
        # Add other camera URLs as needed
    ]

    # Custom camera IDs
    custom_ids = [
        "highlander_Pune_Amanora_02_10",
        "highlander_Pune_Amanora_02_01",
        "highlander_Pune_Amanora_02_02",
        "highlander_Pune_Amanora_02_03",
        "highlander_Pune_Amanora_02_04",
        "highlander_Pune_Amanora_02_06",
        "highlander_Pune_Amanora_02_08",
    ]

    # Start tracking threads
    tracking_threads = []
    for i, url in enumerate(rtsp_urls):
        is_main_stream = (i == 0)
        camera_id = custom_ids[i] if i < len(custom_ids) else f"camera_{i}"

        tracker = SimpleObjectTracking(
            stream_url=url,
            demographics_csv_path=demographics_csv_path,
            csv_lock=csv_lock,
            display_queue=display_queue,
            show_video=args.show_video,
            enable_frame_skip=args.enable_frame_skip,
            is_main_stream=is_main_stream,
            image_save_dir=image_save_dir,
            temp_grid_counts_path=temp_grid_counts_path,
            custom_camera_id=camera_id
        )

        thread = threading.Thread(target=tracker.process_stream, daemon=True)
        tracking_threads.append(thread)
        thread.start()
        logging.info(f"Started tracking thread for camera {camera_id}")

    # Start rotation timer thread for CSV files
    def rotate_csv_files():
        last_rotation_time = time.time()
        rotation_interval = 300  # 5 minutes

        while True:
            time.sleep(10)
            current_time = time.time()
            if current_time - last_rotation_time >= rotation_interval:
                try:
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

                    # Rotate grid counts file
                    if os.path.exists(temp_grid_counts_path):
                        combined_file = f"grid_counts_combined_{timestamp}.csv"
                        combined_file_path = os.path.join(grid_counts_csv_dir, combined_file)
                        os.rename(temp_grid_counts_path, combined_file_path)
                        open(temp_grid_counts_path, 'w').close()
                        logging.info(f"Rotated grid counts to: {combined_file_path}")

                    # Rotate demographics file
                    if os.path.exists(demographics_csv_path):
                        demographics_file = f"demographics_{timestamp}.csv"
                        demographics_final_path = os.path.join(demographics_csv_dir, demographics_file)
                        os.rename(demographics_csv_path, demographics_final_path)
                        open(demographics_csv_path, 'w').close()
                        logging.info(f"Rotated demographics file to: {demographics_final_path}")

                    last_rotation_time = current_time
                except Exception as e:
                    logging.error(f"Error rotating CSV files: {e}")

    rotation_thread = threading.Thread(target=rotate_csv_files, daemon=True)
    rotation_thread.start()
    logging.info("Started rotation timer thread")

    # Start display thread if video display is enabled
    if args.show_video:
        display_thread = threading.Thread(target=display_frames, args=(display_queue,), daemon=True)
        display_thread.daemon = True
        display_thread.start()
        logging.info("Started display thread")

    # Keep the main thread alive
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logging.info("Received keyboard interrupt, shutting down...")
    finally:
        logging.info("Program exiting")


if __name__ == '__main__':
    main()