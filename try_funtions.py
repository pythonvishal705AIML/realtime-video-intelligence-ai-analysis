# import cv2
# import logging
# from queue import Queue
# from ultralytics import YOLO
# from sympy.codegen.ast import break_  # Remove if not needed
# import numpy as np
#
# # Set up logging
# logging.basicConfig(level=logging.INFO)
#
# # Load Caffe Age Detection Model
# age_proto = r"C:\Users\vishal\PycharmProjects\ai video analysis\deploy_age2.prototxt"
# age_model = r"C:\Users\vishal\PycharmProjects\ai video analysis\age_net.caffemodel"
# age_net = cv2.dnn.readNet(age_model, age_proto)
#
# # Default buckets from the pretrained model
# DEFAULT_BUCKETS = ["0-2", "4-6", "8-12", "15-20", "25-32", "38-43", "48-53", "60+"]
# # Custom buckets
# CUSTOM_BUCKETS = ["0_18", "19_24", "25_35", "36_55", "55_plus"]
#
# def map_to_custom_bucket(age_preds):
#     default_bucket = DEFAULT_BUCKETS[age_preds.argmax()]
#     age_value = int(default_bucket.split('-')[0].replace('+', ''))
#
#     if age_value <= 18:
#         return CUSTOM_BUCKETS[0]
#     elif age_value <= 24:
#         return CUSTOM_BUCKETS[1]
#     elif age_value <= 35:
#         return CUSTOM_BUCKETS[2]
#     elif age_value <= 55:
#         return CUSTOM_BUCKETS[3]
#     else:
#         return CUSTOM_BUCKETS[4]
#
# def predict_age(face):
#     blob = cv2.dnn.blobFromImage(
#         face,
#         scalefactor=1.0,
#         size=(227, 227),
#         mean=(78.4263377603, 87.7689143744, 114.895847746),
#         swapRB=False
#     )
#     age_net.setInput(blob)
#     age_preds = age_net.forward()
#     return map_to_custom_bucket(age_preds[0])
#
# # Load YOLO models
# face_model = YOLO(r'yolov8m-face-lindevs.pt')
# gender_model = YOLO(r'best_yolov8_model_train24.pt')
# gender_threshold = 0.4
#
# # Video input
# vid = r"3.mp4"
# camera = cv2.VideoCapture(vid)
#
# if not camera.isOpened():
#     logging.error("Could not open video source.")
#     exit()
#
# windows = {}
#
# # Process each frame
# while True:
#     ret, frame = camera.read()
#     if not ret or frame is None:
#         logging.info("End of video or failed to read frame.")
#         break
#
#     # Run face detection
#     face_results = face_model(frame)
#     boxes = face_results[0].boxes if face_results else []
#
#     for i, box in enumerate(boxes):
#         xyxy = box.xyxy.cpu().numpy().astype(int)[0]
#         x1, y1, x2, y2 = xyxy
#         face_crop = frame[y1:y2, x1:x2]
#
#         if face_crop.size == 0:
#             continue
#
#         try:
#             age_class = predict_age(face_crop)
#             label = f"Age: {age_class}"
#             # Draw box and label
#             cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
#             cv2.putText(frame, label, (x1, y1 - 10),
#                         cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
#             logging.info(f"Detected age for person {i}: {age_class}")
#         except Exception as e:
#             logging.error(f"Error processing face {i}: {e}")
#
#     # Display the frame
#     window_name = "Age Detection"
#     if window_name not in windows:
#         cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
#         cv2.resizeWindow(window_name, 640, 480)
#         windows[window_name] = True
#
#     cv2.imshow(window_name, frame)
#
#     # Break on 'q' key
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         logging.info("Exit signal received. Shutting down display.")
#         break
#
# # Cleanu
# camera.release()
# cv2.destroyAllWindows()



import cv2
import numpy as np
import logging
import os
import pickle
import time
import json
from datetime import datetime, timedelta
import threading
import pygame
from sklearn.metrics.pairwise import cosine_similarity
from ultralytics import YOLO
import insightface
from insightface.app import FaceAnalysis
from collections import defaultdict

# Initialize logging with more detailed format
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('face_recognition.log'),
        logging.StreamHandler()
    ]
)

# Initialize pygame for alarm sound
pygame.mixer.init()


class FaceRecognitionSystem:
    def __init__(self, config_file='config.json'):
        """Initialize the Face Recognition System with configuration"""
        self.config = self.load_config(config_file)

        # Initialize InsightFace
        self.face_app = FaceAnalysis(providers=['CPUExecutionProvider'])
        self.face_app.prepare(ctx_id=0, det_size=(640, 640))

        # Initialize Age Detection Model
        self.setup_age_detection()

        # Face database
        self.face_database = {}
        self.face_embeddings = []
        self.face_names = []
        self.similarity_threshold = self.config.get('similarity_threshold', 0.6)

        # Create main directory for all face data
        self.base_path = "face"
        self.create_directories()

        # Tracking and statistics
        self.session_stats = {
            'total_detections': 0,
            'unique_faces': 0,
            'repeat_detections': 0,
            'session_start': datetime.now()
        }

        # Performance monitoring
        self.frame_processing_times = []
        self.detection_history = defaultdict(list)

        # Load existing face database
        self.load_face_database()

        # Alarm settings
        self.alarm_cooldown = {}
        self.alarm_duration = self.config.get('alarm_duration', 5)
        self.alarm_enabled = self.config.get('alarm_enabled', True)

    def load_config(self, config_file):
        """Load configuration from JSON file"""
        default_config = {
            'similarity_threshold': 0.6,
            'alarm_duration': 5,
            'alarm_enabled': True,
            'frame_skip': 5,
            'age_model_path': {
                'proto': r"C:\Users\vishal\PycharmProjects\ai video analysis\deploy_age2.prototxt",
                'model': r"C:\Users\vishal\PycharmProjects\ai video analysis\age_net.caffemodel"
            },
            'detection_confidence': 0.5,
            'max_face_size': 500,
            'min_face_size': 30,
            'save_frame_interval': 30
        }

        if os.path.exists(config_file):
            try:
                with open(config_file, 'r') as f:
                    config = json.load(f)
                    # Merge with defaults
                    default_config.update(config)
            except Exception as e:
                logging.warning(f"Could not load config file: {e}. Using defaults.")

        return default_config

    def setup_age_detection(self):
        """Setup age detection model with error handling"""
        try:
            age_proto = self.config['age_model_path']['proto']
            age_model = self.config['age_model_path']['model']

            if not os.path.exists(age_proto) or not os.path.exists(age_model):
                logging.warning("Age detection model files not found. Age detection disabled.")
                self.age_net = None
                return

            self.age_net = cv2.dnn.readNet(age_model, age_proto)
            logging.info("Age detection model loaded successfully")
        except Exception as e:
            logging.error(f"Error loading age detection model: {e}")
            self.age_net = None

        # Age buckets
        self.DEFAULT_BUCKETS = ["0-2", "4-6", "8-12", "15-20", "25-32", "38-43", "48-53", "60+"]
        self.CUSTOM_BUCKETS = ["0_18", "19_24", "25_35", "36_55", "55_plus"]

    def create_directories(self):
        """Create necessary directories inside the 'face' folder"""
        directories = ['face_dataset', 'face_database', 'detected_faces', 'logs', 'reports']

        # Create base directory if it doesn't exist
        if not os.path.exists(self.base_path):
            os.makedirs(self.base_path)
            logging.info(f"Created base directory: {self.base_path}")

        # Create subdirectories
        for directory in directories:
            path = os.path.join(self.base_path, directory)
            if not os.path.exists(path):
                os.makedirs(path)
                logging.info(f"Created directory: {path}")

    def load_face_database(self):
        """Load existing face database from file with backup support"""
        database_file = os.path.join(self.base_path, 'face_database', 'face_database.pkl')
        backup_file = os.path.join(self.base_path, 'face_database', 'face_database_backup.pkl')

        for file_path in [database_file, backup_file]:
            if os.path.exists(file_path):
                try:
                    with open(file_path, 'rb') as f:
                        data = pickle.load(f)
                        self.face_database = data.get('database', {})
                        self.face_embeddings = data.get('embeddings', [])
                        self.face_names = data.get('names', [])
                    logging.info(f"Loaded {len(self.face_database)} faces from {file_path}")
                    return
                except Exception as e:
                    logging.error(f"Error loading face database from {file_path}: {e}")

        logging.info("Starting with empty face database")

    def save_face_database(self):
        """Save face database to file with backup"""
        database_file = os.path.join(self.base_path, 'face_database', 'face_database.pkl')
        backup_file = os.path.join(self.base_path, 'face_database', 'face_database_backup.pkl')

        try:
            data = {
                'database': self.face_database,
                'embeddings': self.face_embeddings,
                'names': self.face_names,
                'saved_at': datetime.now().isoformat()
            }

            # Create backup of existing file
            if os.path.exists(database_file):
                os.rename(database_file, backup_file)

            # Save new file
            with open(database_file, 'wb') as f:
                pickle.dump(data, f)
            logging.info("Face database saved successfully")

        except Exception as e:
            logging.error(f"Error saving face database: {e}")
            # Restore backup if save failed
            if os.path.exists(backup_file):
                os.rename(backup_file, database_file)

    def map_to_custom_bucket(self, age_preds):
        """Map age prediction to custom buckets with error handling"""
        try:
            default_bucket = self.DEFAULT_BUCKETS[age_preds.argmax()]
            age_value = int(default_bucket.split('-')[0].replace('+', ''))

            if age_value <= 18:
                return self.CUSTOM_BUCKETS[0]  # 0_18
            elif age_value <= 24:
                return self.CUSTOM_BUCKETS[1]  # 19_24
            elif age_value <= 35:
                return self.CUSTOM_BUCKETS[2]  # 25_35
            elif age_value <= 55:
                return self.CUSTOM_BUCKETS[3]  # 36_55
            else:
                return self.CUSTOM_BUCKETS[4]  # 55_plus
        except Exception as e:
            logging.error(f"Error mapping age bucket: {e}")
            return "Unknown"

    def predict_age(self, face):
        """Predict age using the existing age model with error handling"""
        if self.age_net is None:
            return "N/A"

        try:
            # Resize face if too large
            if face.shape[0] > self.config['max_face_size'] or face.shape[1] > self.config['max_face_size']:
                scale = self.config['max_face_size'] / max(face.shape[0], face.shape[1])
                new_size = (int(face.shape[1] * scale), int(face.shape[0] * scale))
                face = cv2.resize(face, new_size)

            blob = cv2.dnn.blobFromImage(
                face,
                scalefactor=1.0,
                size=(227, 227),
                mean=(78.4263377603, 87.7689143744, 114.895847746),
                swapRB=False
            )
            self.age_net.setInput(blob)
            age_preds = self.age_net.forward()
            return self.map_to_custom_bucket(age_preds[0])
        except Exception as e:
            logging.error(f"Error in age prediction: {e}")
            return "Unknown"

    def get_face_embedding(self, face_img):
        """Get face embedding using InsightFace with validation"""
        try:
            # Validate face image
            if face_img.size == 0 or face_img.shape[0] < self.config['min_face_size'] or face_img.shape[1] < \
                    self.config['min_face_size']:
                return None

            faces = self.face_app.get(face_img)
            if faces:
                return faces[0].embedding
            return None
        except Exception as e:
            logging.error(f"Error getting face embedding: {e}")
            return None

    def find_matching_face(self, embedding):
        """Find matching face in database with improved similarity calculation"""
        if len(self.face_embeddings) == 0:
            return None, 0

        try:
            # Calculate similarities
            similarities = cosine_similarity([embedding], self.face_embeddings)[0]
            max_similarity_idx = np.argmax(similarities)
            max_similarity = similarities[max_similarity_idx]

            if max_similarity > self.similarity_threshold:
                return self.face_names[max_similarity_idx], max_similarity
            return None, max_similarity
        except Exception as e:
            logging.error(f"Error finding matching face: {e}")
            return None, 0

    def save_new_face(self, face_img, embedding):
        """Save new face to database with enhanced metadata"""
        timestamp = datetime.now()
        timestamp_str = timestamp.strftime("%Y%m%d_%H%M%S")
        face_id = f"person_{len(self.face_database) + 1:04d}_{timestamp_str}"

        # Save face image with corrected path
        face_path = os.path.join(self.base_path, 'face_dataset', f"{face_id}.jpg")
        cv2.imwrite(face_path, face_img)

        # Add to database with enhanced metadata
        self.face_database[face_id] = {
            'embedding': embedding,
            'first_seen': timestamp.isoformat(),
            'last_seen': timestamp.isoformat(),
            'image_path': face_path,
            'detection_count': 1,
            'detection_sessions': [timestamp.isoformat()],
            'age_predictions': []
        }

        # Add to arrays for quick matching
        self.face_embeddings.append(embedding)
        self.face_names.append(face_id)

        # Update statistics
        self.session_stats['unique_faces'] += 1

        # Save database
        self.save_face_database()

        logging.info(f"New face saved as {face_id}")
        return face_id

    def update_face_detection(self, face_id, age_class=None):
        """Update face detection metadata"""
        if face_id in self.face_database:
            self.face_database[face_id]['detection_count'] += 1
            self.face_database[face_id]['last_seen'] = datetime.now().isoformat()
            self.face_database[face_id]['detection_sessions'].append(datetime.now().isoformat())

            if age_class and age_class != "Unknown":
                self.face_database[face_id]['age_predictions'].append(age_class)

    def play_alarm(self):
        """Play alarm sound with multiple tone pattern"""
        if not self.alarm_enabled:
            return

        try:
            # Create alarm pattern: high-low-high beeps
            frequencies = [1000, 600, 1000]
            duration = 0.3
            sample_rate = 22050

            for freq in frequencies:
                frames = int(duration * sample_rate)
                arr = np.zeros(frames)

                for i in range(frames):
                    arr[i] = np.sin(2 * np.pi * freq * i / sample_rate)

                arr = (arr * 32767 * 0.3).astype(np.int16)  # Reduced volume
                stereo_arr = np.zeros((frames, 2), dtype=np.int16)
                stereo_arr[:, 0] = arr
                stereo_arr[:, 1] = arr

                sound = pygame.sndarray.make_sound(stereo_arr)
                sound.play()
                time.sleep(duration + 0.1)

        except Exception as e:
            logging.error(f"Error playing alarm: {e}")

    def trigger_alarm(self, face_id):
        """Trigger alarm for repeat detection with enhanced logic"""
        current_time = time.time()

        # Check cooldown
        if face_id in self.alarm_cooldown:
            if current_time - self.alarm_cooldown[face_id] < self.alarm_duration:
                return

        self.alarm_cooldown[face_id] = current_time
        self.session_stats['repeat_detections'] += 1

        # Play alarm in separate thread
        alarm_thread = threading.Thread(target=self.play_alarm)
        alarm_thread.daemon = True
        alarm_thread.start()

        # Log detection with more details
        detection_count = self.face_database[face_id]['detection_count']
        logging.warning(f"🚨 REPEAT DETECTION ALARM: {face_id} - Detection #{detection_count}")

        # Add to detection history
        self.detection_history[face_id].append(datetime.now())

    def process_frame(self, frame):
        """Process a single frame with performance monitoring"""
        start_time = time.time()

        try:
            # Get faces using InsightFace
            faces = self.face_app.get(frame)
            self.session_stats['total_detections'] += len(faces)

            for face in faces:
                # Get bounding box
                bbox = face.bbox.astype(int)
                x1, y1, x2, y2 = bbox

                # Validate bounding box
                if x2 <= x1 or y2 <= y1:
                    continue

                # Extract face region with padding
                padding = 10
                x1_pad = max(0, x1 - padding)
                y1_pad = max(0, y1 - padding)
                x2_pad = min(frame.shape[1], x2 + padding)
                y2_pad = min(frame.shape[0], y2 + padding)

                face_img = frame[y1_pad:y2_pad, x1_pad:x2_pad]

                if face_img.size == 0:
                    continue

                # Get face embedding
                embedding = face.embedding

                # Find matching face
                matched_id, similarity = self.find_matching_face(embedding)

                # Predict age
                age_class = self.predict_age(face_img)

                if matched_id:
                    # Known face - trigger alarm and update
                    self.update_face_detection(matched_id, age_class)
                    label = f"ID: {matched_id.split('_')[1]} (conf: {similarity:.2f})"
                    color = (0, 0, 255)  # Red for known faces

                    # Trigger alarm
                    self.trigger_alarm(matched_id)

                else:
                    # New face - save to database
                    face_id = self.save_new_face(face_img, embedding)
                    label = f"NEW: {face_id.split('_')[1]}"
                    color = (0, 255, 0)  # Green for new faces

                # Draw enhanced bounding box and labels
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                # Background for text
                text_bg_height = 60
                cv2.rectangle(frame, (x1, y1 - text_bg_height), (x2, y1), color, -1)

                # Labels with better positioning
                cv2.putText(frame, label, (x1 + 5, y1 - 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.putText(frame, f"Age: {age_class}", (x1 + 5, y1 - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

                # Save detected face image with timestamp - corrected path
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                detection_path = os.path.join(self.base_path, 'detected_faces', f"detection_{timestamp}.jpg")
                cv2.imwrite(detection_path, face_img)

        except Exception as e:
            logging.error(f"Error processing frame: {e}")

        # Record processing time
        processing_time = time.time() - start_time
        self.frame_processing_times.append(processing_time)

        # Keep only last 100 processing times for memory efficiency
        if len(self.frame_processing_times) > 100:
            self.frame_processing_times.pop(0)

        return frame

    def draw_statistics_overlay(self, frame):
        """Draw statistics overlay on frame"""
        try:
            # Statistics text
            session_duration = datetime.now() - self.session_stats['session_start']
            avg_processing_time = np.mean(self.frame_processing_times) if self.frame_processing_times else 0

            stats_text = [
                f"Session Time: {str(session_duration).split('.')[0]}",
                f"Total Faces: {len(self.face_database)}",
                f"New This Session: {self.session_stats['unique_faces']}",
                f"Repeat Detections: {self.session_stats['repeat_detections']}",
                f"Avg Processing: {avg_processing_time:.3f}s"
            ]

            # Draw background
            overlay_height = len(stats_text) * 25 + 20
            cv2.rectangle(frame, (10, 10), (350, overlay_height), (0, 0, 0), -1)
            cv2.rectangle(frame, (10, 10), (350, overlay_height), (255, 255, 255), 2)

            # Draw text
            for i, text in enumerate(stats_text):
                cv2.putText(frame, text, (20, 35 + i * 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        except Exception as e:
            logging.error(f"Error drawing statistics overlay: {e}")

    def run_video_analysis(self, video_path, display_mode='auto'):
        """Run video analysis with enhanced features and display options

        Args:
            video_path: Path to video file
            display_mode: 'auto', 'display', 'headless', or 'save_frames'
        """
        camera = cv2.VideoCapture(video_path)

        if not camera.isOpened():
            logging.error("Could not open video source.")
            return

        # Get video properties
        fps = camera.get(cv2.CAP_PROP_FPS) or 30
        total_frames = int(camera.get(cv2.CAP_PROP_FRAME_COUNT))

        logging.info(f"Video properties: {total_frames} frames at {fps} FPS")

        # Determine display mode
        if display_mode == 'auto':
            display_mode = self.detect_display_capability()

        logging.info(f"Running in {display_mode} mode")

        windows = {}
        frame_count = 0
        skip_frames = self.config.get('frame_skip', 5)
        save_interval = self.config.get('save_frame_interval', 30)  # Save every 30 processed frames

        try:
            while True:
                ret, frame = camera.read()
                if not ret or frame is None:
                    logging.info("End of video or failed to read frame.")
                    break

                frame_count += 1

                # Process every nth frame for performance
                if frame_count % skip_frames == 0:
                    frame = self.process_frame(frame)
                    processed_frame_count = frame_count // skip_frames

                    # Draw statistics overlay
                    self.draw_statistics_overlay(frame)

                    # Handle different display modes
                    if display_mode == 'display':
                        # Try to display the frame
                        try:
                            window_name = "Enhanced Face Recognition System"
                            if window_name not in windows:
                                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
                                cv2.resizeWindow(window_name, 1200, 800)
                                windows[window_name] = True

                            cv2.imshow(window_name, frame)

                            # Break on 'q' key, pause on 'p'
                            key = cv2.waitKey(1) & 0xFF
                            if key == ord('q'):
                                logging.info("Exit signal received. Shutting down display.")
                                break
                            elif key == ord('p'):
                                logging.info("Paused. Press any key to continue...")
                                cv2.waitKey(0)
                        except cv2.error as e:
                            logging.error(f"Display error: {e}. Switching to headless mode.")
                            display_mode = 'headless'

                    elif display_mode == 'save_frames':
                        # Save processed frames periodically - corrected path
                        if processed_frame_count % save_interval == 0:
                            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                            frame_path = os.path.join(self.base_path, 'detected_faces',
                                                      f"processed_frame_{timestamp}_{processed_frame_count}.jpg")
                            cv2.imwrite(frame_path, frame)
                            logging.info(f"Saved processed frame: {frame_path}")

                    elif display_mode == 'headless':
                        # Headless mode - just log progress
                        if processed_frame_count % 50 == 0:
                            progress = (frame_count / total_frames) * 100 if total_frames > 0 else 0
                            logging.info(f"Processing progress: {progress:.1f}% ({frame_count}/{total_frames} frames)")

                # In headless mode, check for Ctrl+C more frequently
                if display_mode == 'headless' and frame_count % 10 == 0:
                    # Small delay to allow for keyboard interrupt
                    time.sleep(0.001)

        except KeyboardInterrupt:
            logging.info("Interrupted by user")
        except Exception as e:
            logging.error(f"Error during video analysis: {e}")
        finally:
            # Cleanup
            camera.release()
            if display_mode == 'display':
                try:
                    cv2.destroyAllWindows()
                except:
                    pass

            # Generate and save final report
            self.generate_session_report()

    def detect_display_capability(self):
        """Detect if display is available"""
        try:
            # Try to create a test window
            test_frame = np.zeros((100, 100, 3), dtype=np.uint8)
            cv2.namedWindow("test_window", cv2.WINDOW_NORMAL)
            cv2.imshow("test_window", test_frame)
            cv2.waitKey(1)
            cv2.destroyWindow("test_window")
            return 'display'
        except cv2.error:
            logging.warning("Display not available. Running in headless mode.")
            return 'headless'
        except Exception as e:
            logging.warning(f"Display detection failed: {e}. Running in headless mode.")
            return 'headless'

    def generate_session_report(self):
        """Generate detailed session report"""
        try:
            session_end = datetime.now()
            session_duration = session_end - self.session_stats['session_start']

            report = {
                'session_info': {
                    'start_time': self.session_stats['session_start'].isoformat(),
                    'end_time': session_end.isoformat(),
                    'duration': str(session_duration),
                    'total_faces_in_db': len(self.face_database),
                    'new_faces_this_session': self.session_stats['unique_faces'],
                    'total_detections': self.session_stats['total_detections'],
                    'repeat_detections': self.session_stats['repeat_detections']
                },
                'face_details': {},
                'performance': {
                    'avg_processing_time': np.mean(self.frame_processing_times) if self.frame_processing_times else 0,
                    'max_processing_time': np.max(self.frame_processing_times) if self.frame_processing_times else 0,
                    'min_processing_time': np.min(self.frame_processing_times) if self.frame_processing_times else 0
                }
            }

            # Add face details
            for face_id, data in self.face_database.items():
                report['face_details'][face_id] = {
                    'detection_count': data['detection_count'],
                    'first_seen': data['first_seen'],
                    'last_seen': data['last_seen'],
                    'most_common_age': max(set(data.get('age_predictions', ['Unknown'])),
                                           key=data.get('age_predictions', ['Unknown']).count) if data.get(
                        'age_predictions') else 'Unknown'
                }

            # Save report - corrected path
            report_file = os.path.join(self.base_path, 'reports',
                                       f"session_report_{session_end.strftime('%Y%m%d_%H%M%S')}.json")
            with open(report_file, 'w') as f:
                json.dump(report, f, indent=2)

            logging.info(f"Session report saved to {report_file}")

            # Print summary to console
            self.print_session_summary(report)

        except Exception as e:
            logging.error(f"Error generating session report: {e}")

    def print_session_summary(self, report):
        """Print session summary to console"""
        print("\n" + "=" * 60)
        print("FACE RECOGNITION SESSION SUMMARY")
        print("=" * 60)
        print(f"Session Duration: {report['session_info']['duration']}")
        print(f"Total Faces in Database: {report['session_info']['total_faces_in_db']}")
        print(f"New Faces This Session: {report['session_info']['new_faces_this_session']}")
        print(f"Total Detections: {report['session_info']['total_detections']}")
        print(f"Repeat Detections (Alarms): {report['session_info']['repeat_detections']}")
        print(f"Average Processing Time: {report['performance']['avg_processing_time']:.3f}s")
        print("\nFACE DETECTION DETAILS:")
        print("-" * 40)

        # Sort faces by detection count
        sorted_faces = sorted(report['face_details'].items(),
                              key=lambda x: x[1]['detection_count'], reverse=True)

        for face_id, data in sorted_faces[:10]:  # Show top 10
            print(f"- {face_id}: {data['detection_count']} detections, Age: {data['most_common_age']}")

        if len(sorted_faces) > 10:
            print(f"... and {len(sorted_faces) - 10} more faces")

        print("=" * 60)

    def cleanup_old_detections(self, days_old=30):
        """Clean up old detection files"""
        try:
            cutoff_date = datetime.now() - timedelta(days=days_old)
            deleted_count = 0

            detected_faces_path = os.path.join(self.base_path, 'detected_faces')

            for filename in os.listdir(detected_faces_path):
                file_path = os.path.join(detected_faces_path, filename)
                if os.path.isfile(file_path):
                    file_time = datetime.fromtimestamp(os.path.getmtime(file_path))
                    if file_time < cutoff_date:
                        os.remove(file_path)
                        deleted_count += 1

            logging.info(f"Cleaned up {deleted_count} old detection files")

        except Exception as e:
            logging.error(f"Error cleaning up old detections: {e}")


# Configuration file creation helper
def create_default_config():
    """Create default configuration file"""
    default_config = {
        "similarity_threshold": 0.6,
        "alarm_duration": 5,
        "alarm_enabled": True,
        "frame_skip": 5,
        "age_model_path": {
            "proto": "C:\\Users\\vishal\\PycharmProjects\\ai video analysis\\deploy_age2.prototxt",
            "model": "C:\\Users\\vishal\\PycharmProjects\\ai video analysis\\age_net.caffemodel"
        },
        "detection_confidence": 0.5,
        "max_face_size": 500,
        "min_face_size": 30,
        "save_frame_interval": 30
    }

    with open('config.json', 'w') as f:
        json.dump(default_config, f, indent=2)

    print("Default configuration file created: config.json")


# Main execution
if __name__ == "__main__":
    # Create default config if it doesn't exist
    if not os.path.exists('config.json'):
        create_default_config()

    # Initialize the enhanced system
    face_system = FaceRecognitionSystem()

    # Clean up old files (optional)
    face_system.cleanup_old_detections()

    # Run video analysis
    video_path = r"3.mp4"  # Your video path

    # Run video analysis with different modes:
    # 'auto' - automatically detect display capability
    # 'display' - force display mode (will fail if no GUI support)
    # 'headless' - run without display (good for servers/headless systems)
    # 'save_frames' - save processed frames instead of displaying

    try:
        # Auto-detect display capability and run accordingly
        face_system.run_video_analysis(video_path, display_mode='auto')

        # Or explicitly choose a mode:
        # face_system.run_video_analysis(video_path, display_mode='headless')
        # face_system.run_video_analysis(video_path, display_mode='save_frames')

    except KeyboardInterrupt:
        logging.info("Program interrupted by user")
    except Exception as e:
        logging.error(f"Unexpected error: {e}")
    finally:
        logging.info("Face recognition system shutdown complete")