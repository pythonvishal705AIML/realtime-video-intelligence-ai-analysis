import os
import sys
import logging as log
import time
import csv
from collections import defaultdict, deque
from typing import Tuple, List, Dict, DefaultDict, Set
from pathlib import Path
from datetime import datetime, timedelta
import colorsys
import threading
import queue
from copy import deepcopy
import argparse  # Added for argument parsing

# Suppress PyTorch verbose logging
os.environ['TORCH_CPP_LOG_LEVEL'] = 'WARNING'
os.environ['NCCL_DEBUG'] = 'WARNING'

import cv2
import numpy as np
from ultralytics import YOLO
import torch
import json

class ZoneStatsRecorder:
    def __init__(self, save_interval: int = 60, data_dir: Path = None):
        self.save_interval = save_interval
        self.last_save_time = time.time()
        
        self.data_dir = data_dir if data_dir else Path('data')
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.csv_file = self.data_dir / f"zone_stats_all_streams_{timestamp}.csv"
        self._init_csv_file()

    def _init_csv_file(self) -> None:
        headers = ['Timestamp', 'Stream_ID', 'Zone_Name', 'Current_Count', 
                   'Employee_Count', 'Min_Time', 'Avg_Time', 'Max_Time']
        
        with open(self.csv_file, 'w', newline='') as f:
            csv.writer(f).writerow(headers)
            log.info(f"Created new consolidated stats file: {self.csv_file}")

    def should_save(self) -> bool:
        """
        Check if it's time to save stats based on the save interval.
        """
        return (time.time() - self.last_save_time) >= self.save_interval

    def save_stats(self, stream_id: int, stats: Dict[str, Dict]) -> None:
        current_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        rows = []
        
        for zone_name, zone_stats in stats.items():
            row = [
                current_time,
                stream_id,
                zone_name,
                zone_stats['current_count'],
                zone_stats['employee_count'],
                round(zone_stats['min_time'], 2),
                round(zone_stats['avg_time'], 2),
                round(zone_stats['max_time'], 2)
            ]
            rows.append(row)
        
        with open(self.csv_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerows(rows)
        
        self.last_save_time = time.time()
        log.info(f"Stats saved to CSV for stream {stream_id} at {current_time}")

class TrackManager:
    def __init__(self):
        self.next_id = 1
        self.active_tracks = {}
        self.track_history = {}
        self.last_seen = {}
        self.id_positions = {}
        self.track_timeout = 1.0
        self.track_colors = {}

    def get_stable_color(self, track_id: int) -> tuple:
        if track_id not in self.track_colors:
            hue = (track_id * 0.1) % 1.0
            rgb = tuple(int(x * 255) for x in colorsys.hsv_to_rgb(hue, 0.8, 1.0))
            self.track_colors[track_id] = rgb
        return self.track_colors[track_id]

    def update_track(self, detection_id: int, position: tuple, current_time: float) -> int:
        center_x, center_y = position
        matched_id = None
        min_distance = float('inf')
        
        for existing_id, last_pos in self.id_positions.items():
            if current_time - self.last_seen[existing_id] < self.track_timeout:
                distance = self.calculate_distance(position, last_pos)
                if distance < 50 and distance < min_distance:
                    min_distance = distance
                    matched_id = existing_id

        if matched_id is None:
            matched_id = self.next_id
            self.next_id += 1
            self.track_history[matched_id] = deque(maxlen=30)
            
        self.active_tracks[matched_id] = position
        self.last_seen[matched_id] = current_time
        self.id_positions[matched_id] = position
        self.track_history[matched_id].append(position)

        return matched_id

    @staticmethod
    def calculate_distance(pos1: tuple, pos2: tuple) -> float:
        return np.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)

    def cleanup_old_tracks(self, current_time: float) -> Set[int]:
        removed_tracks = set()
        for track_id in list(self.active_tracks.keys()):
            if current_time - self.last_seen[track_id] > self.track_timeout:
                removed_tracks.add(track_id)
                self.active_tracks.pop(track_id, None)
                self.id_positions.pop(track_id, None)
        return removed_tracks

class ZoneTracker:
    def __init__(self, zones: Dict[str, np.ndarray]):
        self.zones = zones
        self.zone_counts = {zone: 0 for zone in zones}
        self.zone_times = defaultdict(lambda: defaultdict(float))
        self.zone_entries = defaultdict(lambda: defaultdict(float))
        self.current_zones = defaultdict(str)
        self.employee_counts = defaultdict(int)  # Track counts of employees specifically

    def update(self, track_id: int, position: tuple, current_time: float) -> str:
        current_zone = None
        for zone_name, zone_points in self.zones.items():
            if cv2.pointPolygonTest(zone_points, position, False) >= 0:
                current_zone = zone_name
                if track_id not in self.current_zones or self.current_zones[track_id] != zone_name:
                    if track_id in self.current_zones:
                        prev_zone = self.current_zones[track_id]
                        self.zone_counts[prev_zone] = max(0, self.zone_counts[prev_zone] - 1)
                        exit_time = current_time - self.zone_entries[track_id][prev_zone]
                        self.zone_times[track_id][prev_zone] += exit_time
                        if "Emp" in prev_zone:  # Update employee count if leaving Emp area
                            self.employee_counts[prev_zone] = max(0, self.employee_counts[prev_zone] - 1)

                    self.zone_counts[zone_name] += 1
                    self.zone_entries[track_id][zone_name] = current_time
                    self.current_zones[track_id] = zone_name
                    if "Emp" in zone_name:  # Increment employee count if entering Emp area
                        self.employee_counts[zone_name] += 1
                break
        return current_zone

    def remove_track(self, track_id: int, current_time: float):
        if track_id in self.current_zones:
            zone_name = self.current_zones[track_id]
            self.zone_counts[zone_name] = max(0, self.zone_counts[zone_name] - 1)
            if track_id in self.zone_entries and zone_name in self.zone_entries[track_id]:
                exit_time = current_time - self.zone_entries[track_id][zone_name]
                self.zone_times[track_id][zone_name] += exit_time
            if "Emp" in zone_name:  # Update employee count if leaving Emp area
                self.employee_counts[zone_name] = max(0, self.employee_counts[zone_name] - 1)
            del self.current_zones[track_id]

    def get_zone_stats(self) -> Dict[str, Dict]:
        stats = {}
        for zone_name in self.zones:
            zone_times = []
            for track_id, times in self.zone_times.items():
                if zone_name in times:
                    time_spent = times[zone_name]
                    zone_times.append(time_spent)
            
            stats[zone_name] = {
                'current_count': self.zone_counts[zone_name],
                'employee_count': self.employee_counts.get(zone_name, 0),
                'min_time': min(zone_times) if zone_times else 0,
                'avg_time': np.mean(zone_times) if zone_times else 0,
                'max_time': max(zone_times) if zone_times else 0
            }
        return stats

class PersonTracker:
    def __init__(self, model_path: str, zones_config: Dict[str, np.ndarray], 
                 stream_id: int, data_dir: Path, stats_recorder: ZoneStatsRecorder):
        self.stream_id = stream_id
        self.data_dir = data_dir
        self.model = YOLO(model_path)
        self.zones = zones_config
        self.track_manager = TrackManager()
        self.zone_tracker = ZoneTracker(self.zones)
        self.stats_recorder = stats_recorder
        self.processing_times = deque(maxlen=30)

    def draw_stats(self, frame: np.ndarray, stats: Dict[str, Dict]) -> np.ndarray:
        overlay = frame.copy()
        stats_height = len(stats) * 30 + 40
        cv2.rectangle(overlay, (0, 0), (frame.shape[1], stats_height), (0, 0, 0), -1)
        
        y = 30
        for zone_name, zone_stats in stats.items():
            text = (f"{zone_name}: Current: {zone_stats['current_count']} | "
                   f"Min: {zone_stats['min_time']:.1f}s | "
                   f"Avg: {zone_stats['avg_time']:.1f}s | "
                   f"Max: {zone_stats['max_time']:.1f}s")
            cv2.putText(overlay, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.6, (255, 255, 255), 2)
            y += 30
            
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        return frame

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        current_time = time.time()
        start_time = time.time()

        try:
            results = self.model.track(
                source=frame,
                conf=0.5,
                iou=0.7,
                persist=True,
                tracker="bytetrack.yaml",
                classes=[0],
                verbose=False
            )
        except Exception as e:
            log.error(f"Detection error in stream {self.stream_id}: {e}")
            return frame

        for zone_name, zone_points in self.zones.items():
            color = self.track_manager.get_stable_color(hash(zone_name))
            cv2.polylines(frame, [zone_points], True, color, 2)
            x, y = zone_points[0]
            cv2.putText(frame, zone_name, (int(x), int(y - 10)),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        if results and results[0].boxes:
            boxes = results[0].boxes.data.cpu().numpy()
            
            for box in boxes:
                if len(box) >= 7 and not np.isnan(box[6]):
                    detection_id = int(box[6])
                    confidence = box[4]
                    
                    if confidence < 0.5:
                        continue
                    
                    center_x = (box[0] + box[2]) / 2
                    center_y = (box[1] + box[3]) / 2
                    
                    track_id = self.track_manager.update_track(
                        detection_id, (center_x, center_y), current_time
                    )
                    color = self.track_manager.get_stable_color(track_id)
                    
                    current_zone = self.zone_tracker.update(
                        track_id, (center_x, center_y), current_time
                    )
                    
                    x1, y1, x2, y2 = map(int, box[:4])
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    
                    info_text = f"ID: {track_id}"
                    if current_zone:
                        zone_time = current_time - self.zone_tracker.zone_entries[track_id][current_zone]
                        info_text += f" | {current_zone}: {int(zone_time)}s"
                    
                    text_size, _ = cv2.getTextSize(info_text, cv2.FONT_HERSHEY_SIMPLEX, 
                                                 0.5, 2)
                    cv2.rectangle(frame, 
                                (x1, y1 - text_size[1] - 4),
                                (x1 + text_size[0], y1),
                                (0, 0, 0), -1)
                    cv2.putText(frame, info_text, (x1, y1 - 5),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    
                    if track_id in self.track_manager.track_history:
                        history = np.array(self.track_manager.track_history[track_id])
                        if len(history) >= 2:
                            cv2.polylines(frame, [history.astype(np.int32)], False, color, 2)

        removed_tracks = self.track_manager.cleanup_old_tracks(current_time)
        for track_id in removed_tracks:
            self.zone_tracker.remove_track(track_id, current_time)

        stats = self.zone_tracker.get_zone_stats()
        if self.stats_recorder.should_save():
            self.stats_recorder.save_stats(self.stream_id, stats)
        
        frame = self.draw_stats(frame, stats)

        self.processing_times.append(time.time() - start_time)
        if self.processing_times:
            fps = 1.0 / (sum(self.processing_times) / len(self.processing_times))
            cv2.putText(frame, f"Stream {self.stream_id} - FPS: {fps:.1f}", 
                        (frame.shape[1] - 200, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        return frame

class MultiStreamTracker:
    def __init__(self, stream_urls: Dict[int, str], zones_config: str, headless: bool = False):
        self.stream_urls = stream_urls
        self.zones_config = self.load_zones_config(zones_config)
        self.headless = headless  # Store headless flag
        self.display_queue = queue.Queue() if not self.headless else None  # Initialize queue only if not headless
        self.trackers = {}
        self.streams = {}
        self.running = True
        
        # Set data_dir to the desired path
        self.data_dir = r"C:\Users\KRYP MEDIA\Desktop\FInal_Codes\queuecsv"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        self.stats_recorder = ZoneStatsRecorder(data_dir=self.data_dir)
        self.stats_lock = threading.Lock()  # Ensure thread safety
        self._setup_logging()

    def _setup_logging(self):
        # Configure logging to output to console only
        log.getLogger().handlers = []  # Remove existing handlers
        console_handler = log.StreamHandler(sys.stdout)
        formatter = log.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        console_handler.setFormatter(formatter)
        log.getLogger().addHandler(console_handler)
        log.getLogger().setLevel(log.INFO)

    def load_zones_config(self, json_path: str) -> Dict[int, Dict[str, np.ndarray]]:
        try:
            with open(json_path) as f:
                zones_data = json.load(f)
            return {
                int(stream_id): {
                    zone_name: np.array(zone["points"], np.int32)
                    for zone_name, zone in config.items()
                }
                for stream_id, config in zones_data.items()
            }
        except Exception as e:
            log.error(f"Failed to load zones configuration: {e}")
            return {
                stream_id: {
                    f"Stream{stream_id}_Zone1": np.array([[100, 100], [300, 100], [300, 300], [100, 300]], np.int32),
                    f"Stream{stream_id}_Zone2": np.array([[400, 100], [600, 100], [600, 300], [400, 300]], np.int32),
                }
                for stream_id in self.stream_urls
            }

    def initialize_stream(self, stream_url: str, channel_id: int):
        try:
            zones = self.zones_config.get(channel_id, {})
            tracker = PersonTracker(
                model_path= r"C:\Users\KRYP MEDIA\Desktop\FInal_Codes\yolov8m.pt",
                zones_config=zones,
                stream_id=channel_id,
                data_dir=self.data_dir,
                stats_recorder=self.stats_recorder,
            )
            self.trackers[channel_id] = tracker
            cap = cv2.VideoCapture(stream_url)
            if not cap.isOpened():
                log.error(f"Failed to open stream for channel {channel_id}: {stream_url}")
                return False
            self.streams[channel_id] = cap
            log.info(f"Initialized stream for channel {channel_id}")
            return True
        except Exception as e:
            log.error(f"Error initializing stream for channel {channel_id}: {e}")
            return False

    def process_stream(self, channel_id: int):
        while self.running:
            try:
                cap = self.streams[channel_id]
                tracker = self.trackers[channel_id]
                ret, frame = cap.read()
                if not ret:
                    log.warning(f"Failed to read frame from channel {channel_id}, reconnecting...")
                    time.sleep(1)
                    cap.release()
                    cap = cv2.VideoCapture(self.stream_urls[channel_id])
                    self.streams[channel_id] = cap
                    continue
                processed_frame = tracker.process_frame(frame)
                if not self.headless:
                    self.display_queue.put((channel_id, processed_frame))
            except Exception as e:
                log.error(f"Error processing stream for channel {channel_id}: {e}")
                time.sleep(1)

    def collect_stats(self):
        """Collect stats from all streams and save them with the same timestamp."""
        with self.stats_lock:
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            for channel_id, tracker in self.trackers.items():
                stats = tracker.zone_tracker.get_zone_stats()
                self.stats_recorder.save_stats(channel_id, stats)
            log.info("Collected and saved stats for all streams.")

    def start_stats_timer(self):
        """Start a repeating timer to collect stats every 60 seconds."""
        def timer_task():
            while self.running:
                self.collect_stats()
                time.sleep(60)

        threading.Thread(target=timer_task, daemon=True).start()

    def display_frames(self):
        if self.headless:
            return  # Do not start display if headless

        windows = {}
        while self.running:
            try:
                channel_id, frame = self.display_queue.get(timeout=1)
                window_name = f"Channel {channel_id}"
                if window_name not in windows:
                    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
                    cv2.resizeWindow(window_name, 800, 600)
                    windows[window_name] = True
                cv2.imshow(window_name, frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    self.running = False
            except queue.Empty:
                continue
        for window in windows:
            cv2.destroyWindow(window)

    def run(self):
        try:
            threads = []
            for channel_id, url in self.stream_urls.items():
                if self.initialize_stream(url, channel_id):
                    thread = threading.Thread(target=self.process_stream, args=(channel_id,))
                    thread.start()
                    threads.append(thread)
            self.start_stats_timer()  # Start stats collection timer
            if not self.headless:
                display_thread = threading.Thread(target=self.display_frames)
                display_thread.start()
                threads.append(display_thread)
            for thread in threads:
                thread.join()
        except KeyboardInterrupt:
            log.info("Application stopped by user.")
        except Exception as e:
            log.error(f"An error occurred: {e}")
        finally:
            self.running = False
            for cap in self.streams.values():
                cap.release()
            if not self.headless:
                cv2.destroyAllWindows()
            log.info("Application terminated.")

def main():
    parser = argparse.ArgumentParser(description="Multi-stream Person Tracker")
    parser.add_argument('--headless', action='store_true', help='Run in headless mode without displaying frames')
    args = parser.parse_args()

    # RTSP URLs with channel numbers as keys
    rtsp_urls = {
        r"3.mp4"
        #202: "rtsp://xsens:admin12345@192.168.0.100:554/Streaming/channels/202",
        # 102: "rtsp://xlens:xLens000@182.156.142.54:554/Streaming/channels/501",
        #402: "rtsp://xsens:admin12345@192.168.0.100:554/Streaming/channels/402",
        #302: "rtsp://xsens:admin12345@192.168.0.100:554/Streaming/channels/302",
        #502: "rtsp://xsens:admin12345@192.168.0.100:554/Streaming/channels/502"
    }
    
    # Initialize and run multi-stream tracker with headless option
    tracker = MultiStreamTracker(rtsp_urls, "zones.json", headless=args.headless)
    tracker.run()

if __name__ == "__main__":
    main()
