import cv2
import numpy as np
import json
import os
import time
import tkinter as tk
from tkinter import filedialog
from datetime import datetime

# Global variables
current_points = []
zones = {}
stream_id = "default"  # Default stream ID
cap = None  # Global VideoCapture object

def click_event(event, x, y, flags, param):
    """Mouse callback to collect points on left mouse button click."""
    global current_points
    if event == cv2.EVENT_LBUTTONDOWN:
        current_points.append([x, y])
        print(f"Point added: ({x}, {y})")

def select_image_file():
    """Open file dialog to select an image file."""
    root = tk.Tk()
    root.withdraw()  # Hide main window
    file_path = filedialog.askopenfilename(
        title="Select Image File",
        filetypes=(("Image files", "*.jpg;*.jpeg;*.png;*.bmp"), ("All files", "*.*"))
    )
    root.destroy()
    return file_path

def get_stream_id():
    """Load or prompt for a stream ID and save it for future use."""
    global stream_id
    config_file = "rtsp_config.json"
    if os.path.exists(config_file):
        try:
            with open(config_file, "r") as f:
                config = json.load(f)
                if "stream_id" in config:
                    stream_id = config["stream_id"]
                    print(f"Using saved stream ID: {stream_id}")
        except Exception as e:
            print(f"Warning: Could not load config: {str(e)}")
    if stream_id == "default":
        new_id = input("Enter stream ID (or press Enter to use 'default'): ").strip()
        if new_id:
            stream_id = new_id
        with open(config_file, "w") as f:
            json.dump({"stream_id": stream_id}, f)
        print(f"Stream ID '{stream_id}' saved for future use")
    return stream_id

def load_zones(output_file="zones.json"):
    """Load previously saved zones from a JSON file."""
    global zones
    if os.path.exists(output_file):
        try:
            with open(output_file, "r") as f:
                zones = json.load(f)
            print(f"Loaded existing zones from {output_file}")
        except Exception as e:
            print(f"Warning: Error loading zones file: {str(e)}")
    else:
        zones = {}
    return zones

def save_zones(output_file="zones.json"):
    """Save the zones dictionary to a JSON file."""
    try:
        with open(output_file, "w") as f:
            json.dump(zones, f, indent=4)
        print(f"Zones saved to {output_file}")
    except Exception as e:
        print(f"Error saving zones: {str(e)}")

def get_frame_from_rtsp(rtsp_url):
    """Attempt to connect to the RTSP stream using multiple backends."""
    global cap
    print(f"Attempting to connect to RTSP stream: {rtsp_url}")
    
    connection_methods = [
        {"name": "Default method", "cap": cv2.VideoCapture(rtsp_url)},
        {"name": "FFMPEG backend", "cap": cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)},
        {"name": "GStreamer backend", "cap": cv2.VideoCapture(rtsp_url, cv2.CAP_GSTREAMER) 
         if hasattr(cv2, 'CAP_GSTREAMER') else None},
        {"name": "MSMF backend", "cap": cv2.VideoCapture(rtsp_url, cv2.CAP_MSMF) 
         if hasattr(cv2, 'CAP_MSMF') else None},
    ]
    
    for method in connection_methods:
        if method["cap"] is None:
            print(f"Skipping {method['name']} (not available)")
            continue
        print(f"Trying {method['name']}...")
        cap = method["cap"]
        if not cap.isOpened():
            print(f"{method['name']} failed to open the stream")
            cap.release()
            continue
        
        # Try reading a few frames to verify the connection
        for attempt in range(10):
            ret, frame = cap.read()
            if ret and frame is not None and frame.size > 0:
                print(f"Successfully connected using {method['name']}")
                return cap
            time.sleep(0.5)
        print(f"{method['name']} did not provide a valid frame. Trying next method.")
        cap.release()
    
    print("All connection methods failed. Exiting streaming mode.")
    return None

def create_zones(rtsp_url, is_rtsp=True, output_file="zones.json"):
    """Main function to create zones on a live stream or image."""
    global current_points, zones, stream_id, cap

    # Load stream ID and zones from config
    stream_id = get_stream_id()
    zones = load_zones(output_file)
    
    # Set up the video source
    frame = None
    if is_rtsp:
        cap = get_frame_from_rtsp(rtsp_url)
        if cap is None:
            choice = input("RTSP stream failed. Do you want to select a local image file? (y/n): ").strip().lower()
            if choice == 'y':
                image_path = select_image_file()
                if image_path and os.path.exists(image_path):
                    frame = cv2.imread(image_path)
                else:
                    print("No valid image file selected. Exiting.")
                    return
            else:
                print("Exiting application.")
                return
    else:
        image_path = select_image_file()
        if image_path and os.path.exists(image_path):
            frame = cv2.imread(image_path)
        else:
            print("No valid image file selected. Exiting.")
            return

    # Create a window and attach the mouse callback
    window_name = f"RTSP Zone Creator - Stream: {stream_id}"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, click_event)
    
    print("\nInstructions:")
    print(" - Click on the video to add points for a zone.")
    print(" - Press 'n' to finalize the current zone (you will be prompted for a zone name).")
    print(" - Press 'r' to reset the current points.")
    print(" - Press 'i' to change the stream ID.")
    print(" - Press 's' to save a screenshot of the current view.")
    if not is_rtsp:
        print(" - Press 'l' to load a different local image file.")
    print(" - Press 'q' to quit and save all zones.\n")
    
    # Main loop: continuously update the frame
    while True:
        if is_rtsp:
            ret, frame = cap.read()
            if not ret or frame is None or frame.size == 0:
                print("Failed to grab frame from stream. Retrying...")
                time.sleep(0.5)
                continue
            clone = frame.copy()
        else:
            clone = frame.copy()
        
        h, w = clone.shape[:2]
        
        # Draw current drawing points
        if current_points:
            for point in current_points:
                cv2.circle(clone, tuple(point), 5, (0, 255, 0), -1)
            if len(current_points) > 1:
                pts = np.array(current_points, np.int32).reshape((-1, 1, 2))
                cv2.polylines(clone, [pts], isClosed=False, color=(0, 255, 0), thickness=2)
        
        # Draw existing zones for this stream
        if stream_id in zones:
            for zone_name, zone_data in zones[stream_id].items():
                if "points" in zone_data and len(zone_data["points"]) > 1:
                    pts = np.array(zone_data["points"], np.int32).reshape((-1, 1, 2))
                    cv2.polylines(clone, [pts], isClosed=True, color=(0, 0, 255), thickness=2)
                    # Display zone name at the polygon's center
                    center_x = sum(p[0] for p in zone_data["points"]) // len(zone_data["points"])
                    center_y = sum(p[1] for p in zone_data["points"]) // len(zone_data["points"])
                    cv2.putText(clone, zone_name, (center_x, center_y), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # Display status information
        status_text = f"Stream ID: {stream_id} | Points: {len(current_points)}"
        cv2.putText(clone, status_text, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        
        cv2.imshow(window_name, clone)
        key = cv2.waitKey(10) & 0xFF  # Increased delay for better key detection
        
        # Debug: print the key code if a key was pressed
        if key != 255:
            print("Key pressed:", key)
        
        if key == ord('n'):
            # Finalize the current zone if there are at least 3 points
            if len(current_points) < 3:
                print("At least 3 points are required to finalize a zone.")
                continue
            zone_name = input("Enter zone name: ").strip()
            if zone_name:
                if stream_id not in zones:
                    zones[stream_id] = {}
                zones[stream_id][zone_name] = {"points": current_points.copy()}
                print(f"Zone '{zone_name}' saved with {len(current_points)} points.")
                # Briefly show the closed polygon
                pts = np.array(current_points, np.int32).reshape((-1, 1, 2))
                cv2.polylines(clone, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
                cv2.imshow(window_name, clone)
                cv2.waitKey(500)
            else:
                print("Zone name not provided. Zone discarded.")
            current_points = []
        
        elif key == ord('r'):
            print("Resetting current points.")
            current_points = []
        
        elif key == ord('i'):
            new_id = input("Enter new stream ID: ").strip()
            if new_id:
                stream_id = new_id
                with open("rtsp_config.json", "w") as f:
                    json.dump({"stream_id": stream_id}, f)
                print(f"Stream ID changed to '{stream_id}'")
                try:
                    cv2.setWindowTitle(window_name, f"RTSP Zone Creator - Stream: {stream_id}")
                except Exception as e:
                    print("cv2.setWindowTitle error:", e)
        
        elif key == ord('s'):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"screenshot_{stream_id}_{timestamp}.jpg"
            cv2.imwrite(filename, clone)
            print(f"Screenshot saved as {filename}")
        
        elif key == ord('l') and not is_rtsp:
            # Only allow local image reloading when not in streaming mode
            image_path = select_image_file()
            if image_path and os.path.exists(image_path):
                frame = cv2.imread(image_path)
                if frame is not None and frame.size > 0:
                    print(f"Loaded image from: {image_path}")
                else:
                    print("Error loading the selected image.")
            else:
                print("No valid image file selected.")
        
        elif key == ord('q'):
            print("Quitting and saving zones...")
            break
    
    cv2.destroyAllWindows()
    if is_rtsp and cap is not None:
        cap.release()
    # Debug print to check final zones before saving
    print("Final zones dictionary:", zones)
    save_zones(output_file)

if __name__ == "__main__":
    try:
        # Replace with your actual RTSP URL if needed
        rtsp_url = "rtsp://xlens:xLens000@182.156.142.54:554/Streaming/channels/501"
        create_zones(rtsp_url, is_rtsp=True)
    except KeyboardInterrupt:
        print("\nProgram interrupted by user.")
    except Exception as e:
        print(f"Unexpected error: {str(e)}")
    finally:
        save_zones("zones.json")

