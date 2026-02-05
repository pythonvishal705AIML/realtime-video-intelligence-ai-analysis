import cv2
import numpy as np

def adjust_roi(rtsp_url, default_roi=None, target_resolution=(640, 480)):
    """Adjust ROI line interactively on the RTSP feed and scale to target resolution."""
    cap = cv2.VideoCapture(rtsp_url)
    if not cap.isOpened():
        print("Error: Unable to open RTSP stream.")
        return

    ret, frame = cap.read()
    if not ret:
        print("Error: Unable to read frame from RTSP stream.")
        cap.release()
        return

    window_name = "Adjust ROI Line"
    cv2.namedWindow(window_name)
    point_radius = 8  # Radius of draggable points
    dragging = False
    selected_point = None

    # Default ROI line
    height, width = frame.shape[:2]
    print(f"Frame Resolution: {width}x{height}")  # Debugging resolution
    if default_roi is None:
        roi_line = [(100, height // 2), (width - 100, height // 2)]  # Initial default line
    else:
        roi_line = default_roi

    def mouse_callback(event, x, y, flags, param):
        nonlocal dragging, selected_point, roi_line
        if event == cv2.EVENT_LBUTTONDOWN:
            # Check if click is near a draggable point
            for i, point in enumerate(roi_line):
                if np.linalg.norm([x - point[0], y - point[1]]) < point_radius:
                    dragging = True
                    selected_point = i
                    break
        elif event == cv2.EVENT_MOUSEMOVE and dragging:
            # Drag the selected point
            roi_line[selected_point] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            # Stop dragging
            dragging = False
            selected_point = None

    cv2.setMouseCallback(window_name, mouse_callback)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Unable to read frame from RTSP stream.")
            break

        # Clone the frame for drawing
        temp_frame = frame.copy()

        # Draw ROI line
        cv2.line(temp_frame, roi_line[0], roi_line[1], (0, 255, 0), 2)
        for point in roi_line:
            cv2.circle(temp_frame, point, point_radius, (0, 0, 255), -1)

        # Display the ROI line coordinates on the frame
        cv2.putText(temp_frame, f"Point 1: {roi_line[0]}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(temp_frame, f"Point 2: {roi_line[1]}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Show the frame
        cv2.imshow(window_name, temp_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('s'):  # Save and exit
            print("Adjusted ROI line:", roi_line)
            break
        elif key == ord('q'):  # Quit without saving
            print("No changes made.")
            break

    cap.release()
    cv2.destroyAllWindows()

    # Scale ROI line to the target resolution
    scale_x = target_resolution[0] / width
    scale_y = target_resolution[1] / height

    scaled_roi_line = [
        (int(roi_line[0][0] * scale_x), int(roi_line[0][1] * scale_y)),
        (int(roi_line[1][0] * scale_x), int(roi_line[1][1] * scale_y))
    ]

    # Print the ROI in the required format for the main script
    print(f"FINAL ROI LINE (scaled to {target_resolution[0]}x{target_resolution[1]}) = {scaled_roi_line}")

# Example usage
if __name__ == "__main__":
    # Replace with your RTSP stream URL
    rtsp_url = "rtsp://xlens:xLens000@182.156.142.54:554/Streaming/channels/1001"
    adjust_roi(rtsp_url)
