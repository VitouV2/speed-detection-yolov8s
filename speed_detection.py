import cv2
import pandas as pd
from ultralytics import YOLO
import time
import math
import numpy as np


class Tracker:
    """
    A simple Euclidean distance-based object tracker. 
    It assigns unique IDs to detected objects across consecutive frames 
    by finding the closest center point match.
    """
    def __init__(self):
        # Stores the center positions of objects: {object_id: [cx, cy]}
        self.center_points = {}
        # Counts the next available unique ID
        self.id_count = 0

    def update(self, objects_rect):
        """
        Updates the tracker with new bounding box locations.
        
        Args:
            objects_rect (list): A list of bounding boxes, 
                                 e.g., [[x1, y1, x2, y2], [x1, y1, x2, y2], ...]
                                 
        Returns:
            list: A list of bounding boxes with their assigned ID, 
                  e.g., [[x1, y1, x2, y2, id], ...]
        """
        
        objects_center_points = []
        for rect in objects_rect:
            x1, y1, x2, y2 = rect
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            objects_center_points.append([cx, cy, x1, y1, x2, y2])

        bbox_id = []

        # If this is the first frame, assign new IDs to all objects
        if not self.center_points:
            for pt in objects_center_points:
                self.center_points[self.id_count] = pt[0:2]
                bbox_id.append(pt[2:] + [self.id_count])
                self.id_count += 1
        else:
            # Match objects to existing IDs
            matched_ids = []
            matching_threshold = 50 # Distance threshold for matching

            for pt in objects_center_points:
                cx, cy = pt[0:2]
                
                min_distance = float('inf')
                best_match_id = -1
                
                # Find the closest existing object ID
                for id, old_point in self.center_points.items():
                    # Calculate Euclidean distance
                    dist = math.hypot(cx - old_point[0], cy - old_point[1])
                    
                    if dist < min_distance:
                        min_distance = dist
                        best_match_id = id

                if min_distance < matching_threshold:
                    # Match found, update the center point and add to results
                    self.center_points[best_match_id] = [cx, cy]
                    bbox_id.append(pt[2:] + [best_match_id])
                    matched_ids.append(best_match_id)
                else:
                    # New object, assign a new ID
                    self.center_points[self.id_count] = [cx, cy]
                    bbox_id.append(pt[2:] + [self.id_count])
                    matched_ids.append(self.id_count)
                    self.id_count += 1

            # Remove lost IDs (clean up for objects that left the frame)
            # Only keep center points for IDs that were matched in the current frame
            self.center_points = {id: pt for id, pt in self.center_points.items() if id in matched_ids}

        return bbox_id

# --- 2. Model, Class List, and Initializations ---

# Load YOLOv8 model
model = YOLO('yolov8s.pt') # Ensure 'yolov8s.pt' is downloaded or available

# COCO class list for object detection
class_list = ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 
              'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 
              'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 
              'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 
              'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 
              'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 
              'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 
              'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 
              'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 
              'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush']

# Initialize the tracker and counters
tracker = Tracker()
count = 0

# Dictionaries to store the time when a vehicle crosses a line
down = {}    # Start time for vehicles moving Downside (Red -> Blue)
up = {}      # Start time for vehicles moving Upside (Blue -> Red)

# Lists to store the unique IDs of vehicles counted
counter_up = []
counter_down = []

# Constants for speed calculation
distance = 10  # Assumed distance in meters between the two lines (Adjust this based on video calibration)
offset = 6     # Offset for line crossing detection

# Line Coordinates (Adjust these based on your video frame size 1020x500)
red_line_y = 198
blue_line_y = 268 

# Video setup
cap = cv2.VideoCapture('highway.mp4') # Ensure 'highway.mp4' is available in the same directory

# Get video properties for output
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Define the output writer (optional, to save the processed video)
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('speed_estimated_output.mp4', fourcc, fps, (1020, 500))

# --- 3. Main Processing Loop ---

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    count += 1
    
    # Resize frame to a fixed size for consistent processing
    frame = cv2.resize(frame, (1020, 500))
    
    # Run YOLO detection
    results = model.predict(frame, verbose=False)
    
    # Extract bounding box data
    a = results[0].boxes.data
    a = a.detach().cpu().numpy()
    
    # Convert to DataFrame for easier manipulation
    px = pd.DataFrame(a).astype("float")
    
    list_of_detections = []
    
    # Filter detections to only include 'car'
    for index, row in px.iterrows():
        x1 = int(row[0])
        y1 = int(row[1])
        x2 = int(row[2])
        y2 = int(row[3])
        d = int(row[5])
        c = class_list[d]
        
        if 'car' in c or 'truck' in c or 'bus' in c:
            list_of_detections.append([x1, y1, x2, y2])
            
    # Update tracker with current detections
    bbox_id = tracker.update(list_of_detections)
    
    # Process each tracked object
    for bbox in bbox_id:
        x3, y3, x4, y4, id = bbox
        cx = int(x3 + x4) // 2
        cy = int(y3 + y4) // 2

        # Draw bounding box and ID
        cv2.rectangle(frame, (x3, y3), (x4, y4), (0, 255, 0), 2)
        cv2.putText(frame, str(id), (x3, y3), cv2.FONT_HERSHEY_COMPLEX, 0.6, (255, 255, 255), 1)
        cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1) # Draw center point
        
        # --- Speed Calculation Logic ---

        # 1. Vehicle moving Downside (Red Line -> Blue Line)
        if red_line_y < (cy + offset) and red_line_y > (cy - offset):
            # Vehicle crosses Red Line (Start point for Downside)
            if id not in up: # Avoid conflict if vehicle is moving up
                 down[id] = time.time()
        
        if blue_line_y < (cy + offset) and blue_line_y > (cy - offset):
            # Vehicle crosses Blue Line (End point for Downside)
            if id in down:
                time_at_blue = time.time()
                elapsed_time = time_at_blue - down[id]
                
                # Check for valid time to prevent division by zero or errors
                if elapsed_time > 0:
                    a_speed_ms = distance / elapsed_time
                    a_speed_kh = a_speed_ms * 3.6  # Convert m/s to km/h
                    
                    # Display Speed
                    cv2.putText(frame, str(int(a_speed_kh)) + 'Km/h', (x4, y4 + 15), 
                                cv2.FONT_HERSHEY_COMPLEX, 0.6, (255, 255, 255), 1)
                    
                # Count and remove ID after calculation
                if id not in counter_down:
                    counter_down.append(id)
                down.pop(id, None)


        # 2. Vehicle moving Upside (Blue Line -> Red Line)
        if blue_line_y < (cy + offset) and blue_line_y > (cy - offset):
            # Vehicle crosses Blue Line (Start point for Upside)
            if id not in down: # Avoid conflict if vehicle is moving down
                 up[id] = time.time()
                 
        if red_line_y < (cy + offset) and red_line_y > (cy - offset):
            # Vehicle crosses Red Line (End point for Upside)
            if id in up:
                time_at_red = time.time()
                elapsed_time = time_at_red - up[id]
                
                # Check for valid time to prevent division by zero or errors
                if elapsed_time > 0:
                    a_speed_ms = distance / elapsed_time
                    a_speed_kh = a_speed_ms * 3.6  # Convert m/s to km/h

                    # Display Speed
                    cv2.putText(frame, str(int(a_speed_kh)) + 'Km/h', (x4, y4 + 15), 
                                cv2.FONT_HERSHEY_COMPLEX, 0.6, (255, 255, 255), 1)
                
                # Count and remove ID after calculation
                if id not in counter_up:
                    counter_up.append(id)
                up.pop(id, None)

    # --- Draw Lines and Counters ---
    
    text_color = (255, 255, 255) # white
    red_color = (0, 0, 255)      # Red
    blue_color = (255, 0, 0)     # Blue

    # Red Line (Start Downside, End Upside)
    cv2.line(frame, (172, red_line_y), (774, red_line_y), red_color, 3) 
    cv2.putText(frame, 'RED LINE', (172, red_line_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1, cv2.LINE_AA)
    
    # Blue Line (End Downside, Start Upside)
    cv2.line(frame, (8, blue_line_y), (927, blue_line_y), blue_color, 3) 
    cv2.putText(frame, 'BLUE LINE', (8, blue_line_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1, cv2.LINE_AA) 

    # Display Counters
    cv2.putText(frame, 'Going Down - ' + str(len(counter_down)), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1, cv2.LINE_AA)
    cv2.putText(frame, 'Going Up - ' + str(len(counter_up)), (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1, cv2.LINE_AA)

    # Save and show frame
    out.write(frame)
    cv2.imshow("frames", frame)
    
    # Exit loop on 'Esc' key press
    if cv2.waitKey(1) & 0xFF == 27:
        break

# --- 4. Cleanup ---
cap.release()
out.release()
cv2.destroyAllWindows()