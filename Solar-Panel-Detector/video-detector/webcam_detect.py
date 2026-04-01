import cv2
import argparse
import os
from ultralytics import YOLO
import numpy as np
import random


def get_args():
    parser = argparse.ArgumentParser("Solar Panel Detection - Webcam Mode")
    parser.add_argument("-c", "--confidence", help="Confidence threshold (0-1, default 0.45)",
                        required=False, default=0.45, type=float)
    parser.add_argument("--camera", help="Camera index (default 0)",
                        required=False, default=0, type=int)
    parser.add_argument("--model", help="Path to model weights (default: ./detector.pt)",
                        required=False, default='./detector.pt')
    args = parser.parse_args()
    return args


class SolarPanelWebcamDetector:
    def __init__(self, model_path, confidence=0.45):
        """
        Initialize the webcam detector with a YOLO model.
        
        Args:
            model_path (str): Path to the trained YOLO model
            confidence (float): Confidence threshold for detections
        """
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.panel_detected = False
        self.center_radius = 150  # Radius from center to detect panels (in pixels)
        
        self.negative_sentences = [
            "No solar panels detected yet",
            "No panels visible - time to install some!",
            "Clear skies, no panels",
            "Empty roof visible",
            "Ready for solar installation!"
        ]
        
        self.positive_sentences = [
            "Solar panels detected! ✓",
            "Panels found - charging up!",
            "Solar power detected!",
            "Green energy detected!",
            "Renewable energy in view!"
        ]
    
    def is_in_center(self, box_center, frame_center, threshold=150):
        """
        Check if a detection box center is within threshold distance from frame center.
        
        Args:
            box_center (tuple): (x, y) center of bounding box
            frame_center (tuple): (x, y) center of frame
            threshold (int): Maximum distance in pixels from center
            
        Returns:
            bool: True if detection is in center region
        """
        distance = np.sqrt((box_center[0] - frame_center[0])**2 + 
                          (box_center[1] - frame_center[1])**2)
        return distance <= threshold
    
    def detect_and_annotate(self, frame):
        """
        Run solar panel detection on a single frame and return annotated image with message.
        Only detections in center region are highlighted and counted.
        
        Args:
            frame (numpy.ndarray): Input frame from webcam
            
        Returns:
            Tuple of (annotated_frame, detection_message, panel_count)
        """
        # Run inference
        results = self.model(frame, conf=self.confidence, verbose=False)
        
        # Get frame dimensions
        h, w = frame.shape[:2]
        frame_center = (w // 2, h // 2)
        
        # Process results
        panel_count = 0
        annotated_frame = frame.copy()
        
        # Draw center point (crosshair)
        cv2.circle(annotated_frame, frame_center, 5, (255, 0, 0), 2)  # Blue circle at center
        cv2.line(annotated_frame, (frame_center[0] - 20, frame_center[1]), 
                 (frame_center[0] + 20, frame_center[1]), (255, 0, 0), 2)  # Horizontal line
        cv2.line(annotated_frame, (frame_center[0], frame_center[1] - 20), 
                 (frame_center[0], frame_center[1] + 20), (255, 0, 0), 2)  # Vertical line
        
        # Draw center detection zone (circle)
        cv2.circle(annotated_frame, frame_center, self.center_radius, (255, 200, 0), 1)
        
        for result in results:
            # Get bounding boxes
            boxes = result.boxes
            
            # Draw bounding boxes manually for better control
            for box in boxes:
                # Get coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = box.conf[0]
                
                # Calculate center of bounding box
                box_center = ((x1 + x2) // 2, (y1 + y2) // 2)
                
                # Check if box center is in center region
                if self.is_in_center(box_center, frame_center, self.center_radius):
                    panel_count += 1
                    
                    # Draw rectangle (green for center detections)
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    
                    # Draw confidence text
                    text = f"Panel: {conf:.2f}"
                    cv2.putText(annotated_frame, text, (x1, y1 - 5),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                else:
                    # Draw faint rectangle for out-of-center detections (red/darker)
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 100), 1)
        
        # Generate message based on detections
        if panel_count > 0:
            message = random.choice(self.positive_sentences)
        else:
            message = random.choice(self.negative_sentences)
        
        return annotated_frame, message, panel_count
    
    def run(self, camera_index=0):
        """
        Start real-time webcam detection.
        
        Args:
            camera_index (int): Index of camera to use (0 for default)
        """
        # Open webcam
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print(f"Error: Could not open camera {camera_index}")
            return
        
        print("Starting webcam detection... Press 'Q' to quit, 'S' to save frame")
        print(f"Model: {self.model.model_name}")
        print(f"Confidence threshold: {self.confidence}")
        
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print("Error reading frame")
                break
            
            frame_count += 1
            
            # Run detection
            annotated_frame, message, panel_count = self.detect_and_annotate(frame)
            
            # Add header info
            header = f"Frame: {frame_count} | Panels Detected: {panel_count} | Conf: {self.confidence}"
            cv2.putText(annotated_frame, header, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Add message at bottom
            text_size = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            text_x = (annotated_frame.shape[1] - text_size[0]) // 2
            text_y = annotated_frame.shape[0] - 20
            cv2.putText(annotated_frame, message, (text_x, text_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if panel_count > 0 else (0, 0, 255), 2)
            
            # Display frame
            cv2.imshow("Solar Panel Webcam Detection", annotated_frame)
            
            # Handle keypress
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == ord('Q'):
                print("Exiting...")
                break
            elif key == ord('s') or key == ord('S'):
                filename = f"solar_panel_capture_{frame_count}.jpg"
                cv2.imwrite(filename, annotated_frame)
                print(f"Frame saved as {filename}")
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        print(f"Total frames processed: {frame_count}")


def main():
    args = get_args()
    
    # Initialize detector
    detector = SolarPanelWebcamDetector(
        model_path=args.model,
        confidence=args.confidence
    )
    
    # Start webcam detection
    detector.run(camera_index=args.camera)


if __name__ == '__main__':
    main()
