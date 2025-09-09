import cv2
import numpy as np
import os

def detect_traffic_light_color(image, rect):
    # Extract rectangle dimensions
    x, y, w, h = rect
    
    # Check if ROI is valid
    height, width = image.shape[:2]
    if x + w > width or y + h > height or x < 0 or y < 0:
        print(f"Warning: ROI {rect} is out of bounds for image size {width}x{height}")
        return image, None
    
    # Extract region of interest (ROI)
    roi = image[y:y+h, x:x+w]
    
    # Convert ROI to HSV color space
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Define HSV range for red color
    red_lower = np.array([0, 120, 70])
    red_upper = np.array([10, 255, 255])
    
    # Define HSV range for yellow color
    yellow_lower = np.array([20, 100, 100])
    yellow_upper = np.array([30, 255, 255])

    # Create binary masks for detecting red and yellow in the ROI
    red_mask = cv2.inRange(hsv, red_lower, red_upper)
    yellow_mask = cv2.inRange(hsv, yellow_lower, yellow_upper)
    
    # Font details for overlaying text on the image
    font = cv2.FONT_HERSHEY_TRIPLEX
    font_scale = 1
    font_thickness = 2
    
    # Check which color is present based on the masks
    if cv2.countNonZero(red_mask) > 0:
        text_color = (0, 0, 255)
        message = "Detected Signal Status: Stop"
        color = 'red'
    elif cv2.countNonZero(yellow_mask) > 0:
        text_color = (0, 255, 255)
        message = "Detected Signal Status: Caution"
        color = 'yellow'
    else:
        text_color = (0, 255, 0)
        message = "Detected Signal Status: Go"
        color = 'green'
    
    # Overlay the detected traffic light status on the main image
    cv2.putText(image, message, (15, 70), font, font_scale+0.5, text_color,
                font_thickness+1, cv2.LINE_AA)
    cv2.putText(image, 34*'-', (10, 115), font, font_scale,
                (255, 255, 255), font_thickness, cv2.LINE_AA)
    
    # Draw a rectangle around the ROI for debugging
    cv2.rectangle(image, (x, y), (x + w, y + h), (255, 0, 0), 2)
    
    return image, color

if __name__ == "__main__":
    # Video path (update this to your video file location)
    video_path = "../data/raw_videos/traffic_video.mp4"
    
    # Check if video file exists
    if not os.path.exists(video_path):
        print(f"Error: Video file '{video_path}' not found. Please update the path.")
        exit()
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file '{video_path}'.")
        exit()
    
    # Get video dimensions
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video dimensions: {width}x{height}")
    
    # Define ROI (adjust based on your video)
    rect = (1760, 40, 100, 250)  # x, y, w, h
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of video or failed to read frame.")
            break
        
        # Resize frame for display (e.g., scale to 50% of original size)
        scale_percent = 50  # Adjust as needed
        new_width = int(width * scale_percent / 100)
        new_height = int(height * scale_percent / 100)
        resized_frame = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)
        
        # Adjust ROI for resized frame
        resized_rect = (
            int(rect[0] * scale_percent / 100),
            int(rect[1] * scale_percent / 100),
            int(rect[2] * scale_percent / 100),
            int(rect[3] * scale_percent / 100)
        )
        
        # Detect traffic light color
        annotated_frame, color = detect_traffic_light_color(resized_frame, resized_rect)
        print(f"Detected Color: {color}")
        
        # Optional: Display only the ROI for "zoomed-in" effect
        # x, y, w, h = resized_rect
        # roi_display = resized_frame[y:y+h, x:x+w]
        # cv2.imshow("ROI Only", roi_display)
        
        # Display the annotated frame
        cv2.imshow("Traffic Light Detection", annotated_frame)
        
        # Save frame for debugging (optional)
        #cv2.imwrite(f"output_frame_{int(cap.get(cv2.CAP_PROP_POS_FRAMES))}.jpg", annotated_frame)
        
        # Exit on 'q' key
        if cv2.waitKey(30) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()