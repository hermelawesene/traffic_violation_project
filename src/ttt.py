import warnings
warnings.filterwarnings('ignore')
import numpy as np
import matplotlib.pyplot as plt
import cv2
import os
import requests
import pytesseract
import re
from PIL import Image
from collections import deque

# Configure Tesseract executable path for Windows
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# Download the trained Haar Cascade from the GitHub repository
url = "https://raw.githubusercontent.com/FarzadNekouee/Traffic-Violation-Detection/master/haarcascade_russian_plate_number.xml"
response = requests.get(url)
with open('haarcascade_russian_plate_number.xml', 'wb') as file:
    file.write(response.content)

# Load the trained Haar Cascade
license_plate_cascade = cv2.CascadeClassifier('haarcascade_russian_plate_number.xml')

# Create a list to store unique penalized license plate texts
penalized_texts = []

# File to store violation data
VIOLATION_FILE = 'traffic_violations.txt'

def initialize_violation_file():
    """Initialize the violation file if it doesn't exist."""
    if not os.path.exists(VIOLATION_FILE):
        with open(VIOLATION_FILE, 'w') as f:
            f.write("Plate Number, Violation Count\n")

def update_violation_file(plate_number):
    """Update the violation file with a new license plate or increment its count."""
    # Read existing violations
    violations = {}
    if os.path.exists(VIOLATION_FILE):
        with open(VIOLATION_FILE, 'r') as f:
            lines = f.readlines()[1:]  # Skip header
            for line in lines:
                plate, count = line.strip().split(',')
                violations[plate] = int(count)
    
    # Update or add the plate number
    if plate_number in violations:
        violations[plate_number] += 1
    else:
        violations[plate_number] = 1
    
    # Write back to file
    with open(VIOLATION_FILE, 'w') as f:
        f.write("Plate Number, Violation Count\n")
        for plate, count in violations.items():
            f.write(f"{plate},{count}\n")

def print_all_violations():
    """Print all recorded violations from the file."""
    if os.path.exists(VIOLATION_FILE):
        print("\n" + "-"*66 + "\nAll Registered Traffic Violations in the File:\n")
        with open(VIOLATION_FILE, 'r') as f:
            lines = f.readlines()[1:]  # Skip header
            for line in lines:
                plate, count = line.strip().split(',')
                print(f"Plate Number: {plate}, Violations: {count}")
    else:
        print("No violations recorded yet.")

def clear_violation_file():
    """Clear all records from the violation file."""
    if os.path.exists(VIOLATION_FILE):
        with open(VIOLATION_FILE, 'w') as f:
            f.write("Plate Number, Violation Count\n")
        print("Violation file cleared successfully!")
    else:
        print("No violation file exists.")

def detect_traffic_light_color(image, rect):
    # Extract rectangle dimensions
    x, y, w, h = rect
    # Extract region of interest (ROI) from the image based on the rectangle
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
    cv2.putText(image, message, (15, 70), font, font_scale+0.5, text_color, font_thickness+1, cv2.LINE_AA)
    # Add a separator line
    cv2.putText(image, 34*'-', (10, 115), font, font_scale, (255,255,255), font_thickness, cv2.LINE_AA)
    
    # Return the modified image and detected color
    return image, color

class LineDetector:
    def __init__(self, num_frames_avg=10):
        # Initialize two deque queues to hold y-coordinate values across frames
        self.y_start_queue = deque(maxlen=num_frames_avg)
        self.y_end_queue = deque(maxlen=num_frames_avg)
    
    def detect_white_line(self, frame, color, 
                         slope1=0.03, intercept1=920, slope2=0.03, intercept2=770, slope3=-0.8, intercept3=2420):
        
        # Function to map color names to BGR values
        def get_color_code(color_name):
            color_codes = {
                'red': (0, 0, 255),
                'green': (0, 255, 0),
                'yellow': (0, 255, 255)
            }
            return color_codes.get(color_name.lower())

        frame_org = frame.copy()
        
        # Line equations for defining region of interest (ROI)
        def line1(x): return slope1 * x + intercept1
        def line2(x): return slope2 * x + intercept2
        def line3(x): return slope3 * x + intercept3

        height, width, _ = frame.shape
        
        # Create a mask to spotlight the line's desired area
        mask1 = frame.copy()
        for x in range(width):
            y_line = line1(x)
            mask1[int(y_line):, x] = 0

        mask2 = mask1.copy()
        for x in range(width):
            y_line = line2(x)
            mask2[:int(y_line), x] = 0

        mask3 = mask2.copy()
        for y in range(height):
            x_line = line3(y)
            mask3[y, :int(x_line)] = 0

        # Convert the mask to grayscale
        gray = cv2.cvtColor(mask3, cv2.COLOR_BGR2GRAY)

        # Apply a Gaussian filter to the ROI
        blurred_gray = cv2.GaussianBlur(gray, (7, 7), 0)

        # Apply CLAHE to equalize the histogram
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        gray_clahe = clahe.apply(blurred_gray)

        # Perform edge detection
        edges = cv2.Canny(gray, 30, 100)

        # Perform a dilation and erosion to close gaps in between object edges
        dilated_edges = cv2.dilate(edges, None, iterations=1)
        edges = cv2.erode(dilated_edges, None, iterations=1)

        # Perform Hough Line Transform
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, 100, minLineLength=160, maxLineGap=5)

        # Calculate x coordinates for the start and end of the line
        x_start = 0
        x_end = width - 1

        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                slope = (y2 - y1) / (x2 - x1 + np.finfo(float).eps)
                intercept = y1 - slope * x1
                y_start = int(slope * x_start + intercept)
                y_end = int(slope * x_end + intercept)
                self.y_start_queue.append(y_start)
                self.y_end_queue.append(y_end)

        avg_y_start = int(sum(self.y_start_queue) / len(self.y_start_queue)) if self.y_start_queue else 0
        avg_y_end = int(sum(self.y_end_queue) / len(self.y_end_queue)) if self.y_end_queue else 0

        line_start_ratio = 0.32
        x_start_adj = x_start + int(line_start_ratio * (x_end - x_start))
        avg_y_start_adj = avg_y_start + int(line_start_ratio * (avg_y_end - avg_y_start))

        mask = np.zeros_like(frame)
        cv2.line(mask, (x_start_adj, avg_y_start_adj), (x_end, avg_y_end), (255, 255, 255), 4)

        color_code = get_color_code(color)
        if color_code == (0, 255, 0):  # Green
            channel_indices = [1]
        elif color_code == (0, 0, 255):  # Red
            channel_indices = [2]
        elif color_code == (0, 255, 255):  # Yellow
            channel_indices = [1, 2]
        else:
            raise ValueError('Unsupported color')

        for channel_index in channel_indices:
            frame[mask[:,:,channel_index] == 255, channel_index] = 255

        slope_avg = (avg_y_end - avg_y_start) / (x_end - x_start + np.finfo(float).eps)
        intercept_avg = avg_y_start - slope_avg * x_start
        mask_line = np.copy(frame_org)
        for x in range(width):
            y_line = slope_avg * x + intercept_avg - 35
            mask_line[:int(y_line), x] = 0

        return frame, mask_line

def extract_license_plate(frame, mask_line):    
    gray = cv2.cvtColor(mask_line, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    gray = clahe.apply(gray)
    kernel = np.ones((2, 2), np.uint8)
    gray = cv2.erode(gray, kernel, iterations=1)

    non_black_points = cv2.findNonZero(gray)
    x, y, w, h = cv2.boundingRect(non_black_points)
    w = int(w * 0.7)
    cropped_gray = gray[y:y+h, x:x+w]

    license_plates = license_plate_cascade.detectMultiScale(cropped_gray, scaleFactor=1.07, minNeighbors=15, minSize=(20, 20))
    license_plate_images = []

    for (x_plate, y_plate, w_plate, h_plate) in license_plates:
        cv2.rectangle(frame, (x_plate + x, y_plate + y), (x_plate + x + w_plate, y_plate + y + h_plate), (0, 255, 0), 3)
        license_plate_image = cropped_gray[y_plate:y_plate+h_plate, x_plate:x_plate+w_plate]
        license_plate_images.append(license_plate_image)

    return frame, license_plate_images

def apply_ocr_to_image(license_plate_image):    
    _, img = cv2.threshold(license_plate_image, 120, 255, cv2.THRESH_BINARY)
    pil_img = Image.fromarray(img)
    full_text = pytesseract.image_to_string(pil_img, config='--psm 6')
    return full_text.strip()

def draw_penalized_text(frame):
    font = cv2.FONT_HERSHEY_TRIPLEX
    font_scale = 1  
    font_thickness = 2
    color = (255, 255, 255)
    y_pos = 180
    cv2.putText(frame, 'Fined license plates:', (25, y_pos), font, font_scale, color, font_thickness)
    y_pos += 80
    for text in penalized_texts:
        cv2.putText(frame, '->  '+text, (40, y_pos), font, font_scale, color, font_thickness)
        y_pos += 60

def main():
    # Initialize the violation file
    initialize_violation_file()
    
    # Clear the violation file from the previous run (comment out if desired)
    clear_violation_file()

    # Open the video file (update the path to your local video file)
    vid = cv2.VideoCapture('../data/raw_videos/traffic_video.mp4')
    
    # Create detector object
    detector = LineDetector()

    # Loop through each frame in the video
    while True:
        ret, frame = vid.read()
        if not ret:
            break
        
        # Set display window size
        cv2.namedWindow('frame', cv2.WINDOW_NORMAL)
        width = int(vid.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(vid.get(cv2.CAP_PROP_FRAME_HEIGHT))
        display_width = 960  # Adjust as needed
        display_height = int(height * display_width / width)  # Maintain aspect ratio
        cv2.resizeWindow('frame', display_width, display_height)

        rect = (1700, 40, 100, 250)
        frame, color = detect_traffic_light_color(frame, rect)
        frame, mask_line = detector.detect_white_line(frame, color)
        
        if color == 'red':
            frame, license_plate_images = extract_license_plate(frame, mask_line)
            for license_plate_image in license_plate_images:
                text = apply_ocr_to_image(license_plate_image)
                if text and re.match("^[A-Z]{2}\s[0-9]{3,4}$", text) and text not in penalized_texts:
                    penalized_texts.append(text)
                    print(f"\nFined license plate: {text}")
                    plt.figure()
                    plt.imshow(license_plate_image, cmap='gray')
                    plt.axis('off')
                    plt.show()
                    update_violation_file(text)
        
        if penalized_texts:
            draw_penalized_text(frame)

        cv2.imshow('frame', frame)
        if cv2.waitKey(1) == 27:  # ESC key to exit
            break

    vid.release()
    cv2.destroyAllWindows()
    print_all_violations()

if __name__ == "__main__":
    main()