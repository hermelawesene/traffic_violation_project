import cv2
import numpy as np
from collections import deque
import os
import requests
import pytesseract
from PIL import Image
import re

# Configure Tesseract executable path for Windows
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# Download the Haar Cascade file
url = "https://raw.githubusercontent.com/FarzadNekouee/Traffic-Violation-Detection/master/haarcascade_russian_plate_number.xml"
response = requests.get(url)
with open('haarcascade_russian_plate_number.xml', 'wb') as file:
    file.write(response.content)

# Load the Haar Cascade classifier
license_plate_cascade = cv2.CascadeClassifier('haarcascade_russian_plate_number.xml')

def apply_nms(boxes, scores, iou_threshold=0.3):
    """Apply Non-Maximum Suppression to filter overlapping bounding boxes."""
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0, xx2 - xx1 + 1)
        h = np.maximum(0, yy2 - yy1 + 1)
        iou = w * h / (areas[i] + areas[order[1:]] - w * h)
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    return keep

def detect_traffic_light_color(image, rect):
    x, y, w, h = rect
    height, width = image.shape[:2]
    if x + w > width or y + h > height or x < 0 or y < 0:
        print(f"Warning: ROI {rect} is out of bounds for image size {width}x{height}")
        return image, None
    roi = image[y:y+h, x:x+w]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    red_lower = np.array([0, 120, 70])
    red_upper = np.array([10, 255, 255])
    yellow_lower = np.array([20, 100, 100])
    yellow_upper = np.array([30, 255, 255])
    red_mask = cv2.inRange(hsv, red_lower, red_upper)
    yellow_mask = cv2.inRange(hsv, yellow_lower, yellow_upper)
    font = cv2.FONT_HERSHEY_TRIPLEX
    font_scale = 1
    font_thickness = 2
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
    cv2.putText(image, message, (15, 70), font, font_scale+0.5, text_color,
                font_thickness+1, cv2.LINE_AA)
    cv2.putText(image, 34*'-', (10, 115), font, font_scale,
                (255, 255, 255), font_thickness, cv2.LINE_AA)
    cv2.rectangle(image, (x, y), (x + w, y + h), (255, 0, 0), 2)
    return image, color

class LineDetector:
    def __init__(self, num_frames_avg=20):
        self.y_start_queue = deque(maxlen=num_frames_avg)
        self.y_end_queue = deque(maxlen=num_frames_avg)
        self.last_stable_y_start = None
        self.last_stable_y_end = None
    
    def detect_white_line(self, frame, color, 
                         slope1=0.03, intercept1=920, slope2=0.03, intercept2=770, slope3=-0.8, intercept3=2420):
        def get_color_code(color_name):
            color_codes = {'red': (0, 0, 255), 'green': (0, 255, 0), 'yellow': (0, 255, 255)}
            return color_codes.get(color_name.lower())
        
        frame_org = frame.copy()
        def line1(x): return slope1 * x + intercept1
        def line2(x): return slope2 * x + intercept2
        def line3(x): return slope3 * x + intercept3
        height, width, _ = frame.shape
        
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
        
        gray = cv2.cvtColor(mask3, cv2.COLOR_BGR2GRAY)
        blurred_gray = cv2.GaussianBlur(gray, (7, 7), 0)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        gray_clahe = clahe.apply(blurred_gray)
        edges = cv2.Canny(gray, 20, 80)
        
        #cv2.imwrite(f"edges_frame_{frame_count}.jpg", edges)
        #cv2.imwrite(f"mask3_frame_{frame_count}.jpg", mask3)
        
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=30, minLineLength=50, maxLineGap=20)
        
        x_start = 0
        x_end = width - 1
        if lines is not None:
            print(f"Frame {frame_count}: Detected {len(lines)} lines")
            for line in lines:
                x1, y1, x2, y2 = line[0]
                slope = (y2 - y1) / (x2 - x1 + np.finfo(float).eps)
                if abs(slope) < 0.5:
                    print(f"Line accepted: ({x1}, {y1}) to ({x2}, {y2}), slope={slope:.2f}")
                    intercept = y1 - slope * x1
                    y_start = int(slope * x_start + intercept)
                    y_end = int(slope * x_end + intercept)
                    self.y_start_queue.append(y_start)
                    self.y_end_queue.append(y_end)
        
        if self.y_start_queue and self.y_end_queue:
            avg_y_start = int(sum(self.y_start_queue) / len(self.y_start_queue))
            avg_y_end = int(sum(self.y_end_queue) / len(self.y_end_queue))
            self.last_stable_y_start = avg_y_start
            self.last_stable_y_end = avg_y_end
        else:
            print(f"Frame {frame_count}: No valid lines, using fallback")
            avg_y_start = self.last_stable_y_start if self.last_stable_y_start is not None else height // 2
            avg_y_end = self.last_stable_y_end if self.last_stable_y_end is not None else height // 2
        
        line_start_ratio = 0.32
        x_start_adj = x_start + int(line_start_ratio * (x_end - x_start))
        avg_y_start_adj = avg_y_start + int(line_start_ratio * (avg_y_end - avg_y_start))
        
        mask = np.zeros_like(frame)
        cv2.line(mask, (x_start_adj, avg_y_start_adj), (x_end, avg_y_end), (255, 255, 255), 4)
        
        color_code = get_color_code(color)
        if color_code == (0, 255, 0):
            channel_indices = [1]
        elif color_code == (0, 0, 255):
            channel_indices = [2]
        elif color_code == (0, 255, 255):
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
    if non_black_points is None:
        print(f"Frame {frame_count}: No non-black pixels in mask_line")
        return frame, []
    
    x, y, w, h = cv2.boundingRect(non_black_points)
    w = int(w * 0.7)
    cropped_gray = gray[y:y+h, x:x+w]
    
    license_plates = license_plate_cascade.detectMultiScale(cropped_gray, scaleFactor=1.07, minNeighbors=15, minSize=(20, 20))
    if len(license_plates) == 0:
        print(f"Frame {frame_count}: Detected 0 license plates")
        return frame, []
    
    boxes = np.array([(x_plate, y_plate, x_plate + w_plate, y_plate + h_plate) 
                      for x_plate, y_plate, w_plate, h_plate in license_plates])
    scores = np.ones(len(license_plates))
    keep = apply_nms(boxes, scores)
    
    license_plate_data = []
    for i in keep:
        x_plate, y_plate, w_plate, h_plate = license_plates[i]
        cv2.rectangle(frame, (x_plate + x, y_plate + y), (x_plate + x + w_plate, y_plate + y + h_plate), (0, 255, 0), 3)
        license_plate_image = cropped_gray[y_plate:y_plate+h_plate, x_plate:x_plate+w_plate]
        license_plate_data.append((license_plate_image, x_plate + x, y_plate + y))
    
    print(f"Frame {frame_count}: Detected {len(license_plates)} plates, kept {len(keep)} after NMS")
    return frame, license_plate_data

def apply_ocr_to_image(license_plate_image):    
    try:
        _, img = cv2.threshold(license_plate_image, 120, 255, cv2.THRESH_BINARY)
        pil_img = Image.fromarray(img)
        full_text = pytesseract.image_to_string(pil_img, config='--psm 6')
        sanitized_text = re.sub(r'[^a-zA-Z0-9]', '', full_text.strip())
        return sanitized_text if sanitized_text else None
    except Exception as e:
        print(f"OCR Error: {e}")
        return None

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
    return frame

if __name__ == "__main__":
    video_path = "../data/raw_videos/traffic_video.mp4"
    if not os.path.exists(video_path):
        print(f"Error: Video file '{video_path}' not found. Please update the path.")
        exit()
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file '{video_path}'.")
        exit()
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video dimensions: {width}x{height}")
    
    rect = (1760, 40, 100, 250)
    detector = LineDetector()
    seen_plates = set()
    penalized_texts = []
    
    global frame_count
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of video or failed to read frame.")
            break
        
        scale_percent = 50
        new_width = int(width * scale_percent / 100)
        new_height = int(height * scale_percent / 100)
        resized_frame = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)
        
        resized_rect = (
            int(rect[0] * scale_percent / 100),
            int(rect[1] * scale_percent / 100),
            int(rect[2] * scale_percent / 100),
            int(rect[3] * scale_percent / 100)
        )
        
        annotated_frame, color = detect_traffic_light_color(resized_frame, resized_rect)
        if color is None:
            print("Skipping frame due to invalid ROI.")
            frame_count += 1
            continue
        
        annotated_frame, mask_line = detector.detect_white_line(
            annotated_frame, color,
            slope1=0.03, intercept1=920 * scale_percent / 100,
            slope2=0.03, intercept2=770 * scale_percent / 100,
            slope3=-0.8, intercept3=2420 * scale_percent / 100
        )
        
        if color == 'red':
            annotated_frame, license_plate_data = extract_license_plate(annotated_frame, mask_line)
            for i, (plate_image, x_plate, y_plate) in enumerate(license_plate_data):
                text = apply_ocr_to_image(plate_image)
                if text and text not in seen_plates:
                    print(f"Frame {frame_count}: License Plate {i}: {text} (New)")
                    seen_plates.add(text)
                    penalized_texts.append(text)
                    filename = f"license_plate_{text}.jpg"
                    #cv2.imwrite(filename, plate_image)
                    cv2.putText(annotated_frame, text, (x_plate, y_plate - 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                elif text:
                    print(f"Frame {frame_count}: License Plate {i}: {text} (Duplicate, not saved)")
                else:
                    print(f"Frame {frame_count}: License Plate {i}: OCR failed or no text detected")
                    #cv2.imwrite(f"license_plate_failed_{frame_count}_{i}.jpg", plate_image)
        
        annotated_frame = draw_penalized_text(annotated_frame)
        
        print(f"Frame {frame_count}: Detected Color: {color}, License Plates: {len(license_plate_data) if color == 'red' else 0}, Penalized Plates: {len(penalized_texts)}")
        
        cv2.imshow("License Plate Detection", annotated_frame)
        cv2.imshow("Mask Line", mask_line)
        
        #cv2.imwrite(f"output_frame_{frame_count}.jpg", annotated_frame)
        #cv2.imwrite(f"mask_frame_{frame_count}.jpg", mask_line)
        
        frame_count += 1
        
        if cv2.waitKey(30) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()