import cv2
from ultralytics import YOLO

class VehicleLocalizer:
    def __init__(self, model_path='runs/detect/vehicle_localizer/weights/best.pt', 
                 conf_threshold=0.6, required_frames=3, blur_threshold=50):
        """
        Initializes the Tier 2 Vehicle Localizer.
        This tier confirms detections from L1, filters them temporally, and ensures sharpness.
        """
        print(f"[L2 Boot] Initializing YOLO Vehicle Localizer...")
        try:
            # Try loading custom weights if they exist
            self.model = YOLO(model_path)
        except Exception:
            print(f"[L2 Boot] Custom weights not found at {model_path}. Falling back to default yolov8n.pt")
            self.model = YOLO('yolov8n.pt')
            
        self.conf_threshold = conf_threshold
        self.required_frames = required_frames
        self.blur_threshold = blur_threshold
        self.frames_with_vehicle = 0
        
    def _get_sharpness_score(self, crop):
        """
        Calculates the Laplacian Variance of the image.
        Higher score = Sharper image.
        """
        if crop is None or crop.size == 0:
            return 0
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        # The variance of the Laplacian is a standard measure for focus
        return cv2.Laplacian(gray, cv2.CV_64F).var()

    def update(self, frame):
        """
        Runs YOLO inference on the frame, updates temporal state, and extracts sharp crops.
        
        Returns:
            is_confirmed (bool): True if vehicle is detected stably AND at least one sharp frame is found.
            boxes (list): The raw YOLO bounding boxes for visualization.
            crops (list): List of sharp vehicle images ready for L3.
        """
        # Run inference
        results = self.model(frame, conf=self.conf_threshold, verbose=False)
        boxes = results[0].boxes
        
        sharp_crops = []
        
        if len(boxes) > 0:
            self.frames_with_vehicle += 1
            
            # Extract and check sharpness for each detected vehicle
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                # Ensure coordinates are within frame boundaries
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
                
                crop = frame[y1:y2, x1:x2]
                score = self._get_sharpness_score(crop)
                
                if score >= self.blur_threshold:
                    sharp_crops.append(crop)
            
            # Confirmed only if we have stability (3 frames) AND quality (at least one sharp frame)
            is_confirmed = (self.frames_with_vehicle >= self.required_frames) and (len(sharp_crops) > 0)
            
            return is_confirmed, boxes, sharp_crops
        else:
            # Reset counter if detection is lost
            self.frames_with_vehicle = 0
            return False, [], []
