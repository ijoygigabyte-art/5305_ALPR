import cv2
from ultralytics import YOLO

class PlateLocalizer:
    def __init__(self, model_path='runs/detect/l3_plate_localizer/weights/best.pt', conf_threshold=0.5):
        """
        Initializes the Tier 3 License Plate Localizer.
        This tier looks inside a vehicle crop to find the exact plate area.
        """
        print(f"[L3 Boot] Initializing Plate Localizer...")
        try:
            self.model = YOLO(model_path)
            print(f"[L3 Boot] Success: Loaded custom weights from {model_path}")
        except Exception:
            print(f"[L3 Boot] WARNING: Custom L3 weights not found at {model_path}")
            print(f"[L3 Boot] L3 will not function correctly until you train and place weights.")
            # We don't fall back to yolov8n.pt here because it's not a plate model
            self.model = None
            
        self.conf_threshold = conf_threshold

    def process_crops(self, vehicle_crops):
        """
        Analyzes a list of vehicle crops and extracts license plate sub-crops.
        
        Returns:
            plate_crops (list): List of cropped images containing just the license plates.
        """
        plate_crops = []
        
        if self.model is None or not vehicle_crops:
            return plate_crops

        for vehicle_img in vehicle_crops:
            # Run inference on the vehicle crop
            results = self.model(vehicle_img, conf=self.conf_threshold, verbose=False)
            boxes = results[0].boxes
            
            for box in boxes:
                # Extract coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # Boundary safety
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(vehicle_img.shape[1], x2), min(vehicle_img.shape[0], y2)
                
                # Crop the plate from the vehicle image
                plate_crop = vehicle_img[y1:y2, x1:x2]
                plate_crops.append(plate_crop)
                
        return plate_crops
