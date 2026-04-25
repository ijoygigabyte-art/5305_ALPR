import cv2
import numpy as np

class MoG2WakeUp:
    def __init__(self, history=500, varThreshold=16, detectShadows=False):
        """
        Initializes the L1 Background Subtractor.
        This tier acts as the low-power 'Wake-Up' trigger.
        """
        print("[L1 Boot] Initializing MoG2 Background Subtractor...")
        self.subtractor = cv2.createBackgroundSubtractorMOG2(
            history=history, 
            varThreshold=varThreshold, 
            detectShadows=detectShadows
        )
        # Threshold: What percentage of pixels in the ROI must change to trigger L2?
        # Set to 5% to be more sensitive to small vehicles
        self.trigger_threshold_ratio = 0.05 
        
    def process_frame(self, frame, roi=None):
        """
        Calculates if the pixel delta exceeds the threshold ratio.
        roi: Tuple (x, y, w, h) to define the Region of Interest on the road.
        """
        if frame is None:
            return False, frame
            
        # 1. Apply ROI if provided to save compute
        proc_frame = frame
        if roi is not None:
            x, y, w, h = roi
            proc_frame = frame[y:y+h, x:x+w]
            
        # 2. Extract foreground mask
        # Returns a binary matrix where 'changed' pixels are white (255)
        fg_mask = self.subtractor.apply(proc_frame)
        
        # Optionally perform morphological opening to remove small noise
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        
        # 3. Calculate trigger ratio
        total_pixels = fg_mask.shape[0] * fg_mask.shape[1]
        changed_pixels = cv2.countNonZero(fg_mask)
        change_ratio = changed_pixels / float(total_pixels)
        
        is_triggered = change_ratio > self.trigger_threshold_ratio
        
        return is_triggered, frame, fg_mask
