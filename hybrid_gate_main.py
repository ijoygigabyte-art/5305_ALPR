import cv2
import time
import numpy as np
from l1_trigger import MoG2WakeUp
from l2_trigger import VehicleLocalizer
from l3_trigger import PlateLocalizer
from l4_ocr import PlateReader

def main():
    print("--- Starting Hybrid-Gate 2026 Pipeline Architect ---", flush=True)
    
    l1_engine = MoG2WakeUp()
    l2_engine = VehicleLocalizer()
    l3_engine = PlateLocalizer()
    l4_engine = PlateReader()

    video_path = "data/MoG2_data/MVI_2969.MP4"
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open {video_path}", flush=True)
        return

    # Visual settings
    font = cv2.FONT_HERSHEY_DUPLEX
    colors = {
        "vehicle": (0, 255, 0),
        "plate_box": (255, 0, 0),
        "ocr_text": (0, 0, 255)
    }

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        start_time = time.time()
        
        # Tier 1
        triggered, processed_frame, fg_mask = l1_engine.process_frame(frame)
        
        if triggered:
            # Tier 2
            is_confirmed, boxes, crops = l2_engine.update(processed_frame)
            
            if len(boxes) > 0:
                # Tier 3 (Only if L2 confirmed a sharp vehicle)
                if is_confirmed:
                    plate_crops = l3_engine.process_crops(crops)
                    
                    if len(plate_crops) > 0:
                        # Tier 4: OCR
                        for i, plate_crop in enumerate(plate_crops):
                            plate_text = l4_engine.recognize(plate_crop)
                            
                            # Visual Feedback: Plate Text overlay
                            print(f"L4 Recognition Result: '{plate_text}'", flush=True)
                            y_offset = 60 + (i * 40)
                            cv2.rectangle(frame, (20, y_offset - 30), (350, y_offset + 10), (0,0,0), -1)
                            cv2.putText(frame, f"PLATE [{i+1}]: {plate_text}", (30, y_offset), 
                                        font, 0.8, (255, 255, 255), 1, cv2.LINE_AA)
                            
                            # Show the small plate crop in a separate mini-window
                            cv2.imshow(f"Plate_{i}", plate_crop)
                
                # Draw Vehicle Boxes
                for box in boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cv2.rectangle(frame, (x1, y1), (x2, y2), colors["vehicle"], 2)

        # Performance Overlay
        fps = 1.0 / (time.time() - start_time)
        cv2.putText(frame, f"FPS: {fps:.1f}", (frame.shape[1]-150, 30), font, 0.7, (0, 255, 255), 1)

        cv2.imshow("Hybrid-Gate ALPR Pipeline", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__': 
    main()
