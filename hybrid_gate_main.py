import cv2
import time
from ultralytics import YOLO
from l1_trigger import MoG2WakeUp

def main():
    print("--- Starting Hybrid-Gate 2026 Pipeline Architect ---")
    
    # 1. Initialize Tiers
    l1_engine = MoG2WakeUp()
    
    print("[L2 Boot] Loading L2 Model (Vehicle Localization YOLO)...")
    try:
        # Tries to load your actual trained weights if they exist
        l2_model = YOLO('runs/detect/vehicle_localizer/weights/best.pt') 
    except Exception as e:
        print("[L2 Boot] Custom trained weights not found. Falling back to default yolov8n.pt for orchestration stub.")
        l2_model = YOLO('yolov8n.pt')

    # Temporal filter state for L2->L3 transition
    frames_with_vehicle = 0
    REQUIRED_CONSECUTIVE_FRAMES = 3

    # Main stream loop
    # For testing without a video, we simulate passing one of the sample dataset images
    # Image 00000000.jpg happens to contain a pickup truck from the MIO-TCD dataset
    test_image_path = "data/sample/MIO-TCD-Localization/train/00000000.jpg"
    frame = cv2.imread(test_image_path)
    
    if frame is None:
        print(f"Error: Could not read fallback test image {test_image_path}")
        return

    print("\n--- Pipeline Loop Starts ---")
    start_time = time.time()
    
    # ==========================================
    # Tier 1: Wake-Up Trigger (MoG2)
    # ==========================================
    triggered, processed_frame = l1_engine.process_frame(frame)
    
    if not triggered:
        print("L1 Status: Idle (<2% CPU)")
    else:
        print("L1 Status: Movement Detected! Waking up L2...")
        
        # ==========================================
        # Tier 2: Vehicle Localization (YOLO)
        # ==========================================
        # Run inference with confidence threshold > 0.6 to avoid ghost triggers
        l2_results = l2_model(processed_frame, conf=0.6, verbose=False)
        
        # Check if vehicles were found
        boxes = l2_results[0].boxes
        if len(boxes) > 0:
            print(f"L2 Status: {len(boxes)} Vehicle(s) localized with high confidence.")
            
            # Print localized classes
            names = l2_model.names
            for box in boxes:
                print(f"  -> Detected: {names[int(box.cls[0])]} | Conf: {float(box.conf[0]):.2f}")
                
            frames_with_vehicle += 1
            
            # Temporal logic test
            if frames_with_vehicle >= REQUIRED_CONSECUTIVE_FRAMES:
                print("Temporal filtering met (3 consecutive frames). Launching L3!")
                # L3 and L4 placeholders go here.
            else:
                print(f"L2 Status: Tracking vehicle... (Frame {frames_with_vehicle}/{REQUIRED_CONSECUTIVE_FRAMES}). Waiting for L3 trigger.")
        else:
            print("L2 Status: False alarm (Shadows/Debris). Going back to sleep.")
            frames_with_vehicle = 0

    end_time = time.time()
    latency = (end_time - start_time) * 1000
    print(f"\nPipeline Latency: {latency:.2f} ms")
    if latency > 50.0:
        print("Warning: Latency exceeded <50ms KPI. Requires ONNX/TensorRT export optimization eventually.")

if __name__ == '__main__':
    main()
