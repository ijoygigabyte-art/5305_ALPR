import cv2
import time
import threading
import queue
from flask import Flask, render_template, Response, jsonify
from l1_trigger import MoG2WakeUp
from l2_trigger import VehicleLocalizer
from l3_trigger import PlateLocalizer
from l4_ocr import PlateReader

app = Flask(__name__)

# Shared state
output_frame = None
lock = threading.Lock()
detections_queue = queue.Queue(maxsize=10)
recent_detections = []

def alpr_pipeline_thread():
    global output_frame, recent_detections
    
    # Initialize Tiers
    l1 = MoG2WakeUp()
    l2 = VehicleLocalizer()
    l3 = PlateLocalizer()
    l4 = PlateReader()

    video_path = "data/MoG2_data/MVI_2969.MP4"
    cap = cv2.VideoCapture(video_path)
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0) # Loop video
            continue

        start_time = time.time()
        
        # Tier 1 -> Tier 4
        triggered, processed_frame, _ = l1.process_frame(frame)
        
        tier_status = "L1: Idle"
        if triggered:
            tier_status = "L2: Searching..."
            is_confirmed, boxes, crops = l2.update(processed_frame)
            
            if len(boxes) > 0:
                for box in boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                if is_confirmed:
                    tier_status = "L3: Found Vehicle"
                    plate_crops = l3.process_crops(crops)
                    
                    if len(plate_crops) > 0:
                        tier_status = "L4: Reading Plate..."
                        for plate_crop in plate_crops:
                            plate_text = l4.recognize(plate_crop)
                            
                            if plate_text:
                                detection = {
                                    "plate": plate_text,
                                    "timestamp": time.strftime("%H:%M:%S"),
                                    "id": int(time.time() * 1000)
                                }
                                # Add to recent if not duplicate of last one
                                if not recent_detections or recent_detections[0]['plate'] != plate_text:
                                    recent_detections.insert(0, detection)
                                    recent_detections = recent_detections[:10] # Keep 10
                            
                            # Draw result on frame
                            cv2.putText(frame, f"PLATE: {plate_text}", (50, 100), 
                                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

        # Status Overlay
        cv2.putText(frame, f"STATUS: {tier_status}", (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        with lock:
            output_frame = frame.copy()

def generate():
    global output_frame, lock
    while True:
        with lock:
            if output_frame is None:
                continue
            (flag, encodedImage) = cv2.imencode(".jpg", output_frame)
            if not flag:
                continue
        yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + 
               bytearray(encodedImage) + b'\r\n')

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video_feed")
def video_feed():
    return Response(generate(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/get_detections")
def get_detections():
    return jsonify(recent_detections)

if __name__ == "__main__":
    # Start pipeline in a background thread
    t = threading.Thread(target=alpr_pipeline_thread)
    t.daemon = True
    t.start()
    
    # Start Flask
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
