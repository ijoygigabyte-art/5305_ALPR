# Hybrid-Gate 2026: Implementation Details

This document explains the components implemented for the Hybrid-Gate 2026 pipeline. The architecture is defined by a strict, low-power sequential flow where low-cost operations trigger higher-cost deep learning inferences to conserve $<5W$ idle system power.

## System Architecture Flow

The pipeline orchestration (`hybrid_gate_main.py`) handles the execution state sequentially:
1. **[IDLE STATE] L1 MoG2 Subtraction**: Runs continuously on the video feed. Wait for $15\%$ ROI visual change.
2. **[WAKE STATE] L2 YOLO Localization**: Triggers YOLO inference to confirm object is actually a vehicle and not shadows/debris.
3. **[TRACK STATE] Temporal Filtering**: Waits for YOLO to maintain confidence $>0.6$ on the vehicle for 3 consecutive frames.
4. *(WIP)* **[CROP STATE] L3 Plate Locator**: Crops vehicle, extracts oriented bounding box for the plate.
5. *(WIP)* **[READ STATE] L4 OCR**: Deciphers string, writes to database, and resets pipeline to IDLE.

---

## 1. L1: The Wake-Up Engine (`l1_trigger.py`)

The first layer acts as the system gatekeeper to prevent the GPU/NPU from activating needlessly.

### MoG2 Background Subtractor
The `MoG2WakeUp` class implements OpenCV's `createBackgroundSubtractorMOG2` algorithm. When `process_frame` is called, it:
1. Receives the virtual gantry camera frame (or cropped Region of Interest).
2. Computes the foreground mask to isolate moving pixels.
3. Utilizes a morphological opening operation (`cv2.MORPH_OPEN`) to mathematically filter out environmental noise (like small swaying branches or rain).
4. Calculates the total ratio of changed pixels. If the moving pixels exceed the predefined PRD limit (15%), it returns a `True` flag to the orchestrator.

---

## 2. L2: Vehicle Localization

When L1 signals `True`, the system must quickly characterize the blob. This tier involves custom data pipelines and training an Edge-AI model.

### A. Data Preprocessing (`prep_mbotcd.py`)
Before L2 could be established, raw MIO-TCD dataset variables were mapped into the standard YOLO text label format:
* **Target Class Filtering**: The original dataset's 11 distinct classes were filtered strictly for high-speed toll targets. `car` (Class 0), `motorcycle` (Class 2), and `bus` (Class 3) were kept. `pickup_truck` and `articulated_truck` were combined into `truck` (Class 1) to accelerate inference and reduce confusion.
* **Coordinate Normalization**: Using the `PIL` library, dynamic absolute image dimensions were extracted from the `.jpg`s to convert bounding boxes into YOLO's `[class_id, x_center, y_center, width, height]` normalized structure.

### B. YOLO Training Config (`train_l2_yolo.py`)
The pipeline uses the Ultralytics engine (`yolov8n.yaml` YOLO Nano) for L2 due to its extremely small Edge footprint.
* **Dynamic Generation**: Generates `vehicle_detection.yaml` pointing the framework to our preprocessed dataset.
* **Hyperparameters**: Image resolution is squeezed to `imgsz=416` and trained at `half=True` (FP16 Mixed Precision) to simulate the eventual 1.58-bit ternary runtime requirements of the final product.

### C. Execution & Temporal Logic (`hybrid_gate_main.py`)
Inside the master orchestrator, the trained YOLO weights boot into memory.
* When presented with an L1 Wake-Up frame, L2 searches for bounding boxes meeting a `conf_threshold > 0.6` to actively reject false alarms that tripped the MoG2 subtractor.
* **Temporal Tracking**: It calculates state using a counter (`frames_with_vehicle`). Even with high confidence, L2 actively blocks the deployment of L3 until the vehicle survives detection across **3 consecutive frames**, safeguarding expensive downstream calculations against single-frame ghost artifacts.
