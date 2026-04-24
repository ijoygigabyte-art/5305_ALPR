# Hybrid-Gate 2026: Developer Prompts 

*The following modular prompts are designed for AI developer assistance or standard developer hand-off. Each targets a specific tier and points to the actual data located in the project structure.*

---

## Prompt 1: L1 - MoG2 Engine Setup (Wake-Up Layer)

**Objective**: Build a low-power background subtractor that triggers L2.
**Data Source**: A custom `.mp4` video self-recorded from an overpass/bridge to simulate a toll gantry.

```text
Act as an Edge AI computer vision engineer. Implement the "L1 Wake-Up" tier using OpenCV's MoG2 algorithm in Python. The goal is to detect movement in a predefined gantry-view Region of Interest (ROI). 
Requirements:
1. CPU utilization must be incredibly low (<2%). Do NOT invoke any Deep Learning frameworks for this layer.
2. Ingest the custom bridge overpass `.mp4` video acting as our virtual gantry feed using `cv2.VideoCapture`.
3. Initialize `cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=False)`.
4. Expose a threshold parameter (e.g., 15% of the ROI frame mask) that returns a Boolean flag (`True` to trigger L2).
Please provide the script `l1_trigger.py` focusing purely on performance and memory usage stability.
```

---

## Prompt 2: L2 - Vehicle Localization (YOLO26-Nano Training)

**Objective**: Validate whether the MoG2 trigger actually corresponds to a car/truck/motorcycle/bus.
**Data Source**: `data/sample/MIO-TCD-Localization`

```text
Act as a Deep Learning engineer specializing in YOLO pipelines. We need to train our L2 Vehicle Localization step using the `data/sample/MIO-TCD-Localization` dataset.
Requirements:
1. Write a Python script (`prep_mbotcd.py`) that reads `gt_train.csv` and converts the coordinates to standard normalized YOLO `.txt` label format.
2. Filter the classes: ONLY keep labels corresponding to "car", "pickup truck", "motorcycle", "bus", and "articulated truck" (map this to "truck"). Ignore/drop instances of pedestrians and bicycles to prevent false positives at high toll-speeds.
3. Write a training snippet mimicking a quantized YOLO-Nano run on this preprocessed dataset, heavily emphasizing fast inference configuration.
```

---

## Prompt 3: L3 - Oriented Plate Localization

**Objective**: Find the exact license plate rectangle within the cropped L2 bounding box.
**Data Source**: `data/vehiclesWithPlate`

```text
Act as a Deep Learning pipeline builder. We must extract License Plates from vehicle crops using our `data/vehiclesWithPlate` dataset. Because our cameras are mounted high up on toll gantries, the plates are heavily skewed and pitched.
Requirements:
1. Process the `annotations` folder inside `data/vehiclesWithPlate` to extract plate coordinates.
2. Prepare a Dataloader configuration focused on `Oriented Bounding Boxes (OBB)`. 
3. Propose a training loop implementation using a YOLO framework configured for "Tiny Object Detection" (preferably mimicking a customized P2 feature map layer) so it aggressively handles small spatial resolutions. Provide the implementation in `l3_plate_locator.py`.
```

---

## Prompt 4: L4 - Character Recognition (OCR)

**Objective**: Digitize alphanumeric characters from the L3 cropped plate view.
**Data Source**: `data/license_plate`

```text
Act as an OCR and Transformer specialist. Implement the L4 Character Recognition step utilizing the cropped patches found in our `data/license_plate` dataset.
Requirements:
1. Treat the `images` inside `data/license_plate` as outputs coming directly from the L3 crop.
2. Set up an image pre-processing pipeline in Python (`l4_ocr.py`) that handles high-speed motion blur recovery using spatial sharpening before piping to the inference model.
3. Stub out an inference step mimicking `TrOCR-Mobile` acting on the dataset to convert the images into valid license plate strings.
Make sure the tokenization explicitly accounts for spaces, as plates often have gaps between alphanumeric blocks.
```

---

## Prompt 5: Pipeline Orchestration & End-to-End Test

**Objective**: Tie L1 through L4 together into a single, cohesive script meeting the $<50ms$ deadline.

```text
Act as a Systems Architecture specialist. Create a pipeline orchestrator script (`hybrid_gate_main.py`) that sequentially chains L1 (MoG2), L2 (YOLO Vehicle Crop), L3 (OBB Plate Crop), and L4 (OCR string).
Requirements:
1. Implement early exits: If L1 is false, return immediately. If L2 confidence is <0.6, return. If L3 finds zero plates, return.
2. Enforce the "Temporal Filtering" constraint: The system must require L2 to flag a vehicle confidently across 3 consecutive frames before initializing L3.
3. Stub the execution calls assuming all models are exported and running on ONNXRuntime / TensorRT.
```
