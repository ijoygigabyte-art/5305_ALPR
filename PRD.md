## 1. Executive Summary

**Project Name:** Hybrid-Gate 2026

**Objective:** Develop a tiered detection system for toll booth environments that uses low-power classical computer vision to trigger high-precision deep learning models only when necessary.

**Key Benefit:** Reduces GPU/NPU utilization by up to 90% in low-traffic periods compared to "always-on" YOLO detection.

---

## 2. Target Hardware & Environment

* **Primary Hardware:** Edge AI chips (e.g., Tensor G-series, Jetson Orin Nano).
* **Deployment Environment:** High-angle toll gantries (15–20ft height).
* **Lighting Conditions:** Variable (Direct Texas sun, high-contrast shadows, night-time IR).

---

## 3. Functional Requirements

### L1: The Wake-Up Trigger (MoG2 Background Subtraction)

The system must maintain a constantly updating "Background Model" of the empty toll lane.

* **Mechanism:** Mixture of Gaussians (MoG2) to handle gradual lighting shifts (clouds/sunset).
* **Logic:** * Define a **Region of Interest (ROI)** specifically on the road surface.
  * If the pixel-delta (foreground mask) exceeds **$T_{pixels}$** (e.g., 15% of ROI area), signal  **L2** .
* **Requirement:** Must run on CPU with **$<2\%$** utilization.

### L2: Vehicle Localization (YOLO26-Nano)

Once triggered, the system must verify the object is actually a vehicle.

* **Model:** YOLO26-Nano (optimized for mobile/edge).
* **Output:** Bounding Box **$[x, y, w, h]$** and Confidence Score.
* **Requirement:** Filter for classes `car`, `truck`, `motorcycle`, and `bus`. Reject "ghost" triggers (blowing debris, shadows).

### L3: License Plate Localization (Custom YOLO-P2)

Inside the vehicle crop provided by L2, the system must find the plate.

* **Model:** YOLO26 with a P2 "tiny object" detection head.
* **Requirement:** Handle extreme angles (skew/pitch) common in gantry views.
* **Optimization:** Use **Oriented Bounding Boxes (OBB)** to provide a rotated crop for the OCR engine.

### L4: Character Recognition (OCR)

Extract alphanumeric characters from the L3 crop.

* **Model:** Lightweight Transformer (e.g., TrOCR-Mobile) or quantized CNN.
* **Requirement:** Support for multi-state plate designs and high-speed motion blur recovery.

---

## 4. Technical Specifications & Optimization

| **Component**        | **Technique**             | **Target Metric**                            |
| -------------------------- | ------------------------------- | -------------------------------------------------- |
| **Quantization**     | 1.58-bit Ternary Weights (W1A8) | Reduce model size by 70%                           |
| **Inference Engine** | TensorRT / ONNX Runtime         | **$<50ms$**total pipeline latency                |
| **False Triggers**   | Temporal Filtering              | Must see vehicle in 3 consecutive frames before L3 |
| **Data Logging**     | Supabase / Local SQLlite        | Store timestamp, plate string, and confidence      |

---

## 5. Success Metrics (KPIs)

1. **Trigger Accuracy:** **$>98\%$** detection rate of actual vehicles passing through the ROI.
2. **Power Efficiency:** Average power draw **$<5W$** during idle (L1 only).
3. **OCR Accuracy:** **$>95\%$** character-level accuracy under clear weather; **$>85\%$** in rain/night.
4. **System Latency:** Final OCR result must be generated before the vehicle exits the camera's field of view (typically **$<500ms$**).

---

## 6. Project Timeline (Milestones)

* **Phase 1:** Collect/Augment "Toll-View" dataset using perspective transforms.
* **Phase 2:** Benchmark MoG2 vs. GNB for false-trigger rates in varying weather.
* **Phase 3:** Train YOLO26-Nano on 1.58-bit ternary quantization.
* **Phase 4:** Field testing and ROI calibration.

---

## 7. Data Strategy & Constraints

Our physical datasets map explicitly to the detection tiers outlined above. The following mappings and constraints apply:

### L1 Data (Wake-Up System)
*   **Dataset Requirement:** L1 operates on an unlabeled video stream to continuously maintain the MoG2 background model. We will use a self-recorded `.mp4` video clip taken from an overpass/bridge to simulate the top-down gantry perspective. No labeled CSVs are needed.

### L2 Data (Vehicle Localization)
*   **Primary Dataset:** `data/sample/MIO-TCD-Localization`
*   **Format Constraints:** We will convert the MIO-TCD `.csv` annotations (`gt_train.csv`) to YOLO bounding box format via preprocessing.
*   **Class Constraints:** The MIO-TCD dataset contains 11 vehicle classes; we must apply class filtering to group non-target classes (e.g., discard bicycles/pedestrians, map "articulated truck" to "truck") to maintain inference speed.

### L3 Data (License Plate Localization)
*   **Primary Dataset:** `data/vehiclesWithPlate`
*   **Label Requirements:** Images feature vehicles paired with plate boundary annotations. For the OBB (Oriented Bounding Box) YOLO-P2 head, standard bounding boxes must be treated or augmented to factor in aggressive gantry rotation.

### L4 Data (Character Recognition)
*   **Primary Dataset:** `data/license_plate`
*   **Usage Constraints:** These images will be treated as pre-cropped L3 outputs. Tokenization arrays must specifically accommodate space characters for complex state plate designs.
