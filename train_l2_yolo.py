from ultralytics import YOLO
import os

def create_yaml():
    yaml_path = 'data/sample/MIO-TCD-Localization/vehicle_detection.yaml'
    yaml_content = """
path: ./data/sample/MIO-TCD-Localization
train: train
val: train # For this POC we validate on the train sample

# Classes (Filtered)
names:
  0: car
  1: truck
  2: motorcycle
  3: bus
"""
    with open(yaml_path, "w") as f:
        f.write(yaml_content)
    return yaml_path

def train_yolo_nano():
    print("Setting up YOLO26-Nano (YOLOv8n equivalent)...")
    yaml_path = create_yaml()
    
    # Load a blank ultralytics Nano model (highly optimized for edge)
    # Note: True 1.58-bit ternary QAT requires BitNet wrappers, but we'll 
    # train the base FP16 implementation first before passing to TensorRT.
    model = YOLO('yolov8n.yaml') 

    print(f"Beginning L2 Training on {yaml_path}")
    # Train the model
    results = model.train(
        data=yaml_path,
        epochs=15, 
        imgsz=416,        # Small image size for faster inference
        batch=16,         
        device="cpu",     # Keeping CPU here, use '0' if NVIDIA GPU available
        optimizer="AdamW",
        half=True,        # Simulating reduced precision
        project="hybrid_gate_l2",
        name="vehicle_localizer"
    )
    
    print("\nTraining Complete! Next step: Export to TensorRT or ONNX Runtime.")
    # Example export syntax: 
    # model.export(format="engine", half=True, workspace=4)

if __name__ == '__main__':
    train_yolo_nano()
