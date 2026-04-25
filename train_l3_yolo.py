from ultralytics import YOLO

def train_l3():
    # 1. Load the pre-trained YOLOv8n model
    # We use 'n' (nano) for maximum inference speed on edge hardware
    model = YOLO('yolov8n.pt')

    # 2. Start training with ALPR-specific optimizations
    # We focus on handling small objects, high-speed blur, and gantry angles
    results = model.train(
        data='l3_plate.yaml',      # Path to our new dataset config
        epochs=50,                 # 50 epochs is a good start for this dataset size
        imgsz=416,                 # Lower resolution for faster training/inference
        batch=16,                  # Adjust based on your GPU memory
        name='l3_plate_localizer', # Name of the output folder
        
        # --- ALPR Specific Augmentations ---
        degrees=15.0,              # Randomly rotate images (handles tilted plates)
        perspective=0.0005,        # 3D perspective (handles high-angle gantry views)
        mosaic=1.0,                # Combine 4 images (helps find small objects)
        mixup=0.1,                 # Blend images to improve robustness
        
        # --- Model Weights / Loss tuning ---
        box=7.5,                   # Increase box loss gain (better localization)
        cls=0.5,                   # Class loss gain
        dfl=1.5,                   # Distribution Focal Loss gain
    )

if __name__ == '__main__':
    train_l3()
