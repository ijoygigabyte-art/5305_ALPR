import os
import csv
from PIL import Image

def get_yolo_format(xmin, ymin, xmax, ymax, img_width, img_height):
    # Calculate center x, center y, width, height
    w = xmax - xmin
    h = ymax - ymin
    cx = xmin + w / 2.0
    cy = ymin + h / 2.0
    
    # Normalize by image dimensions
    n_cx = cx / img_width
    n_cy = cy / img_height
    n_w = w / img_width
    n_h = h / img_height
    
    # Clamp to [0, 1] range to avoid YOLO errors sometimes caused by bad bounding boxes
    n_cx = max(0.0, min(1.0, n_cx))
    n_cy = max(0.0, min(1.0, n_cy))
    n_w = max(0.0, min(1.0, n_w))
    n_h = max(0.0, min(1.0, n_h))
    
    return n_cx, n_cy, n_w, n_h

def main():
    csv_file = 'data/sample/MIO-TCD-Localization/gt_train.csv'
    train_dir = 'data/sample/MIO-TCD-Localization/train'
    
    # Target Classes mapping (we group all trucks to 1 class to speed up detection)
    target_classes = {
        'car': 0,
        'pickup_truck': 1,
        'articulated_truck': 1,
        'motorcycle': 2,
        'bus': 3
    }
    
    print("Reading CSV and generating YOLO labels...")
    
    labels_dict = {}
    
    with open(csv_file, 'r') as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 6:
                continue
            
            img_id, class_name, xmin_str, ymin_str, xmax_str, ymax_str = row
            
            # Filter non-target classes
            if class_name not in target_classes:
                continue
                
            class_id = target_classes[class_name]
            xmin = float(xmin_str)
            ymin = float(ymin_str)
            xmax = float(xmax_str)
            ymax = float(ymax_str)
            
            if img_id not in labels_dict:
                labels_dict[img_id] = []
            
            labels_dict[img_id].append((class_id, xmin, ymin, xmax, ymax))

    # To create YOLO files, we need the image shapes. We will write them right next to the .jpg
    processed_count = 0
    missing_count = 0
    img_cache = {}
    
    for img_id, boxes in labels_dict.items():
        img_filename = f"{img_id}.jpg"
        img_path = os.path.join(train_dir, img_filename)
        label_path = os.path.join(train_dir, f"{img_id}.txt")
        
        if not os.path.exists(img_path):
            missing_count += 1
            continue
            
        try:
            with Image.open(img_path) as img:
                img_w, img_h = img.size
        except Exception as e:
            print(f"Error opening image {img_path}: {e}")
            continue
            
        with open(label_path, 'w') as f:
            for b in boxes:
                class_id, xmin, ymin, xmax, ymax = b
                nx, ny, nw, nh = get_yolo_format(xmin, ymin, xmax, ymax, img_w, img_h)
                f.write(f"{class_id} {nx:.6f} {ny:.6f} {nw:.6f} {nh:.6f}\n")
                
        processed_count += 1
        if processed_count % 5000 == 0:
            print(f"Processed {processed_count} images...")

    print(f"Done! Processed {processed_count} images into YOLO format.")
    if missing_count > 0:
        print(f"Note: {missing_count} images referenced in CSV were not found in the train folder.")

if __name__ == '__main__':
    main()
