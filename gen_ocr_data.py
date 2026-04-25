import os
import cv2
import glob
from l2_trigger import VehicleLocalizer
from l3_trigger import PlateLocalizer

# Configurations
INPUT_DIR = r'data\UFPR dataset\training'
OUTPUT_DIR = r'data\ocr_dataset'
IMG_OUT_DIR = os.path.join(OUTPUT_DIR, 'images')
LABEL_FILE = os.path.join(OUTPUT_DIR, 'labels.txt')

# Ensure output directories exist
os.makedirs(IMG_OUT_DIR, exist_ok=True)

def parse_ufpr_txt(txt_path):
    """Parses plate text and ground truth corners from UFPR txt file."""
    data = {}
    try:
        with open(txt_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            for line in lines:
                line = line.strip()
                if line.lower().startswith('plate:'):
                    data['plate'] = line.split(':')[1].strip()
                if line.lower().startswith('corners:'):
                    # Format: 912,526 986,531 983,553 912,550
                    coords_str = line.split(':')[1].strip()
                    points = [list(map(int, p.split(','))) for p in coords_str.split()]
                    data['corners'] = points
    except Exception as e:
        print(f"Error parsing {txt_path}: {e}")
    return data

def main():
    # Initialize your pipeline models
    l2 = VehicleLocalizer(blur_threshold=0) 
    l3 = PlateLocalizer()

    labels = []
    processed_count = 0
    
    # Iterate through each track folder
    track_folders = [f.path for f in os.scandir(INPUT_DIR) if f.is_dir()]
    print(f"Found {len(track_folders)} track folders in UFPR dataset.")

    for track_path in track_folders:
        # 1. Find the plate text for this track
        # We look for ANY .txt file in the folder
        txt_files = glob.glob(os.path.join(track_path, '*.txt'))
        if not txt_files:
            continue
            
        # Use the first txt file to get the plate text (it's the same for the whole track)
        gt_data = parse_ufpr_txt(txt_files[0])
        if 'plate' not in gt_data:
            print(f"Warning: No plate text found in {txt_files[0]}")
            continue
            
        plate_text = gt_data['plate']
        track_name = os.path.basename(track_path)
        
        # 2. Process all images in this folder
        img_files = glob.glob(os.path.join(track_path, '*.png'))
        for img_path in img_files:
            file_name = os.path.basename(img_path).replace('.png', '')
            
            frame = cv2.imread(img_path)
            if frame is None: continue
            
            plate_crop = None
            
            # Try Pipeline L2 -> L3
            is_confirmed, _, vehicle_crops = l2.update(frame)
            if is_confirmed and vehicle_crops:
                l3_crops = l3.process_crops([vehicle_crops[0]])
                if l3_crops:
                    plate_crop = l3_crops[0]
            
            # FALLBACK: Use Ground Truth if pipeline missed it
            # We check if there is a SPECIFIC .txt for this frame first
            specific_txt = img_path.replace('.png', '.txt')
            frame_gt = gt_data
            if os.path.exists(specific_txt) and specific_txt != txt_files[0]:
                frame_gt = parse_ufpr_txt(specific_txt)

            if plate_crop is None and 'corners' in frame_gt:
                pts = frame_gt['corners']
                x_coords = [p[0] for p in pts]
                y_coords = [p[1] for p in pts]
                x1, y1, x2, y2 = min(x_coords), min(y_coords), max(x_coords), max(y_coords)
                
                h, w = frame.shape[:2]
                y1_pad, y2_pad = max(0, y1-5), min(h, y2+5)
                x1_pad, x2_pad = max(0, x1-5), min(w, x2+5)
                plate_crop = frame[y1_pad:y2_pad, x1_pad:x2_pad]

            # 3. Save
            if plate_crop is not None and plate_crop.size > 0:
                out_filename = f"{plate_text}_{track_name}_{file_name}.jpg"
                out_path = os.path.join(IMG_OUT_DIR, out_filename)
                cv2.imwrite(out_path, plate_crop)
                
                labels.append(f"{out_filename} {plate_text}")
                processed_count += 1
                if processed_count % 10 == 0:
                    print(f"Harvested {processed_count} images...")

    # Write the labels file
    with open(LABEL_FILE, 'w') as f:
        f.write('\n'.join(labels))
        
    print(f"\nSUCCESS! Created OCR dataset at {OUTPUT_DIR}")
    print(f"Total images harvested: {len(labels)}")

if __name__ == "__main__":
    main()
