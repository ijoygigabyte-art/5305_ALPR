import os
import cv2
import easyocr
import re
from l3_trigger import PlateLocalizer

# Configurations
IMAGE_DIR = r'data\license_plate\images'
OUTPUT_DIR = r'data\ocr_dataset'
IMG_OUT_DIR = os.path.join(OUTPUT_DIR, 'images')
LABEL_FILE = os.path.join(OUTPUT_DIR, 'labels.txt')

# Ensure output directories exist
os.makedirs(IMG_OUT_DIR, exist_ok=True)

def sanitize_plate_text(text):
    """Cleans OCR output to keep only alphanumeric characters."""
    clean_text = re.sub(r'[^A-Z0-9]', '', text.upper())
    if 3 <= len(clean_text) <= 12:
        return clean_text
    return None

def main():
    print("[EasyOCR Labeler] Initializing Reader...")
    # Initialize EasyOCR (English) - it will download models on first run
    try:
        reader = easyocr.Reader(['en'])
    except Exception as e:
        print(f"Error initializing EasyOCR: {e}")
        return

    l3 = PlateLocalizer()
    
    img_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
    img_files = [f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(img_extensions)]
    print(f"[EasyOCR Labeler] Found {len(img_files)} images to label.")

    labels_to_append = []
    processed_count = 0

    for img_name in img_files:
        img_path = os.path.join(IMAGE_DIR, img_name)
        frame = cv2.imread(img_path)
        if frame is None: continue

        # 1. Use L3 to find the plate crop
        plate_crops = l3.process_crops([frame])
        
        if not plate_crops:
            plate_crops = [frame]

        for i, crop in enumerate(plate_crops):
            # EasyOCR can take numpy arrays directly! No need for temp files.
            try:
                # 2. Run EasyOCR
                results = reader.readtext(crop)
                
                # EasyOCR returns a list of [bbox, text, confidence]
                if results:
                    # Concatenate all detected text snippets in the crop
                    raw_text = "".join([res[1] for res in results])
                    clean_text = sanitize_plate_text(raw_text)
                    
                    if clean_text:
                        new_filename = f"easy_{clean_text}_{img_name.replace('.', '_')}_{i}.jpg"
                        cv2.imwrite(os.path.join(IMG_OUT_DIR, new_filename), crop)
                        
                        labels_to_append.append(f"{new_filename} {clean_text}")
                        print(f"[{processed_count}] Recognized: {clean_text} from {img_name}")
                    else:
                        # print(f"[{processed_count}] Skipped: Raw text '{raw_text.strip()}' was noise.")
                        pass
                else:
                    # print(f"[{processed_count}] Warning: No results for {img_name}")
                    pass
            except Exception as e:
                print(f"Error during recognition on {img_name}: {e}")

        processed_count += 1
        # Save progress periodically
        if processed_count % 50 == 0:
            print(f"Progress: {processed_count}/{len(img_files)} processed. Saving labels...")
            if labels_to_append:
                with open(LABEL_FILE, 'a') as f:
                    f.write('\n' + '\n'.join(labels_to_append))
                labels_to_append = []

    # Final save
    if labels_to_append:
        with open(LABEL_FILE, 'a') as f:
            f.write('\n' + '\n'.join(labels_to_append))
            
    print(f"\n[DONE] EasyOCR labeling complete!")

if __name__ == "__main__":
    main()
