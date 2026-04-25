import os
import cv2
import torch
from l4_ocr import PlateReader
import glob
import random

def test_ocr():
    # Initialize the reader
    # (Note: This will load runs/ocr/crnn_latest.pth by default)
    reader = PlateReader()
    
    # Get some random samples from the dataset
    img_dir = r'data\ocr_dataset\images'
    img_files = glob.glob(os.path.join(img_dir, '*.jpg'))
    
    if not img_files:
        print("No images found in ocr_dataset/images")
        return
        
    samples = random.sample(img_files, min(10, len(img_files)))
    
    print("\n--- OCR Test Results ---")
    print(f"{'Actual (from filename)':<30} | {'Predicted':<20}")
    print("-" * 55)
    
    for img_path in samples:
        filename = os.path.basename(img_path)
        
        # Extract ground truth from filename
        # Our naming was: easy_TEXT_imgname.jpg or TEXT_track_frame.jpg
        actual_text = ""
        if filename.startswith('easy_'):
            actual_text = filename.split('_')[1]
        elif filename.startswith('aspose_'):
             actual_text = filename.split('_')[1]
        else:
            actual_text = filename.split('_')[0]
            
        # Run recognition
        img = cv2.imread(img_path)
        predicted_text = reader.recognize(img)
        
        print(f"{actual_text:<30} | {predicted_text:<20}")

if __name__ == "__main__":
    test_ocr()
