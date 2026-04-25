import os
import shutil
import random
import xml.etree.ElementTree as ET

def convert_to_yolo(size, box):
    dw = 1. / size[0]
    dh = 1. / size[1]
    x = (box[0] + box[1]) / 2.0
    y = (box[2] + box[3]) / 2.0
    w = box[1] - box[0]
    h = box[3] - box[2]
    x = x * dw
    w = w * dw
    y = y * dh
    h = h * dh
    return (x, y, w, h)

def main():
    # Paths
    src_images = "data/vehiclesWithPlate/images"
    src_annos = "data/vehiclesWithPlate/annotations"
    target_base = "data/l3_dataset"
    
    # Create structure
    dirs = [
        "images/train", "images/val",
        "labels/train", "labels/val"
    ]
    for d in dirs:
        os.makedirs(os.path.join(target_base, d), exist_ok=True)

    # Get all XML files
    xml_files = [f for f in os.listdir(src_annos) if f.endswith('.xml')]
    random.shuffle(xml_files)
    
    # Split 80/20
    split_idx = int(len(xml_files) * 0.8)
    train_files = xml_files[:split_idx]
    val_files = xml_files[split_idx:]

    def process_set(files, set_type):
        print(f"Processing {set_type} set ({len(files)} files)...")
        for xml_file in files:
            file_id = os.path.splitext(xml_file)[0]
            
            # 1. Parse XML
            xml_path = os.path.join(src_annos, xml_file)
            tree = ET.parse(xml_path)
            root = tree.getroot()
            
            size = root.find('size')
            w = int(size.find('width').text)
            h = int(size.find('height').text)
            
            yolo_labels = []
            for obj in root.findall('object'):
                # In this dataset, the class is usually 'licence'
                name = obj.find('name').text
                # Map 'licence' or similar to class 0
                class_id = 0 
                
                xmlbox = obj.find('bndbox')
                b = (float(xmlbox.find('xmin').text), float(xmlbox.find('xmax').text),
                     float(xmlbox.find('ymin').text), float(xmlbox.find('ymax').text))
                
                yolo_box = convert_to_yolo((w, h), b)
                yolo_labels.append(f"{class_id} " + " ".join([f"{a:.6f}" for a in yolo_box]))

            # 2. Write Labels
            label_path = os.path.join(target_base, "labels", set_type, f"{file_id}.txt")
            with open(label_path, 'w') as f:
                f.write("\n".join(yolo_labels))
                
            # 3. Copy Image
            img_file = f"{file_id}.png" # Based on directory check
            src_img_path = os.path.join(src_images, img_file)
            target_img_path = os.path.join(target_base, "images", set_type, img_file)
            
            if os.path.exists(src_img_path):
                shutil.copy(src_img_path, target_img_path)
            else:
                print(f"Warning: Image {src_img_path} not found.")

    process_set(train_files, "train")
    process_set(val_files, "val")
    print("\nPhase 3.1 Complete: Dataset organized in data/l3_dataset")

if __name__ == "__main__":
    main()
