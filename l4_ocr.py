import torch
import cv2
import numpy as np
import torchvision.transforms as transforms
from PIL import Image
import os

class CRNN(torch.nn.Module):
    def __init__(self, num_classes):
        super(CRNN, self).__init__()
        # Matches Beefed-up 192x64 Architecture
        self.cnn = torch.nn.Sequential(
            torch.nn.Conv2d(1, 64, 3, 1, 1), torch.nn.BatchNorm2d(64), torch.nn.ReLU(), torch.nn.MaxPool2d(2, 2),
            torch.nn.Conv2d(64, 128, 3, 1, 1), torch.nn.BatchNorm2d(128), torch.nn.ReLU(), torch.nn.MaxPool2d(2, 2),
            torch.nn.Conv2d(128, 256, 3, 1, 1), torch.nn.BatchNorm2d(256), torch.nn.ReLU(), torch.nn.MaxPool2d((2, 1), (2, 1)),
            torch.nn.Conv2d(256, 512, 3, 1, 1), torch.nn.BatchNorm2d(512), torch.nn.ReLU(), torch.nn.MaxPool2d((2, 1), (2, 1)),
            torch.nn.Conv2d(512, 512, (4, 1), 1, 0), torch.nn.BatchNorm2d(512), torch.nn.ReLU()
        )
        self.rnn = torch.nn.LSTM(512, 256, bidirectional=True, num_layers=2, batch_first=False)
        self.fc = torch.nn.Linear(512, num_classes)

    def forward(self, x):
        conv = self.cnn(x)
        conv = conv.squeeze(2)
        conv = conv.permute(2, 0, 1)
        output, _ = self.rnn(conv)
        seq_len, batch_size, hidden_size = output.size()
        output = output.view(seq_len * batch_size, hidden_size)
        output = self.fc(output)
        return output.view(seq_len, batch_size, -1)

class PlateReader:
    def __init__(self, model_path='runs/ocr/crnn_latest.pth'):
        self.charset = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        self.idx_to_char = {i+1: char for i, char in enumerate(self.charset)}
        self.num_classes = len(self.charset) + 1
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = CRNN(self.num_classes).to(self.device)
        
        if os.path.exists(model_path):
            try:
                self.model.load_state_dict(torch.load(model_path, map_location=self.device))
                print(f"[L4 Boot] Success: Loaded 64px OCR weights from {model_path}")
            except Exception as e:
                print(f"[L4 Boot] Error loading weights: {e}")
        else:
            print(f"[L4 Boot] WARNING: OCR weights not found at {model_path}")
        self.model.eval()
        self.transform = transforms.Compose([
            transforms.Resize((64, 192)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

    def decode(self, logits):
        probs = torch.softmax(logits, dim=2)
        best_path = torch.argmax(probs, dim=2).transpose(0, 1).cpu().numpy()[0]
        res = []
        prev = -1
        for char_idx in best_path:
            if char_idx != 0 and char_idx != prev:
                res.append(self.idx_to_char.get(char_idx, ''))
            prev = char_idx
        return "".join(res)

    def recognize(self, plate_crop):
        if plate_crop is None or plate_crop.size == 0: return ""
        gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
        pil_img = Image.fromarray(gray)
        tensor_img = self.transform(pil_img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor_img)
            return self.decode(logits)

if __name__ == "__main__":
    reader = PlateReader()
    dummy = np.zeros((64, 192, 3), dtype=np.uint8)
    print(f"Self-test on 64px dummy image: '{reader.recognize(dummy)}'")
