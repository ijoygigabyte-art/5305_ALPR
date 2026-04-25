import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
import numpy as np

# --- Configuration (UPDATED for 192x64) ---
IMG_DIR = r'data\ocr_dataset\images'
LABEL_FILE = r'data\ocr_dataset\labels.txt'
BATCH_SIZE = 32
LEARNING_RATE = 0.0005
EPOCHS = 100
IMG_W = 192
IMG_H = 64  # Increased from 48
CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
NUM_CLASSES = len(CHARSET) + 1 

class PlateDataset(Dataset):
    def __init__(self, label_file, img_dir, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        self.samples = []
        if os.path.exists(label_file):
            with open(label_file, 'r') as f:
                lines = f.readlines()
                for line in lines:
                    parts = line.strip().split(' ')
                    if len(parts) == 2: self.samples.append((parts[0], parts[1]))
        self.char_to_idx = {char: i+1 for i, char in enumerate(CHARSET)}

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        img_name, label_text = self.samples[idx]
        img_path = os.path.join(self.img_dir, img_name)
        try:
            image = Image.open(img_path).convert('L')
        except:
            image = Image.new('L', (IMG_W, IMG_H))
        if self.transform: image = self.transform(image)
        label = [self.char_to_idx[c] for c in label_text if c in self.char_to_idx]
        return image, torch.IntTensor(label), torch.IntTensor([len(label)])

def collate_fn(batch):
    images, labels, label_lengths = zip(*batch)
    images = torch.stack(images)
    label_lengths = torch.cat(label_lengths)
    max_label_len = max(label_lengths).item()
    padded_labels = torch.zeros((len(labels), max_label_len), dtype=torch.int32)
    for i, l in enumerate(labels): padded_labels[i, :len(l)] = l
    return images, padded_labels, label_lengths

# --- Beefed-up High-Res CRNN ---
class CRNN(nn.Module):
    def __init__(self, num_classes):
        super(CRNN, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2, 2), # 64->32
            nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2, 2), # 32->16
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2, 2), # 16->8
            nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(), nn.MaxPool2d(2, 2), # 8->4
            nn.Conv2d(512, 512, (4, 1), 1, 0), nn.BatchNorm2d(512), nn.ReLU() # Final H: 1
        )
        # Sequence width will be 192/16 = 12 steps. 
        # Wait, if we use 4 MaxPools (2x2), W is 192 -> 96 -> 48 -> 24 -> 12.
        # 12 steps for 10 characters might be TOO tight.
        # I'll change MaxPool to (2,1) in later layers to keep width.
        
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2, 2), # 64->32, 192->96
            nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2, 2), # 32->16, 96->48
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d((2, 1), (2, 1)), # 16->8, 48->48
            nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(), nn.MaxPool2d((2, 1), (2, 1)), # 8->4, 48->48
            nn.Conv2d(512, 512, (4, 1), 1, 0), nn.BatchNorm2d(512), nn.ReLU() # Final H: 1, W: 48
        )
        
        self.rnn = nn.LSTM(512, 256, bidirectional=True, num_layers=2, batch_first=False)
        self.fc = nn.Linear(512, num_classes)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight)
            if m.bias is not None: nn.init.constant_(m.bias, 0)

    def forward(self, x):
        conv = self.cnn(x)
        conv = conv.squeeze(2)
        conv = conv.permute(2, 0, 1)
        output, _ = self.rnn(conv)
        seq_len, batch_size, hidden_size = output.size()
        output = output.view(seq_len * batch_size, hidden_size)
        output = self.fc(output)
        return output.view(seq_len, batch_size, -1)

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training High-Res OCR (64px) on {device}", flush=True)
    transform = transforms.Compose([
        transforms.Resize((IMG_H, IMG_W)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    dataset = PlateDataset(LABEL_FILE, IMG_DIR, transform=transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    model = CRNN(NUM_CLASSES).to(device)
    criterion = nn.CTCLoss(blank=0, reduction='mean', zero_infinity=True)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)
    
    best_loss = float('inf')
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for i, (images, labels, label_lengths) in enumerate(dataloader):
            images = images.to(device)
            optimizer.zero_grad()
            logits = model(images)
            input_lengths = torch.full(size=(images.size(0),), fill_value=logits.size(0), dtype=torch.int32)
            loss = criterion(logits.log_softmax(2), labels, input_lengths, label_lengths)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(dataloader)
        scheduler.step(avg_loss)
        print(f"Epoch [{epoch+1}/{EPOCHS}] Loss: {avg_loss:.4f} LR: {optimizer.param_groups[0]['lr']:.6f}", flush=True)
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), 'runs/ocr/crnn_latest.pth')
    print(f"High-Res Training (64px) Complete! Best Loss: {best_loss:.4f}", flush=True)

if __name__ == "__main__": train()
