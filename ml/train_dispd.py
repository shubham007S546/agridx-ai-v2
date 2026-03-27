# version 2 
# ============================================================
# CELL 1 — Imports & GPU Verification
# ============================================================
import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from tqdm.auto import tqdm
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f" Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

# ============================================================
# CELL 2 — Auto-detect Paths
# ============================================================
# ============================================================
# CELL 2 — Local Paths (VS Code)
# =====================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

train_dir = os.path.join(BASE_DIR, "data", "train")
valid_dir = os.path.join(BASE_DIR, "data", "valid")

print(f" Train: {train_dir}")
print(f" Valid: {valid_dir}")

# ============================================================
# CELL 3 — Datasets & Loaders
# ============================================================
# ImageNet stats work best with pretrained-style models
stats = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))

train_tfms = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),                  # extra augmentation
    transforms.RandomRotation(15),                    # extra augmentation
    transforms.ColorJitter(brightness=0.2, contrast=0.2),  # extra augmentation
    transforms.ToTensor(),
    transforms.Normalize(*stats)
])

valid_tfms = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(*stats)
])

train_ds = ImageFolder(train_dir, train_tfms)
valid_ds = ImageFolder(valid_dir, valid_tfms)

print(f" Classes: {len(train_ds.classes)}")
print(f" Train images: {len(train_ds)}")
print(f" Valid images: {len(valid_ds)}")

# Save class names — needed by your FastAPI backend
with open(os.path.join(MODEL_DIR, "class_names.json"), "w") as f:
    json.dump(train_ds.classes, f)
print(" class_names.json saved")

batch_size = 64   # T4 GPU handles 64 easily; reduce to 32 if OOM
train_dl = DataLoader(train_ds, batch_size, shuffle=True,  num_workers=0, pin_memory=True)
valid_dl = DataLoader(valid_ds, batch_size, shuffle=False, num_workers=0, pin_memory=True)

# ============================================================
# CELL 4 — GPU Helpers
# ============================================================
def to_device(data, device):
    if isinstance(data, (list, tuple)):
        return [to_device(x, device) for x in data]
    return data.to(device, non_blocking=True)

class DeviceDataLoader:
    def __init__(self, dl, device):
        self.dl     = dl
        self.device = device
    def __iter__(self):
        for b in self.dl:
            yield to_device(b, self.device)
    def __len__(self):
        return len(self.dl)

train_dl = DeviceDataLoader(train_dl, device)
valid_dl = DeviceDataLoader(valid_dl, device)

# ============================================================
# CELL 5 — ResNet9 Architecture
# ============================================================
def conv_block(in_ch, out_ch, pool=False):
    layers = [
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True)
    ]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)

class ResNet9(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.conv1 = conv_block(in_channels, 64)
        self.conv2 = conv_block(64, 128, pool=True)
        self.res1  = nn.Sequential(conv_block(128, 128), conv_block(128, 128))
        self.conv3 = conv_block(128, 256, pool=True)
        self.conv4 = conv_block(256, 512, pool=True)
        self.res2  = nn.Sequential(conv_block(512, 512), conv_block(512, 512))
        self.classifier = nn.Sequential(
            nn.AdaptiveMaxPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )

    def forward(self, xb):
        out = self.conv1(xb)
        out = self.conv2(out)
        out = self.res1(out) + out
        out = self.conv3(out)
        out = self.conv4(out)
        out = self.res2(out) + out
        return self.classifier(out)

model = to_device(ResNet9(3, len(train_ds.classes)), device)
print(f" Model created with {len(train_ds.classes)} output classes")

# ============================================================
# CELL 6 — Training Functions
# ============================================================
@torch.no_grad()
def evaluate(model, val_loader):
    model.eval()
    losses, accs = [], []
    for batch in val_loader:
        images, labels = batch
        out = model(images)
        losses.append(F.cross_entropy(out, labels))
        _, preds = torch.max(out, dim=1)
        accs.append(torch.tensor(torch.sum(preds == labels).item() / len(preds)))
    return {
        'val_loss': torch.stack(losses).mean().item(),
        'val_acc':  torch.stack(accs).mean().item()
    }

def fit_one_cycle(epochs, max_lr, model, train_loader, val_loader,
                  weight_decay=1e-4, grad_clip=0.1):
    torch.cuda.empty_cache()
    history   = []
    best_acc  = 0.0

    optimizer = torch.optim.Adam(model.parameters(), max_lr, weight_decay=weight_decay)
    sched     = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr, epochs=epochs, steps_per_epoch=len(train_loader)
    )

    for epoch in range(epochs):
        model.train()
        train_losses = []
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", unit="batch")

        for batch in pbar:
            images, labels = batch
            out  = model(images)
            loss = F.cross_entropy(out, labels)
            train_losses.append(loss)
            loss.backward()

            if grad_clip:
                nn.utils.clip_grad_value_(model.parameters(), grad_clip)

            optimizer.step()
            optimizer.zero_grad()
            sched.step()
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})

        result = evaluate(model, val_loader)
        result['train_loss'] = torch.stack(train_losses).mean().item()
        print(f" Epoch {epoch+1}: Train Loss: {result['train_loss']:.4f} | "
              f"Val Loss: {result['val_loss']:.4f} | Val Acc: {result['val_acc']:.4f}")
        history.append(result)

        # Save best model during training
        if result['val_acc'] > best_acc:
            best_acc = result['val_acc']
            torch.save(model.state_dict(), os.path.join(MODEL_DIR, 'plant-disease-resnet9-best.pth'))
            print(f"   Best model saved (acc={best_acc:.4f})")

    return history

# ============================================================
# CELL 7 — Train (10 epochs for high accuracy on T4)
# ============================================================
history = fit_one_cycle(10, 0.01, model, train_dl, valid_dl)

# ============================================================
# CELL 8 — Save All Model Files (needed by FastAPI backend)
# ============================================================

# 1. State dict (lightweight, recommended)
torch.save(model.state_dict(), os.path.join(MODEL_DIR, 'plant-disease-resnet9.pth'))
print(" State dict saved: plant-disease-resnet9.pth")

# 2. Full model (easy to load without defining class again)
torch.save(model, os.path.join(MODEL_DIR, 'plant-disease-resnet9-complete.pth'))
print(" Full model saved: plant-disease-resnet9-complete.pth")

# 3. Model config — so backend knows num_classes & input size
config = {
    "num_classes":  len(train_ds.classes),
    "input_size":   128,
    "architecture": "ResNet9",
    "classes":      train_ds.classes
}
with open(os.path.join(MODEL_DIR, "model_config.json"), "w") as f:
    json.dump(config, f, indent=2)
print(" model_config.json saved")

# ============================================================
# CELL 9 — Plot Training Curves
# ============================================================
def plot_history(history):
    epochs = range(1, len(history) + 1)

    plt.figure(figsize=(14, 4))

    plt.subplot(1, 3, 1)
    plt.plot(epochs, [h['train_loss'] for h in history], '-bx', label='Train')
    plt.plot(epochs, [h['val_loss']   for h in history], '-rx', label='Val')
    plt.title('Loss'); plt.xlabel('Epoch'); plt.legend()

    plt.subplot(1, 3, 2)
    plt.plot(epochs, [h['val_acc'] for h in history], '-gx')
    plt.title('Val Accuracy'); plt.xlabel('Epoch')

    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=100)
    plt.show()
    print(" training_curves.png saved")

plot_history(history)

# ============================================================
# CELL 10 — Quick Prediction Test
# ============================================================
def predict_image(img, model):
    model.eval()
    xb = to_device(img.unsqueeze(0), device)
    with torch.no_grad():
        yb = model(xb)
    _, preds = torch.max(yb, dim=1)
    return train_ds.classes[preds[0].item()]

img, label = valid_ds[0]
pred = predict_image(img, model) 
print(f" Actual:    {valid_ds.classes[label]}")
print(f" Predicted: {pred}")
print(f" Match: {valid_ds.classes[label] == pred}")

# Final accuracy
final = evaluate(model, valid_dl)
print(f"\n Final Val Accuracy: {final['val_acc']*100:.2f}%")


