"""
MNIST Digit Classifier - PyTorch 28×28 CNN Training
Trains a convolutional neural network on the full MNIST dataset
with data augmentation for robust canvas-drawing recognition.

Run on your machine: python train_model.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import numpy as np
import os

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BATCH_SIZE = 128
EPOCHS = 15
LEARNING_RATE = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SAVE_DIR = os.path.dirname(os.path.abspath(__file__))

print(f"Device: {DEVICE}")

# ---------------------------------------------------------------------------
# 1. Load MNIST with data augmentation (for robust canvas recognition)
# ---------------------------------------------------------------------------
train_transform = transforms.Compose([
    transforms.RandomRotation(degrees=15),        # simulate tilted drawing
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),  # off-center
    transforms.RandomAffine(degrees=0, scale=(0.8, 1.2)),       # size variation
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),   # MNIST mean/std
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),
])

print("Loading MNIST 28×28 dataset...")
full_train = datasets.MNIST(
    root="./data", train=True, download=True, transform=train_transform
)
test_set = datasets.MNIST(
    root="./data", train=False, download=True, transform=test_transform
)

# Keep a clean validation set (no augmentation) for accurate eval
train_set, val_set = random_split(full_train, [55000, 5000])
# Override val_set transform to test_transform
val_set.dataset.transform = test_transform  # applies to underlying dataset

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)

print(f"Train: {len(train_set)}, Val: {len(val_set)}, Test: {len(test_set)}")

# ---------------------------------------------------------------------------
# 2. CNN Model
# ---------------------------------------------------------------------------
class MNISTCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        self.pool = nn.MaxPool2d(2, 2)           # 28 -> 14 -> 7 -> 3
        self.dropout_conv = nn.Dropout2d(0.25)
        self.dropout_fc = nn.Dropout(0.5)

        # After 3 poolings: 128 channels × 3 × 3 = 1152
        self.fc1 = nn.Linear(128 * 3 * 3, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))   # 28 -> 14
        x = self.pool(F.relu(self.bn2(self.conv2(x))))   # 14 -> 7
        x = self.dropout_conv(x)
        x = self.pool(F.relu(self.bn3(self.conv3(x))))   # 7 -> 3
        x = self.dropout_conv(x)

        x = x.view(x.size(0), -1)                         # flatten
        x = F.relu(self.fc1(x))
        x = self.dropout_fc(x)
        x = self.fc2(x)
        return x


model = MNISTCNN().to(DEVICE)
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

# ---------------------------------------------------------------------------
# 3. Training loop
# ---------------------------------------------------------------------------
best_val_acc = 0.0

for epoch in range(1, EPOCHS + 1):
    # --- Train ---
    model.train()
    train_loss = 0.0
    for data, target in train_loader:
        data, target = data.to(DEVICE), target.to(DEVICE)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * data.size(0)

    scheduler.step()
    train_loss /= len(train_loader.dataset)

    # --- Validate ---
    model.eval()
    val_loss = 0.0
    correct = 0
    with torch.no_grad():
        for data, target in val_loader:
            data, target = data.to(DEVICE), target.to(DEVICE)
            output = model(data)
            val_loss += criterion(output, target).item() * data.size(0)
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()

    val_loss /= len(val_loader.dataset)
    val_acc = 100.0 * correct / len(val_loader.dataset)

    print(f"Epoch {epoch:2d}/{EPOCHS} | "
          f"Train Loss: {train_loss:.4f} | "
          f"Val Loss: {val_loss:.4f} | "
          f"Val Acc: {val_acc:.2f}%")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), os.path.join(SAVE_DIR, "mnist_model.pt"))

# ---------------------------------------------------------------------------
# 4. Test evaluation
# ---------------------------------------------------------------------------
print(f"\nBest val accuracy: {best_val_acc:.2f}%")

# Load best model for testing
model.load_state_dict(torch.load(os.path.join(SAVE_DIR, "mnist_model.pt")))
model.eval()

test_correct = 0
test_total = 0
class_correct = [0] * 10
class_total = [0] * 10

with torch.no_grad():
    for data, target in test_loader:
        data, target = data.to(DEVICE), target.to(DEVICE)
        output = model(data)
        pred = output.argmax(dim=1)
        test_correct += pred.eq(target).sum().item()
        test_total += target.size(0)
        for i in range(len(pred)):
            label = target[i].item()
            class_correct[label] += (pred[i] == label).item()
            class_total[label] += 1

test_acc = 100.0 * test_correct / test_total
print(f"Test Accuracy: {test_acc:.2f}%")
print("\nPer-class accuracy:")
for i in range(10):
    print(f"  Digit {i}: {100.0 * class_correct[i] / class_total[i]:.2f}%")

# ---------------------------------------------------------------------------
# 5. Save final model + metadata
# ---------------------------------------------------------------------------
save_path = os.path.join(SAVE_DIR, "mnist_model.pt")
torch.save({
    "model_state_dict": model.state_dict(),
    "input_shape": (1, 28, 28),
    "num_classes": 10,
    "test_accuracy": test_acc,
    "normalize_mean": 0.1307,
    "normalize_std": 0.3081,
}, save_path)

print(f"\nModel saved to: {save_path}")
print("Done! Run the backend with:  uvicorn backend:app --port 8000 --reload")
