"""
MNIST Digit Predictor - FastAPI Backend (PyTorch 28×28)
Loads a PyTorch CNN model and serves predictions.
Run with: uvicorn backend:app --host 0.0.0.0 --port 8000 --reload
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List

# ---------------------------------------------------------------------------
# CNN Model (must match train_model.py architecture)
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
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout_conv = nn.Dropout2d(0.25)
        self.dropout_fc = nn.Dropout(0.5)
        self.fc1 = nn.Linear(128 * 3 * 3, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.dropout_conv(x)
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = self.dropout_conv(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout_fc(x)
        x = self.fc2(x)
        return x


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(title="MNIST Digit Predictor API (PyTorch 28×28)")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "mnist_model.pt")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = None
normalize_mean = 0.1307
normalize_std = 0.3081


@app.on_event("startup")
def load_model():
    global model, normalize_mean, normalize_std
    if not os.path.exists(MODEL_PATH):
        print(f"WARNING: Model file not found at {MODEL_PATH}")
        print("Run train_model.py first to generate the model.")
        return

    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    model = MNISTCNN().to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    normalize_mean = checkpoint.get("normalize_mean", 0.1307)
    normalize_std = checkpoint.get("normalize_std", 0.3081)

    print(f"Model loaded. Device: {DEVICE}")
    print(f"  Input: {checkpoint.get('input_shape', (1, 28, 28))}")
    print(f"  Test accuracy: {checkpoint.get('test_accuracy', 'N/A')}%")


class ImageData(BaseModel):
    pixels: List[float]  # Flattened 28×28 pixel values [0, 255], length 784


class PredictionResponse(BaseModel):
    prediction: int
    confidence: float
    probabilities: List[float]


@app.get("/")
def root():
    return {"message": "MNIST Digit Predictor API", "status": "running"}


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "device": str(DEVICE),
        "input_shape": [1, 28, 28],
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(data: ImageData):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    pixels = np.array(data.pixels, dtype=np.float32)

    # Validate input size
    if len(pixels) == 64:
        # Legacy 8×8 input — upsample to 28×28
        small = pixels.reshape(8, 8) / 255.0
        img = np.zeros((28, 28), dtype=np.float32)
        for i in range(8):
            for j in range(8):
                bi, bj = i * 3 + i // 2, j * 3 + j // 2
                if bi < 24 and bj < 24:
                    val = small[i, j]
                    img[bi:bi+4, bj:bj+4] = val
        pixels_28 = img * 255.0
    elif len(pixels) == 784:
        pixels_28 = pixels
    else:
        raise HTTPException(
            status_code=400,
            detail=f"Expected 784 pixels (28×28), got {len(pixels)}",
        )

    # Reshape to 28×28 and normalize [0,255] -> [0,1] -> standardized
    img = pixels_28.reshape(28, 28).astype(np.float32) / 255.0
    img = (img - normalize_mean) / normalize_std

    # Convert to PyTorch tensor: (1, 1, 28, 28)
    tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).to(DEVICE)

    # Inference
    with torch.no_grad():
        output = model(tensor)
        probs = F.softmax(output, dim=1).cpu().numpy()[0]

    prediction = int(np.argmax(probs))
    confidence = float(probs[prediction])

    return PredictionResponse(
        prediction=prediction,
        confidence=round(confidence, 4),
        probabilities=[round(float(p), 4) for p in probs],
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
