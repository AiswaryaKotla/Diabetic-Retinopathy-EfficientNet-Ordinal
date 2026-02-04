from flask import Flask, render_template, request
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import cv2
import numpy as np
import os

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

device = torch.device("cpu")

STAGES = ["No_DR", "Mild", "Moderate", "Severe", "Proliferative_DR"]

# ---------------- MODEL ----------------
class OrdinalEfficientNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = models.efficientnet_b0(weights=None)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()
        self.ordinal_head = nn.Linear(in_features, 4)

    def forward(self, x):
        x = self.backbone(x)
        return self.ordinal_head(x)

model = OrdinalEfficientNet()
checkpoint = torch.load("ordinal_efficientnet_dr.pth", map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# ---------------- TRANSFORM ----------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# ---------------- PREPROCESSING ----------------
def preprocess_images(img_path):
    img = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(img_rgb, (5, 5), 0)
    blue = img_rgb[:, :, 2]
    clahe = cv2.createCLAHE(2.0, (8, 8)).apply(gray)

    h, w = gray.shape
    mask = np.zeros((h, w), np.uint8)
    cv2.circle(mask, (w // 2, h // 2), min(w, h) // 2 - 10, 255, -1)
    circular = cv2.bitwise_and(img_rgb, img_rgb, mask=mask)

    sharp = cv2.filter2D(
        img_rgb, -1, np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
    )

    outputs = {
        "Grayscale": gray,
        "Noise Reduced": blur,
        "Blue Channel": blue,
        "CLAHE": clahe,
        "Circular Crop": circular,
        "Sharpened": sharp
    }

    saved = {}
    for k, v in outputs.items():
        path = os.path.join(UPLOAD_FOLDER, f"{k.replace(' ','_')}.png")
        if len(v.shape) == 2:
            cv2.imwrite(path, v)
        else:
            cv2.imwrite(path, cv2.cvtColor(v, cv2.COLOR_RGB2BGR))
        saved[k] = path

    return saved

# ---------------- ROUTE ----------------
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    probs_dict = None
    images = None
    input_image = None

    if request.method == "POST":
        file = request.files["image"]
        img_path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(img_path)

        input_image = img_path
        images = preprocess_images(img_path)

        pil = Image.open(img_path).convert("RGB")
        x = transform(pil).unsqueeze(0)

        with torch.no_grad():
            logits = torch.sigmoid(model(x))[0].numpy()

        p = [
            1 - logits[0],
            logits[0] - logits[1],
            logits[1] - logits[2],
            logits[2] - logits[3],
            logits[3]
        ]

        p = np.clip(p, 0, 1)
        p = (p / np.sum(p)).tolist()

        probs_dict = dict(zip(STAGES, p))
        prediction = STAGES[np.argmax(p)]

    return render_template(
        "index.html",
        prediction=prediction,
        probs_dict=probs_dict,
        images=images,
        input_image=input_image
    )

@app.route("/about")
def about():
    return render_template("about.html")


if __name__ == "__main__":
    app.run(debug=True)

