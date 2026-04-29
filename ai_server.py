import torch
import torch.nn as nn
from fastapi import FastAPI, File, UploadFile
from PIL import Image
from torchvision import models, transforms
from ultralytics import YOLO
import cv2
import numpy as np
import io

app = FastAPI()

# ----------------------------
# Load YOLO once at startup
# ----------------------------

yolo_model = YOLO("models/yolo/best.pt")

# ----------------------------
# MobileNet classes
# ----------------------------

classes = ['pothole', 'road_damage', 'garbage', 'road_sign']

# ----------------------------
# Load MobileNet once at startup
# ----------------------------

mobilenet = models.mobilenet_v2(weights=None)

mobilenet.classifier[1] = nn.Linear(
    mobilenet.last_channel,
    len(classes)
)

mobilenet.load_state_dict(
    torch.load("mobilenet_model.pth", map_location="cpu")
)

mobilenet.eval()

# ----------------------------
# Transform
# ----------------------------

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])


# ============================
# Prediction function
# ============================

def predict_issue(image):

    results = yolo_model(image, verbose=False)
    img = None

    best_score = 0
    final_prediction = None

    for result in results:

        if result.boxes is None or len(result.boxes.xyxy) == 0:
            continue

        if img is None:
            img = np.array(image)
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        boxes = result.boxes.xyxy
        classes_yolo = result.boxes.cls
        confidences = result.boxes.conf

        for box, cls, conf in zip(boxes, classes_yolo, confidences):

            x1, y1, x2, y2 = map(int, box)

            yolo_class = yolo_model.names[int(cls)]
            yolo_conf = float(conf)

            width = x2 - x1
            height = y2 - y1

            if width < 40 or height < 40:
                continue

            crop = img[y1:y2, x1:x2]

            crop_pil = Image.fromarray(
                cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            )

            input_tensor = transform(crop_pil).unsqueeze(0)

            with torch.inference_mode():

                outputs = mobilenet(input_tensor)

                probs = torch.softmax(outputs, dim=1)

                mobilenet_conf, predicted = torch.max(probs,1)

            mobilenet_class = classes[predicted.item()]
            mobilenet_conf = float(mobilenet_conf)

            combined = (yolo_conf*0.7)+(mobilenet_conf*0.3)

            if yolo_class == mobilenet_class:
                score = combined + 0.2
                pred = yolo_class
            else:
                score = combined
                pred = yolo_class

            if score > best_score:
                best_score = score
                final_prediction = pred

    if final_prediction is None:

        input_tensor = transform(image).unsqueeze(0)

        with torch.inference_mode():

            outputs = mobilenet(input_tensor)

            probs = torch.softmax(outputs, dim=1)

            conf, pred = torch.max(probs,1)

        final_prediction = classes[pred.item()]
        best_score = float(conf)

    return final_prediction, best_score


# ============================
# API endpoint
# ============================

@app.get("/health")
async def health():

    return {"status": "ok"}


@app.post("/predict")

async def predict(file: UploadFile = File(...)):

    image_bytes = await file.read()

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    issue, conf = predict_issue(image)

    return {
        "issue": issue,
        "confidence": round(conf,2)
    }
