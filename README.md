# Cittilenz AI Module

FastAPI service for detecting civic issues from uploaded images.

This project combines:

- `YOLO` for object detection
- `MobileNetV2` for image classification
- `FastAPI` for serving predictions through an API

The API currently predicts one of these issue classes:

- `pothole`
- `road_damage`
- `garbage`
- `road_sign`

## How It Works

When an image is uploaded, the service:

1. Runs YOLO to detect regions of interest.
2. Crops each detected region and classifies it with MobileNetV2.
3. Combines YOLO confidence and MobileNet confidence to choose the best result.
4. Falls back to full-image classification if no valid detection is found.

## Project Structure

```text
.
├── ai_server.py           # FastAPI app and prediction pipeline
├── mobilenet_model.pth    # Trained MobileNetV2 weights
├── models/
│   └── yolo/
│       └── best.pt        # Trained YOLO weights
├── requirements.txt
└── README.md
```

## Requirements

- Python 3
- Model files present in:
  - `mobilenet_model.pth`
  - `models/yolo/best.pt`

## Installation

```bash
pip install -r requirements.txt
```

## Run Locally

Start the API server with:

```bash
uvicorn ai_server:app --reload
```

## Render Deployment

Use this start command on Render:

```bash
uvicorn ai_server:app --host 0.0.0.0 --port $PORT
```

Use this health check path:

```text
/health
```

For the AI service, keep a single worker so the models load only once per process.

If you want to reduce free-tier cold starts, point your uptime monitor to:

```text
https://cittilenz-ai-model.onrender.com/health
```

Ping `/health`, not `/predict`.

Once the server is running, open:

- Swagger UI: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- ReDoc: [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)

## API

### `POST /predict`

Accepts an uploaded image file and returns the predicted issue type with confidence.

#### Request

Form data:

- `file`: image file

#### Example cURL

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -F "file=@sample.jpg"
```

#### Example Response

```json
{
  "issue": "pothole",
  "confidence": 0.72
}
```

### `GET /health`

Lightweight endpoint for Render health checks and external uptime pingers.

#### Example Response

```json
{
  "status": "ok"
}
```

## Tech Stack

- FastAPI
- Uvicorn
- PyTorch
- Torchvision
- Ultralytics YOLO
- OpenCV
- Pillow
- NumPy

## Notes

- Confidence in the API response is rounded to 2 decimal places.
- The service loads both models at startup, so the first run depends on the model files being available locally.
- Warm requests are much faster than cold starts because the models are reused after startup.
