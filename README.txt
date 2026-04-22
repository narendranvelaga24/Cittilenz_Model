Cittilenz AI Module

Install:

pip install -r requirements.txt

Run server:

uvicorn ai_server:app --reload

Open:

http://127.0.0.1:8000/docs

API:

POST /predict

Input:
image file

Output:
{
  "issue": "pothole",
  "confidence": 0.72
}