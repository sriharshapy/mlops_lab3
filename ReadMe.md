# Updates

## Model Serving Enhancement
- Added **FastAPI** integration for serving the trained Iris classification model
- Implemented two main endpoints:
  1. **`/predict`**: POST endpoint for making predictions on iris flower species
  2. **`/docs`**: Interactive Swagger UI for API documentation and testing
- Model is automatically trained on startup if not present
- Server runs on port 8000 with uvicorn

## API Features
- **Prediction Endpoint**: Accepts sepal and petal measurements, returns predicted species with confidence score
- **Automatic Documentation**: Swagger UI provides interactive API testing interface
- **Pydantic Validation**: Input validation for all API requests

---

# Running Instructions

## Option 1: Run with Docker (Recommended)

### Build the Docker image:
```bash
docker build -t iris-model-api:v1 .
```

### Run the container:
```bash
docker run -p 8000:8000 iris-model-api:v1
```

## Option 2: Run Locally

### Install dependencies:
```bash
pip install -r src/requirements.txt
```

### Run the application:
```bash
python src/main.py
```

## Accessing the API

Once running, access:
- **Swagger UI**: http://localhost:8000/docs
- **Prediction API**: http://localhost:8000/predict (POST request)
- **Root Info**: http://localhost:8000/

## Example API Request

```json
POST http://localhost:8000/predict
Content-Type: application/json

{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
```

## Example Response

```json
{
  "predicted_class": 0,
  "predicted_species": "setosa",
  "confidence": 0.98
}
```
