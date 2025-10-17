# Virtual Diabetes Clinic — Triage ML Service

Small ML service predicting short-term diabetes progression risk using the public `sklearn.datasets.load_diabetes` dataset.

## Endpoints

- `GET /health` → `{"status":"ok","model_version":"v0.x"}`
- `POST /predict` body:
```
{
  "age": 0.02, "sex": -0.044, "bmi": 0.06, "bp": -0.03,
  "s1": -0.02, "s2": 0.03, "s3": -0.02, "s4": 0.02,
  "s5": 0.02, "s6": -0.001
}
```
Response (v0.1): `{"prediction": <float>, "model_version":"v0.1"}`  
Response (v0.2): `{"prediction": <float>, "high_risk": <bool>, "risk_threshold": 100.0, "model_version":"v0.2"}`

## Train locally
```
python -m src.train
```

## Build & Run
```
# v0.1
docker build -t diabetes:v0.1 --build-arg VERSION_DIR=versions/v0.1 --build-arg MODEL_VERSION=v0.1 .
docker run --rm -p 8000:8000 diabetes:v0.1

# v0.2
docker build -t diabetes:v0.2 --build-arg VERSION_DIR=versions/v0.2 --build-arg MODEL_VERSION=v0.2 .
docker run --rm -p 8001:8000 diabetes:v0.2
```
