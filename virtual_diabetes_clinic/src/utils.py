import os
import json
import joblib
from typing import Tuple, Dict, Any

def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)

def save_json(path: str, obj: Dict[str, Any]) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True)

def load_json(path: str) -> Dict[str, Any]:
    with open(path) as f:
        return json.load(f)

def save_model(model_dir: str, model) -> None:
    ensure_dir(model_dir)
    joblib.dump(model, os.path.join(model_dir, "model.pkl"))

def load_model(model_dir: str):
    pkl = os.path.join(model_dir, "model.pkl")
    if not os.path.exists(pkl):
        raise FileNotFoundError(f"model.pkl not found in {model_dir}")
    return joblib.load(pkl)
