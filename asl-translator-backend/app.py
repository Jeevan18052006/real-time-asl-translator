from __future__ import annotations

import base64
import os
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
from flask_cors import CORS
from flask import Flask, jsonify, request, send_from_directory


BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR.parent / "asl-translator-fronted"
MODEL_PATH = BASE_DIR / "model.p"
DATASET_PATH = BASE_DIR / "data.pickle"
PROJECT_ROOT = BASE_DIR.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hand_landmarker_utils import create_hand_landmarker, extract_landmarks_from_frame


def load_model() -> object:
    with MODEL_PATH.open("rb") as model_file:
        model_dict = pickle.load(model_file)
    return model_dict["model"]


def load_label_map() -> dict[int, str]:
    if DATASET_PATH.exists():
        with DATASET_PATH.open("rb") as dataset_file:
            data_dict = pickle.load(dataset_file)

        raw_label_map = data_dict.get("label_map")
        if isinstance(raw_label_map, dict):
            return {int(index): str(label) for label, index in raw_label_map.items()}

    return {
        0: "A",
        1: "B",
        2: "C",
        3: "D",
        4: "E",
        5: "F",
        6: "G",
        7: "H",
        8: "I",
        9: "J",
        10: "K",
        11: "L",
        12: "M",
        13: "N",
        14: "O",
        15: "P",
        16: "Q",
        17: "R",
        18: "S",
        19: "T",
        20: "U",
        21: "V",
        22: "W",
        23: "X",
        24: "Y",
        25: "Z",
        26: "SPACE",
    }


model = load_model()
labels_dict = load_label_map()
hand_landmarker = create_hand_landmarker()

app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="/static")
CORS(app)


def decode_request_image(image_data_url: str) -> np.ndarray | None:
    try:
        encoded_image = image_data_url.split(",", 1)[1]
        image_bytes = base64.b64decode(encoded_image)
    except (IndexError, ValueError):
        return None

    np_buffer = np.frombuffer(image_bytes, np.uint8)
    return cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)


def normalize_frame(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    max_width = 320
    if width <= max_width:
        return frame

    scale = max_width / float(width)
    resized_height = max(1, int(height * scale))
    return cv2.resize(frame, (max_width, resized_height), interpolation=cv2.INTER_AREA)


def extract_landmarks(frame: np.ndarray) -> list[float] | None:
    return extract_landmarks_from_frame(hand_landmarker, frame)


def predict_label(frame: np.ndarray) -> str | None:
    landmarks = extract_landmarks(frame)
    if landmarks is None:
        return None

    prediction = model.predict([np.asarray(landmarks)])[0]

    if isinstance(prediction, str):
        return prediction

    try:
        return labels_dict[int(prediction)]
    except (KeyError, TypeError, ValueError):
        return str(prediction)


@app.route("/")
def index() -> object:
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/predict", methods=["POST"])
def predict() -> object:
    payload = request.get_json(silent=True) or {}
    image_data_url = payload.get("image")

    if not image_data_url:
        return jsonify({"error": "Missing image payload."}), 400

    frame = decode_request_image(image_data_url)
    if frame is None:
        return jsonify({"error": "Invalid image payload."}), 400

    frame = normalize_frame(frame)

    predicted_text = predict_label(frame)
    if predicted_text is None:
        return jsonify({"text": "", "message": "No hand detected"})

    return jsonify({"text": predicted_text})


@app.route("/<path:path>")
def static_files(path: str) -> object:
    return send_from_directory(FRONTEND_DIR, path)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "").lower() in {"1", "true", "yes"}
    app.run(host="0.0.0.0", port=port, debug=debug)
