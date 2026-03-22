from __future__ import annotations

from pathlib import Path

import mediapipe as mp
import numpy as np


MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"


def create_hand_landmarker(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    *,
    num_hands: int = 1,
):
    resolved_model_path = Path(model_path)
    if not resolved_model_path.exists():
        raise FileNotFoundError(
            f"Hand landmarker model not found: {resolved_model_path}. "
            f"Download it from {MODEL_URL}"
        )

    base_options = mp.tasks.BaseOptions(model_asset_path=str(resolved_model_path))
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=num_hands,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def extract_landmarks_from_frame(landmarker, frame: np.ndarray) -> list[float] | None:
    rgb_frame = frame[:, :, ::-1]
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = landmarker.detect(mp_image)

    if not result.hand_landmarks:
        return None

    data_aux: list[float] = []
    for landmark in result.hand_landmarks[0]:
        data_aux.append(float(landmark.x))
        data_aux.append(float(landmark.y))

    if len(data_aux) != 42:
        return None

    return data_aux
