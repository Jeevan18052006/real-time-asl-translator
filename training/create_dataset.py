from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hand_landmarker_utils import create_hand_landmarker, extract_landmarks_from_frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a landmark dataset from ASL images.")
    parser.add_argument("--data-dir", default="data", help="Directory containing one folder per label.")
    parser.add_argument("--output", default="data.pickle", help="Output pickle path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    output_path = Path(args.output)

    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    data = []
    labels = []

    labels_list = sorted(
        item.name for item in data_dir.iterdir() if item.is_dir()
    )
    label_map = {label: index for index, label in enumerate(labels_list)}

    print("Label map:", label_map)

    with create_hand_landmarker() as hands:
        for label in labels_list:
            class_dir = data_dir / label
            for img_name in os.listdir(class_dir):
                image_path = class_dir / img_name
                img = cv2.imread(str(image_path))
                if img is None:
                    continue

                data_aux = extract_landmarks_from_frame(hands, img)
                if data_aux is None:
                    continue

                data.append(data_aux)
                labels.append(label_map[label])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as dataset_file:
        pickle.dump(
            {
                "data": np.asarray(data),
                "labels": np.asarray(labels),
                "label_map": label_map,
            },
            dataset_file,
        )

    print(f"Dataset created successfully: {output_path}")
    print(f"Total samples: {len(data)}")


if __name__ == "__main__":
    main()
