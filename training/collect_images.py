from __future__ import annotations

import argparse
from pathlib import Path

import cv2


LABELS = [
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "G",
    "H",
    "I",
    "J",
    "K",
    "L",
    "M",
    "N",
    "O",
    "P",
    "Q",
    "R",
    "S",
    "T",
    "U",
    "V",
    "W",
    "X",
    "Y",
    "Z",
    "SPACE",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect webcam images for ASL signs.")
    parser.add_argument("--data-dir", default="data", help="Directory where sign folders are stored.")
    parser.add_argument("--camera", type=int, default=0, help="Camera index to use.")
    parser.add_argument("--samples", type=int, default=100, help="Images to capture per label.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}.")

    try:
        for label in LABELS:
            class_dir = data_dir / label
            class_dir.mkdir(parents=True, exist_ok=True)

            print(f"\nCollecting data for sign {label}")
            print("Press SPACE to save a frame, N to skip this label, or ESC to quit.")

            counter = 0
            while counter < args.samples:
                ret, frame = cap.read()
                if not ret:
                    continue

                frame = cv2.flip(frame, 1)
                preview = frame.copy()
                cv2.putText(
                    preview,
                    f"Sign: {label} | Saved: {counter}/{args.samples}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 0),
                    2,
                )
                cv2.putText(
                    preview,
                    "SPACE: capture  N: next label  ESC: quit",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )
                cv2.imshow("ASL Data Collection", preview)

                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    return
                if key in (ord("n"), ord("N")):
                    break
                if key == 32:
                    output_path = class_dir / f"{counter}.jpg"
                    cv2.imwrite(str(output_path), frame)
                    counter += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
