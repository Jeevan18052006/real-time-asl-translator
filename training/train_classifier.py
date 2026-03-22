from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the ASL classifier model.")
    parser.add_argument("--dataset", default="data.pickle", help="Input dataset pickle path.")
    parser.add_argument("--output", default="model.p", help="Output model path.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Fraction of data reserved for testing.")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed for reproducible training.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_path = Path(args.dataset)
    output_path = Path(args.output)

    with dataset_path.open("rb") as dataset_file:
        data_dict = pickle.load(dataset_file)

    data = np.asarray(data_dict["data"])
    labels = np.asarray(data_dict["labels"])

    x_train, x_test, y_train, y_test = train_test_split(
        data,
        labels,
        test_size=args.test_size,
        shuffle=True,
        stratify=labels if len(np.unique(labels)) > 1 else None,
        random_state=args.random_state,
    )

    model = RandomForestClassifier(random_state=args.random_state)
    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as model_file:
        pickle.dump({"model": model}, model_file)

    print(f"Model trained successfully: {output_path}")
    print(f"Validation accuracy: {accuracy * 100:.2f}%")


if __name__ == "__main__":
    main()
