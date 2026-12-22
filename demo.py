"""Run the notebook's own loading and submission code on 40 small drawn images. No TensorFlow, no Kaggle account.

Each class gets its own flat colour, and a nearest-colour stand-in replaces the neural network. So this shows that
images, labels and submission rows stay aligned. It does not measure how well the real network classifies photos.
"""

import ast
import contextlib
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

NOTEBOOK = Path(__file__).resolve().parent / "cifar10-image-classification.ipynb"
WANTED = {"load_images", "load_test_images", "create_submission_file", "CLASS_LABELS", "CLASS_TO_INDEX"}


def notebook_code():
    """Execute only the wanted functions and constants of the notebook, unchanged."""
    space = {"np": np, "pd": pd, "cv2": cv2, "os": __import__("os"), "tqdm": lambda items, **_: items}
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] != "code" or source.lstrip().startswith(("!", "%")):
            continue
        body = [
            node for node in ast.parse(source).body
            if getattr(node, "name", None) in WANTED
            or isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in WANTED
        ]
        exec(compile(ast.Module(body=body, type_ignores=[]), str(NOTEBOOK), "exec"), space)
    return space


class NearestColour:
    """Stand-in for the trained network: scores each class by how close its colour is."""

    def fit(self, images, labels, classes):
        self.colours = np.stack([images[labels == index].mean(axis=(0, 1, 2)) for index in range(classes)])

    def predict(self, images):
        return -np.linalg.norm(images.mean(axis=(1, 2))[:, None] - self.colours[None], axis=2)


def main():
    code = notebook_code()
    classes = code["CLASS_LABELS"]
    random = np.random.default_rng(42)
    colours = random.permutation(np.linspace(20, 235, len(classes))).astype(int)
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)

        def draw(name, index):
            image = np.full((48, 48, 3), colours[index]) + random.integers(-8, 9, (48, 48, 3))
            cv2.imwrite(str(folder / f"{name}.png"), image.astype(np.uint8))

        train = [(number, number % len(classes)) for number in range(1, 21)]
        test = [(int(number), int(random.integers(len(classes)))) for number in random.permutation(range(101, 121))]
        for name, index in train + test:
            draw(name, index)

        frame = pd.DataFrame({"id": [f"{n}.png" for n, _ in train], "label": [classes[i] for _, i in train]})
        images, labels = code["load_images"](str(folder), frame)
        print(f"Loaded {len(images)} training images, resized to {images.shape[1]} x {images.shape[2]}")
        model = NearestColour()
        model.fit(images, labels, len(classes))

        sample = folder / "sampleSubmission.csv"
        pd.DataFrame({"id": [n for n, _ in test], "label": "cat"}).to_csv(sample, index=False)
        test_images = code["load_test_images"](str(folder), [n for n, _ in test])
        with contextlib.chdir(folder):  # a temporary folder, so your own submission.csv stays untouched
            code["create_submission_file"](model, test_images, "sampleSubmission.csv", "submission.csv")
            result = pd.read_csv("submission.csv")

    truth = [classes[index] for _, index in test]
    right = int((result["label"] == truth).sum())
    print("\n  id   drawn        written to submission.csv")
    for (number, _), drawn, written in list(zip(test, truth, result["label"]))[:5]:
        print(f"  {number}  {drawn:<11}  {written}")
    print(f"\nRows with the right id and class: {right} of {len(test)}")
    if right != len(test) or result["id"].tolist() != [n for n, _ in test]:
        sys.exit("FAILED: submission rows are not aligned with their images")
    print("OK: every submission row matches its image")


if __name__ == "__main__":
    main()
