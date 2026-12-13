"""Audit the published Fold 10 tables without audio or third-party packages."""
import csv
import hashlib
import json
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "Improved_CNN/results"
PREDICTIONS = {
    "Original CNN": ROOT / "evaluation/predictions.csv",
    "MFCC + SVM": ROOT / "SVM/results/test_predictions.csv",
    "Improved CNN": RESULTS / "test_predictions.csv",
}


def audit(path):
    with path.with_name("confusion_matrix.csv").open(encoding="utf-8-sig") as f:
        table = csv.reader(f)
        labels = next(table)[1:]
        saved = {row[0]: list(map(int, row[1:])) for row in table}
    if len(set(labels)) != 10 or set(saved) != set(labels):
        raise ValueError(f"Invalid class labels in {path.parent}")

    counts = [[0] * 10 for _ in labels]
    truth = {}
    with path.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            name = row["slice_file_name"]
            i, j = int(row["classID"]), int(row["predicted_id"])
            if name in truth or row["fold"] != "10" or not (0 <= i < 10 and 0 <= j < 10):
                raise ValueError(f"Invalid test record for {name} in {path}")
            if (labels[i], labels[j]) != (row["class"], row["predicted_class"]):
                raise ValueError(f"Label mapping differs for {name} in {path}")
            truth[name] = labels[i]
            counts[i][j] += 1
    if len(truth) != 837 or counts != [saved[label] for label in labels]:
        raise ValueError(f"Test size or confusion matrix differs for {path}")

    hits = sum(row[i] for i, row in enumerate(counts))
    precision, recall, f1 = [], [], []
    for i, row in enumerate(counts):
        actual = sum(row)
        predicted = sum(other[i] for other in counts)
        precision.append(row[i] / predicted if predicted else 0)
        recall.append(row[i] / actual)
        f1.append(2 * row[i] / (actual + predicted))
    return truth, hits, {
        "Test accuracy": hits / len(truth),
        "Test macro precision": sum(precision) / 10,
        "Test macro recall": sum(recall) / 10,
        "Test macro F1": sum(f1) / 10,
    }


def main():
    with (RESULTS / "model_comparison.csv").open(encoding="utf-8-sig") as f:
        reference = {row["Metric"]: row for row in csv.DictReader(f)}
    first = None
    for model, path in PREDICTIONS.items():
        truth, hits, metrics = audit(path)
        if first is not None and truth != first:
            raise ValueError(f"Different clips or ground truth for {model}")
        first = truth
        for metric, value in metrics.items():
            if not isclose(value, float(reference[metric][model]), abs_tol=1e-10):
                raise ValueError(f"{model} differs on {metric}")
        print(f"{model:14} {hits}/837   " + "   ".join(f"{x:.2%}" for x in metrics.values()))

    selection = json.loads((RESULTS / "selection.json").read_text(encoding="utf-8"))
    for trial in selection["trials"]:
        path = RESULTS.parent / "models" / (trial["variant"] + ".pth")
        if hashlib.sha256(path.read_bytes()).hexdigest() != trial["sha256"]:
            raise ValueError(f"Checkpoint differs from the selection record: {path}")
    print("Verified aligned predictions, confusion matrices, accuracy, macro P/R/F1 and both improved CNN hashes.")


if __name__ == "__main__":
    main()
