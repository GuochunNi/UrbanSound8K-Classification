"""Evaluate the locked winner and match all three systems to the original clip IDs."""
import json
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix

from audio_data import CACHE, MODELS, OUT, cached, dataset, digest, extract, project
from network import infer, restore

LABELS = list(range(10))
NAMES = ["Original CNN", "MFCC + SVM", "Improved CNN"]
FIELDS = ["precision", "recall", "f1-score"]


def selected():
    decision = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
    chosen = max(decision["trials"], key=lambda t: t["val_accuracy"])
    path = MODELS / (chosen["variant"] + ".pth")
    if chosen["variant"] != decision["winner"] or digest(path) != chosen["sha256"]:
        raise ValueError("Checkpoint differs from the validation decision.")
    return chosen, restore(path)


def aligned(frame, meta):
    if len(frame) != len(meta) or not frame.slice_file_name.is_unique:
        raise ValueError("Missing or duplicate predictions.")
    aligned_frame = frame.set_index("slice_file_name").loc[meta.slice_file_name]
    for col in ["fold", "classID"]:
        np.testing.assert_array_equal(aligned_frame[col], meta[col])
    if not aligned_frame.predicted_id.isin(LABELS).all():
        raise ValueError("Unexpected class index.")
    return aligned_frame.predicted_id.to_numpy()


def comparison(root, meta, new_predictions):
    base = root / "SVM/results"
    cnn = pd.concat([pd.read_csv(base / "cnn_train_validation_predictions.csv"),
                     pd.read_csv(root / "evaluation/predictions.csv")])
    svm = pd.read_csv(base / "svm_predictions.csv")
    classes = meta.groupby("classID")["class"].first().loc[LABELS].tolist()
    scores, reports = {}, {}
    for name, frame in zip(NAMES, [cnn, svm, new_predictions]):
        pred = aligned(frame, meta)
        correct = pred == meta.classID.to_numpy()
        tr, val, test = [mask.to_numpy() for mask in (meta.fold.le(8), meta.fold.eq(9), meta.fold.eq(10))]
        actual = meta.classID.to_numpy()[test]
        report = pd.DataFrame(classification_report(actual, pred[test], labels=LABELS, target_names=classes,
                              output_dict=True, zero_division=0)).T.drop("accuracy")
        report["support"] = report.support.astype(int)
        reports[name] = report.loc[classes, FIELDS].add_prefix(name + " ")
        scores[name] = [correct[tr].mean(), correct[val].mean(), correct[test].mean(),
                        *report.loc["macro avg", FIELDS].tolist()]
        if name == "Improved CNN":
            report.to_csv(OUT / "classification_report.csv", index_label="class")
            matrix = pd.DataFrame(confusion_matrix(actual, pred[test], labels=LABELS),
                                  index=classes, columns=classes)
            matrix.to_csv(OUT / "confusion_matrix.csv", index_label="true/predicted")
            matrix.div(matrix.sum(axis=1), axis=0).to_csv(OUT / "normalized_confusion_matrix.csv",
                                                        index_label="true/predicted")
            print(report.to_string(float_format="{:.5f}".format))
    table = pd.DataFrame(scores, index=["Training accuracy", "Validation accuracy", "Test accuracy",
                                        "Test macro precision", "Test macro recall", "Test macro F1"])
    baseline = pd.read_csv(base / "model_comparison.csv", index_col=0)
    np.testing.assert_allclose(table.iloc[:, :2], baseline.loc[table.index, ["CNN", "MFCC + SVM"]])
    table.to_csv(OUT / "model_comparison.csv", index_label="Metric")
    pd.concat(reports.values(), axis=1).to_csv(OUT / "per_class_comparison.csv", index_label="class")
    print(table.to_string(float_format="{:.5f}".format))
    return table


def evaluate(root):
    data, groups = dataset(root)
    chosen, model = selected()
    parts = []
    timings = {}
    for split, idx in groups.items():
        if split == "test":
            x, y = extract(data, idx, split)
        else:
            x, y = cached(data, idx, split)
        start = perf_counter()
        logits = infer(model, x)
        pred = logits.argmax(1)
        timings[split] = perf_counter() - start
        if split == "validation":
            np.testing.assert_allclose((pred == y).sum().item()/len(y), chosen["val_accuracy"])
        rows = data.annotations.iloc[idx][["slice_file_name", "fold", "classID", "class"]].copy()
        rows["predicted_id"] = pred.numpy()
        classes = data.annotations.groupby("classID")["class"].first()
        rows["predicted_class"] = rows.predicted_id.map(classes)
        rows["max_softmax"] = logits.softmax(1).amax(1).numpy()
        parts.append(rows)
        print(f"{split} | correct {(pred == y).sum().item()}/{len(idx)}")
    predictions = pd.concat(parts)
    predictions.to_csv(OUT / "predictions.csv", index=False)
    predictions[predictions.fold == 10].to_csv(OUT / "test_predictions.csv", index=False)
    table = comparison(root, data.annotations, predictions)
    summary = dict(checkpoint=chosen, metrics=table["Improved CNN"].to_dict(),
                   inference_seconds=timings, extraction_seconds={
                       k: torch.load(CACHE / f"{k}.pt", weights_only=True)["extraction_seconds"] for k in groups})
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    evaluate(project())
