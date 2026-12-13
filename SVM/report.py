"""Compare matched predictions and regenerate figures without fitting a model."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from features import HERE, arguments, SPLITS, load_project
from figures import bars, comparison_table, confusion

OUT = HERE / "results"
FIELDS = ["precision", "recall", "f1-score"]


def matched(metadata, predictions):
    if not predictions.slice_file_name.is_unique or len(predictions) != len(metadata):
        raise ValueError("Prediction count or sample IDs do not match metadata.")
    joined = predictions.set_index("slice_file_name").loc[metadata.slice_file_name]
    for col in ("fold", "classID"):
        np.testing.assert_array_equal(joined[col], metadata[col])
    if not joined.predicted_id.isin(range(10)).all():
        raise ValueError("Invalid predicted class.")
    return joined.reset_index()


def main(root):
    meta = pd.read_csv(load_project(root).DATASET_DIR / "metadata/UrbanSound8K.csv")
    names = meta.groupby("classID")["class"].first().loc[range(10)].tolist()
    cnn_dir = root / "evaluation"
    cnn = matched(meta, pd.concat([pd.read_csv(OUT / "cnn_train_validation_predictions.csv"),
                                   pd.read_csv(cnn_dir / "predictions.csv")]))
    svm = matched(meta, pd.read_csv(OUT / "svm_predictions.csv"))
    summary = json.loads((OUT / "run.json").read_text(encoding="utf-8"))
    metrics, by_class = {}, {}
    for label, frame in [("CNN", cnn), ("MFCC + SVM", svm)]:
        scores = []
        for size, folds in SPLITS.values():
            subset = frame[frame.fold.isin(folds)]
            if len(subset) != size:
                raise ValueError("Inconsistent fold sizes.")
            scores.append(subset.classID.eq(subset.predicted_id).mean())
        test = frame[frame.fold == 10]
        y, pred = test.classID, test.predicted_id
        report = pd.DataFrame(classification_report(y, pred, labels=range(10), target_names=names,
                              zero_division=0, output_dict=True)).T.drop("accuracy")
        report["support"] = report.support.astype(int)
        by_class[label] = report.loc[names, FIELDS]
        metrics[label] = scores + report.loc["macro avg", FIELDS].tolist()
        cm = pd.DataFrame(confusion_matrix(y, pred, labels=range(10)), index=names, columns=names)
        if label == "CNN":
            saved = pd.read_csv(cnn_dir / "classification_report.csv", index_col=0)
            np.testing.assert_allclose(saved.loc[names + ["macro_avg"], ["precision", "recall", "f1"]],
                                       report.loc[names + ["macro avg"], FIELDS], atol=1e-8)
            np.testing.assert_array_equal(cm, pd.read_csv(cnn_dir / "confusion_matrix.csv", index_col=0))
            history = pd.read_csv(root / "training_history.csv")
            np.testing.assert_allclose(scores[1], history.val_accuracy.max())
            continue
        np.testing.assert_allclose(scores, [summary[s + "_accuracy"] for s in SPLITS])
        report.to_csv(OUT / "classification_report.csv", index_label="class")
        print(report.to_string(float_format="{:.6f}".format))
        norm = cm.div(cm.sum(axis=1), axis=0)
        np.testing.assert_allclose(norm.sum(axis=1), 1)
        for filename, matrix in [("confusion_matrix", cm), ("normalized_confusion_matrix", norm)]:
            matrix.to_csv(OUT / f"{filename}.csv", index_label="true/predicted")
            confusion(matrix, filename.startswith("normalized"))
        test.to_csv(OUT / "test_predictions.csv", index=False)

    metrics = pd.DataFrame(metrics, index=["Training accuracy", "Validation accuracy", "Test accuracy",
                            "Test macro precision", "Test macro recall", "Test macro F1"])
    metrics["SVM minus CNN (pp)"] = (metrics["MFCC + SVM"] - metrics.CNN) * 100
    metrics.to_csv(OUT / "model_comparison.csv", index_label="Metric")
    pd.concat([df.add_prefix(model + " ") for model, df in by_class.items()], axis=1).to_csv(
        OUT / "per_class_comparison.csv", index_label="class")
    print(metrics.to_string(float_format="{:.6f}".format))
    bars(metrics.iloc[2:, :2].T)
    comparison_table(metrics)
    summary["metrics"] = metrics["MFCC + SVM"].to_dict()
    summary["training_time_seconds"] = summary["selected"]["fit_seconds"]
    summary["total_extraction_seconds"] = sum(summary["feature_seconds"].values())
    (OUT / "svm_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main(arguments())
