"""Check the saved pipeline, feature splits and results without fitting any model."""
import joblib
import numpy as np
import pandas as pd
from features import HERE, SPLITS, arguments, load_project, mfcc_dataset, extract
from fit_svm import OUT, load_features


def verify(project):
    ds, groups = mfcc_dataset(load_project(project))
    data = ds.annotations
    predictions = pd.read_csv(OUT / "svm_predictions.csv").set_index("slice_file_name")
    pipeline = joblib.load(HERE / "mfcc_svm.joblib")
    grid = pd.read_csv(OUT / "validation_grid.csv")
    winner = grid.loc[grid.validation_accuracy.idxmax()]
    assert len(grid) == 25 and not grid.duplicated(["C", "gamma"]).any()
    assert pipeline["svm"].C == winner.C and pipeline["svm"].gamma == winner.gamma
    for name, (n, folds) in SPLITS.items():
        rows = data[data.fold.isin(folds)]
        if not (HERE / "features" / f"{name}.npz").exists():
            extract(ds, groups[name], name)
        X, y, _ = load_features(name, rows)
        assert X.shape == (n, 80)
        if name == "train":
            scaler = pipeline["scaler"]
            assert scaler.n_samples_seen_ == n
            np.testing.assert_allclose(scaler.mean_, X.mean(axis=0, dtype=np.float64))
            np.testing.assert_allclose(scaler.var_, X.var(axis=0, dtype=np.float64))
        pred = pipeline.predict(X)
        np.testing.assert_array_equal(pred, predictions.loc[rows.slice_file_name].predicted_id)
        if name == "validation":
            np.testing.assert_allclose((y == pred).mean(), winner.validation_accuracy)
        print(name, X.shape, int((y == pred).sum()), "correct")
    matrix = pd.read_csv(OUT / "confusion_matrix.csv", index_col=0).to_numpy()
    norm = pd.read_csv(OUT / "normalized_confusion_matrix.csv", index_col=0).to_numpy()
    check = np.zeros((10, 10), dtype=int)
    np.add.at(check, (y, pred), 1)
    np.testing.assert_array_equal(matrix, check)
    np.testing.assert_allclose(norm, check / check.sum(axis=1, keepdims=True))
    hits = np.diag(check)
    scores = np.stack([hits / check.sum(0), hits / check.sum(1),
                       2 * hits / (check.sum(0) + check.sum(1))], axis=1)
    report = pd.read_csv(OUT / "classification_report.csv", index_col=0)
    np.testing.assert_allclose(scores, report.iloc[:10, :3])
    np.testing.assert_allclose(scores.mean(0), report.loc["macro avg"].iloc[:3])
    print("Saved scaler, winner, predictions, matrices and scores verified.")


if __name__ == "__main__":
    verify(arguments())
