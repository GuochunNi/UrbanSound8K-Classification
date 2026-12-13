"""Select an RBF SVM by fold 9 accuracy, freeze the pipeline, then score fold 10."""
import json
from itertools import product
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from features import HERE, FEATURE_NAMES, arguments, extract, load_project, mfcc_dataset

C_GRID = (0.1, 1, 10, 100, 1000)
GAMMA_GRID = (0.0005, 0.002, 0.005, 0.0125, 0.05)
OUT = HERE / "results"


def load_features(split, rows):
    with np.load(HERE / "features" / f"{split}.npz") as f:
        X, y = f["X"], f["y"]
        if (not np.array_equal(f["filename"], rows.slice_file_name)
                or not np.array_equal(f["fold"], rows.fold)
                or not np.array_equal(y, rows.classID)
                or not np.array_equal(f["columns"], FEATURE_NAMES)
                or X.shape != (len(rows), 80) or not np.isfinite(X).all()):
            raise ValueError(f"Invalid {split} cache. Run features.py again.")
        return X, y, float(f["seconds"])


def select_model(X, y, X_val, y_val):
    best, best_score, trials = None, -1, []
    start = perf_counter()
    for c, gamma in product(C_GRID, GAMMA_GRID):
        pipeline = Pipeline([("scaler", StandardScaler()),
                             ("svm", SVC(kernel="rbf", C=c, gamma=gamma, cache_size=512))])
        clock = perf_counter()
        pipeline.fit(X, y)
        fit_seconds = perf_counter() - clock
        pred = pipeline.predict(X_val)
        score = accuracy_score(y_val, pred)
        trial = dict(C=c, gamma=gamma, validation_accuracy=score,
                     validation_macro_f1=f1_score(y_val, pred, average="macro"),
                     fit_seconds=fit_seconds)
        trials.append(trial)
        print(f"C={c:g} gamma={gamma:g} val_acc={score:.4%} fit={fit_seconds:.2f}s", flush=True)
        # The ascending grid keeps lower C, then lower gamma on exact ties.
        if score > best_score:
            best_score, best, winner = score, pipeline, trial
    search_seconds = perf_counter() - start
    pd.DataFrame(trials).to_csv(OUT / "validation_grid.csv", index=False)
    return best, winner, search_seconds


def main(root):
    train = load_project(root)
    data, groups = mfcc_dataset(train)
    OUT.mkdir(exist_ok=True)
    rows = {s: data.annotations.iloc[idx][["slice_file_name", "fold", "classID", "class"]].copy()
            for s, idx in groups.items()}
    X, y, t_train = load_features("train", rows["train"])
    Xv, yv, t_val = load_features("validation", rows["validation"])
    best, winner, search_seconds = select_model(X, y, Xv, yv)
    if best["scaler"].n_samples_seen_ != len(y):
        raise ValueError("Unexpected scaler sample count.")
    joblib.dump(best, HERE / "mfcc_svm.joblib", compress=3)
    print("Locked pipeline", winner, flush=True)
    best = joblib.load(HERE / "mfcc_svm.joblib")
    # No validation refit. Only the saved winner sees test features.
    Xt, yt, t_test = extract(data, groups["test"], "test")
    summary = dict(selected=winner, search_seconds=search_seconds,
                   feature_seconds=dict(train=t_train, validation=t_val, test=t_test))
    for name, features, labels in [("train", X, y), ("validation", Xv, yv), ("test", Xt, yt)]:
        pred = best.predict(features)
        rows[name]["predicted_id"] = pred
        summary[name + "_accuracy"] = accuracy_score(labels, pred)
    classes = data.annotations.set_index("classID")["class"].to_dict()
    predictions = pd.concat(rows.values())
    predictions["predicted_class"] = predictions.predicted_id.map(classes)
    predictions.to_csv(OUT / "svm_predictions.csv", index=False)
    (OUT / "run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(arguments())
