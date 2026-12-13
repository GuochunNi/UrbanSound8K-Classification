"""Audit the saved decisions, predictions, statistics and metrics. No fitting."""
import json
import numpy as np
import pandas as pd
import torch

from audio_data import CACHE, MODELS, OUT, cached, dataset, digest, extract, project
from evaluate_improved import aligned, selected
from network import infer


def verify(root):
    data, groups = dataset(root)
    decision = json.loads((OUT / "selection.json").read_text())
    for trial in decision["trials"]:
        name = trial["variant"]
        assert digest(MODELS / (name + ".pth")) == trial["sha256"]
        history = pd.read_csv(OUT / (name + "_history.csv"))
        assert trial["epoch"] == history.loc[history.val_accuracy.idxmax(), "epoch"]
        np.testing.assert_allclose(trial["val_accuracy"], history.val_accuracy.max())
    _, model = selected()
    stored = aligned(pd.read_csv(OUT / "predictions.csv"), data.annotations)
    scores = []
    for split, idx in groups.items():
        loader = cached if (CACHE / f"{split}.pt").exists() else extract
        x, y = loader(data, idx, split)
        if split == "train":
            # Accumulate the independent reference in float64 to avoid float32 reduction error.
            ref = x.double()
            torch.testing.assert_close(model.mean, ref.mean(dim=(0, 1, 3), keepdim=True).float())
            torch.testing.assert_close(model.std, ref.std(dim=(0, 1, 3), keepdim=True, correction=0).float())
        pred = infer(model, x).argmax(1).numpy()
        np.testing.assert_array_equal(pred, stored[idx])
        scores.append((pred == y.numpy()).mean())
    cm = np.zeros((10, 10), dtype=int)
    np.add.at(cm, (y.numpy(), pred), 1)
    tp = cm.diagonal()
    n, p = cm.sum(1), cm.sum(0)
    stat = np.column_stack([tp/p, tp/n, 2*tp/(n+p)])
    for file, expected in [("confusion_matrix", cm), ("normalized_confusion_matrix", cm/n[:, None])]:
        np.testing.assert_allclose(pd.read_csv(OUT / f"{file}.csv", index_col=0), expected)
    report = pd.read_csv(OUT / "classification_report.csv", index_col=0)
    np.testing.assert_allclose(report.iloc[:10, :3], stat)
    table = pd.read_csv(OUT / "model_comparison.csv", index_col=0)
    np.testing.assert_allclose(table["Improved CNN"], scores + stat.mean(0).tolist())
    print("Verified split alignment, both checkpoints, training-only normalization, all predictions and metrics.")
    print("Improved CNN minus baselines in percentage points")
    print(table.iloc[:, :2].rsub(table["Improved CNN"], axis=0)*100)


if __name__ == "__main__":
    verify(project())
