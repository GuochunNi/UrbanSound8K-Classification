"""Run beside lesson 09's train.py to evaluate cnn_best.pth on fold 10."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchaudio
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Subset

from cnn import CNNNetwork
from train import BATCH_SIZE, DATASET_DIR, MODEL_PATH, PROJECT_DIR, split_by_fold
from urbansounddataset import NUM_SAMPLES, SAMPLE_RATE, UrbanSoundDataset


def test_data():
    # Same CPU transform and waveform processing as lesson 09's train.py.
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=SAMPLE_RATE, n_fft=1024, hop_length=512, n_mels=64
    )
    dataset = UrbanSoundDataset(
        str(DATASET_DIR / "metadata" / "UrbanSound8K.csv"),
        str(DATASET_DIR / "audio"), mel, SAMPLE_RATE, NUM_SAMPLES, "cpu"
    )
    train, val, test = split_by_fold(dataset.annotations)
    print(f"Train (1-8) {len(train)} | Validation (9) {len(val)} | Test (10) {len(test)}")
    classes = dataset.annotations[["classID", "class"]].drop_duplicates().sort_values("classID")
    if classes.classID.tolist() != list(range(10)) or not classes["class"].is_unique:
        raise ValueError("Expected one distinct class name for every ID from 0 to 9.")
    samples = dataset.annotations.iloc[test][["slice_file_name", "fold", "classID", "class"]].copy()
    loader = DataLoader(Subset(dataset, test), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    return loader, samples, classes["class"].tolist()


@torch.inference_mode()
def predict(loader, device):
    model = CNNNetwork()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    model.to(device).eval()
    predictions, labels = [], []
    for step, (inputs, targets) in enumerate(loader, 1):
        logits = model(inputs.to(device))
        if not torch.isfinite(logits).all():
            raise ValueError(f"Non-finite model output in batch {step}.")
        predictions.extend(logits.argmax(dim=1).tolist())
        labels.extend(targets.tolist())
        if step % 5 == 0 or step == len(loader):
            print(f"Evaluated {len(labels)}/{len(loader.dataset)}", flush=True)
    return np.array(labels), np.array(predictions)


def metrics(actual, predicted, names):
    matrix = np.zeros((len(names), len(names)), dtype=int)
    np.add.at(matrix, (actual, predicted), 1)
    tp = matrix.diagonal()
    support, counts = matrix.sum(axis=1), matrix.sum(axis=0)
    # Undefined scores are zero. Macro-F1 averages the individual class F1s.
    report = pd.DataFrame({
        "precision": tp / np.maximum(counts, 1),
        "recall": tp / np.maximum(support, 1),
        "f1": 2 * tp / np.maximum(support + counts, 1),
        "support": support,
    }, index=names)
    report.loc["macro_avg"] = report.mean()
    report.loc["macro_avg", "support"] = support.sum()
    report["support"] = report.support.astype(int)
    return matrix, report, tp.sum() / matrix.sum()


def plot_matrix(matrix, report, accuracy, path):
    """Draw raw counts and per-class scores using the project's Pillow dependency."""
    image = Image.new("RGB", (1600, 1170), "white")
    draw = ImageDraw.Draw(image)
    ink, muted, accent = "#122c46", "#486178", "#086963"

    def label(x, y, text, size=23, color=ink, bold=False, anchor="mm"):
        try:
            font = ImageFont.truetype("arialbd.ttf" if bold else "arial.ttf", size)
        except OSError:
            font = ImageFont.load_default(size=size)
        draw.text((x, y), text, font=font, fill=color, anchor=anchor)

    label(52, 58, "UrbanSound8K  /  Confusion matrix", 43, bold=True, anchor="lm")
    label(52, 113, f"Fold 10    |    {matrix.sum()} test clips    |    cnn_best.pth", 25, muted, anchor="lm")
    label(1545, 64, f"Accuracy   {accuracy:.2%}", 30, accent, True, "rm")
    left, top, cell = 336, 250, 76
    label(left + 5 * cell, 170, "Predicted class ID", 24, muted, True)
    label(52, 211, "Actual class", 24, muted, True, "lm")
    for j in range(len(matrix)):
        label(left + (j + .5) * cell, 211, str(j), 24, muted, True)
    columns = [1180, 1328, 1472]
    for x, title in zip(columns, ["Precision", "Recall", "F1"]):
        label(x, 211, title, 24, muted, True)

    peak = matrix.max()
    for i, row in enumerate(matrix):
        y = top + i * cell
        mid = y + cell / 2
        label(52, mid, str(i), 23, muted, True, "lm")
        label(94, mid, report.index[i], 24, anchor="lm")
        for j, count in enumerate(row):
            x = left + j * cell
            t = (count / peak) ** .65
            fill = tuple(round(a + (b - a) * t) for a, b in zip((241, 246, 251), (8, 66, 125)))
            draw.rectangle((x, y, x + cell - 3, y + cell - 3), fill=fill)
            label(x + cell / 2, mid, str(count), 25, "white" if t > .55 else ink, i == j)
        for x, score in zip(columns, report.iloc[i, :3]):
            label(x, mid, f"{score:.1%}", 23)

    draw.line((52, 1034, 1545, 1034), fill="#c9d5de", width=2)
    label(52, 1080, "Cells show clip counts. The diagonal shows correct predictions.", 23, muted, anchor="lm")
    label(1080, 1080, "Macro avg", 23, accent, True, "rm")
    for x, score in zip(columns, report.loc["macro_avg"].iloc[:3]):
        label(x, 1080, f"{score:.2%}", 24, accent, True)
    image.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "evaluation")
    out = parser.parse_args().output_dir
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device} | {MODEL_PATH}", flush=True)
    loader, samples, names = test_data()
    actual, predicted = predict(loader, device)
    if not np.array_equal(actual, samples.classID.to_numpy()) or not samples.fold.eq(10).all():
        raise ValueError("Test labels or sample order differ from fold 10 metadata.")
    samples["predicted_id"] = predicted
    samples["predicted_class"] = np.array(names)[predicted]
    matrix, report, accuracy = metrics(actual, predicted, names)
    out.mkdir(parents=True, exist_ok=True)
    samples.to_csv(out / "predictions.csv", index=False)
    pd.DataFrame(matrix, index=names, columns=names).to_csv(
        out / "confusion_matrix.csv", index_label="actual/predicted"
    )
    report.to_csv(out / "classification_report.csv", index_label="class", float_format="%.8f")
    plot_matrix(matrix, report, accuracy, out / "confusion_matrix.png")
    print("Confusion matrix (rows = actual, columns = predicted)")
    print(matrix)
    print(report.to_string(float_format="{:.6f}".format))
    print(f"Accuracy {accuracy:.4%} | Macro-F1 {report.loc['macro_avg', 'f1']:.4%}")
    print(f"Results saved in {out.resolve()}")


if __name__ == "__main__":
    main()
