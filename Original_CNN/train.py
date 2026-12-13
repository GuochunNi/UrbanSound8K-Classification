"""Train the baseline CNN on the fixed UrbanSound8K split.

Train: folds 1-8. Validation: fold 9. Final test: fold 10.
Starts a NEW model; does not load the earlier model trained on all folds.
"""
import csv
import random
from pathlib import Path

import numpy as np
import torch
import torchaudio
from torch import nn
from torch.utils.data import DataLoader, Subset

from cnn import CNNNetwork
from urbansounddataset import UrbanSoundDataset, SAMPLE_RATE, NUM_SAMPLES, DATASET_DIR

BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.001
SEED = 42

# Resolve paths relative to this script, independent of the terminal directory.
PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "cnn_best.pth"
HISTORY_PATH = PROJECT_DIR / "training_history.csv"


def split_by_fold(annotations):
    folds = annotations["fold"].astype(int)
    indices = [
        np.flatnonzero(folds.isin(range(1, 9)).to_numpy()).tolist(),
        np.flatnonzero((folds == 9).to_numpy()).tolist(),
        np.flatnonzero((folds == 10).to_numpy()).tolist(),
    ]
    if any(not group for group in indices):
        raise ValueError("Train, validation and test sets must all contain samples.")
    if sum(map(len, indices)) != len(annotations):
        raise ValueError("The metadata contains fold numbers outside 1-10.")
    return indices


def run_epoch(model, loader, loss_fn, device, optimiser=None):
    training = optimiser is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for step, (inputs, targets) in enumerate(loader, start=1):
            inputs = inputs.to(device)
            targets = targets.to(device=device, dtype=torch.long)
            if training:
                optimiser.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = loss_fn(logits, targets)
            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite loss encountered; training stopped.")
            if training:
                loss.backward()
                optimiser.step()
            count = targets.size(0)
            total_loss += loss.item() * count
            correct += (logits.argmax(dim=1) == targets).sum().item()
            total += count
            if training and (step % 25 == 0 or step == len(loader)):
                print(f"  Batch {step}/{len(loader)}", flush=True)
    return total_loss / total, correct / total


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    annotations_file = DATASET_DIR / "metadata" / "UrbanSound8K.csv"
    audio_dir = DATASET_DIR / "audio"
    if not annotations_file.is_file() or not audio_dir.is_dir():
        raise FileNotFoundError(
            f"Expected metadata/UrbanSound8K.csv and audio/ under {DATASET_DIR}. "
            "Set URBANSOUND8K_DIR to the extracted dataset directory."
        )

    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=SAMPLE_RATE, n_fft=1024, hop_length=512, n_mels=64
    )
    # Keep audio preprocessing on CPU; move batches to the training device.
    dataset = UrbanSoundDataset(
        str(annotations_file), str(audio_dir), mel,
        SAMPLE_RATE, NUM_SAMPLES, "cpu"
    )
    train_indices, val_indices, test_indices = split_by_fold(dataset.annotations)
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        Subset(dataset, train_indices), batch_size=BATCH_SIZE,
        shuffle=True, num_workers=0, generator=generator
    )
    val_loader = DataLoader(
        Subset(dataset, val_indices), batch_size=BATCH_SIZE,
        shuffle=False, num_workers=0
    )
    test_loader = DataLoader(
        Subset(dataset, test_indices), batch_size=BATCH_SIZE,
        shuffle=False, num_workers=0
    )
    print(
        f"Train (folds 1-8): {len(train_indices)} | "
        f"Validation (fold 9): {len(val_indices)} | "
        f"Test (fold 10): {len(test_indices)}", flush=True
    )

    model = CNNNetwork()
    # Compatible with both the original tutorial CNN and your edited CNN:
    # CrossEntropyLoss receives logits, without a final Softmax.
    if hasattr(model, "softmax"):
        model.softmax = nn.Identity()
    model = model.to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best_val_accuracy = -1.0
    best_epoch = 0

    with HISTORY_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy"])
        for epoch in range(1, EPOCHS + 1):
            print(f"\nEpoch {epoch}/{EPOCHS}", flush=True)
            train_loss, train_accuracy = run_epoch(
                model, train_loader, loss_fn, device, optimiser
            )
            val_loss, val_accuracy = run_epoch(model, val_loader, loss_fn, device)
            print(
                f"Train loss: {train_loss:.4f} | Train accuracy: {train_accuracy:.2%}\n"
                f"Val loss:   {val_loss:.4f} | Val accuracy:   {val_accuracy:.2%}",
                flush=True
            )
            writer.writerow([epoch, train_loss, train_accuracy, val_loss, val_accuracy])
            file.flush()
            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                best_epoch = epoch
                # Plain state_dict keeps this compatible with inference.py.
                torch.save(model.state_dict(), MODEL_PATH)
                print(f"Saved best model: {MODEL_PATH}", flush=True)

    # Test only after choosing the model using validation accuracy.
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    test_loss, test_accuracy = run_epoch(model, test_loader, loss_fn, device)
    print(
        f"\nFinished training. Best epoch: {best_epoch}\n"
        f"Best validation accuracy: {best_val_accuracy:.2%}\n"
        f"Test loss: {test_loss:.4f} | Test accuracy: {test_accuracy:.2%}\n"
        f"Model: {MODEL_PATH}\nHistory: {HISTORY_PATH}", flush=True
    )


if __name__ == "__main__":
    main()
