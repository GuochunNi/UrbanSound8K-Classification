"""Audio feature extraction using the original lesson 09 dataset and splits."""
import argparse
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torchaudio
from torch.utils.data import DataLoader, Subset

HERE = Path(__file__).resolve().parent
MEL = dict(n_fft=1024, hop_length=512, n_mels=64)
SPLITS = {"train": (7079, set(range(1, 9))), "validation": (816, {9}), "test": (837, {10})}
FEATURE_NAMES = [f"mfcc_{i:02}_{s}" for s in ("mean", "std") for i in range(40)]


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=HERE.parent)
    return parser.parse_args().project.resolve()


def load_project(root):
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root / "Original_CNN"))
    import train
    if train.PROJECT_DIR != root or (train.SAMPLE_RATE, train.NUM_SAMPLES) != (22050, 22050):
        raise ValueError("Expected the original UrbanSound8K lesson 09 project and audio settings.")
    torch.set_num_threads(4)
    return train


def dataset_and_indices(train, transform):
    data = train.UrbanSoundDataset(
        str(train.DATASET_DIR / "metadata" / "UrbanSound8K.csv"),
        str(train.DATASET_DIR / "audio"), transform, train.SAMPLE_RATE, train.NUM_SAMPLES, "cpu"
    )
    groups = dict(zip(SPLITS, train.split_by_fold(data.annotations), strict=True))
    for name, indices in groups.items():
        size, folds = SPLITS[name]
        if len(indices) != size or set(data.annotations.iloc[indices].fold) != folds:
            raise ValueError(f"Unexpected {name} split.")
    if not data.annotations.slice_file_name.is_unique:
        raise ValueError("Duplicate clip names in metadata.")
    return data, groups


def mfcc_dataset(train):
    # The dataset applies the transform separately to each mono clip.
    transform = torchaudio.transforms.MFCC(
        sample_rate=train.SAMPLE_RATE, n_mfcc=40, dct_type=2, norm="ortho",
        log_mels=False, melkwargs=MEL
    )
    return dataset_and_indices(train, transform)


@torch.inference_mode()
def extract(dataset, indices, name):
    start = perf_counter()
    loader = DataLoader(Subset(dataset, indices), batch_size=32, shuffle=False, num_workers=0)
    chunks, labels = [], []
    for i, (coef, y) in enumerate(loader, 1):
        # [batch, channel, coefficient, time] -> [batch, 80]
        coef = coef.squeeze(1)
        chunks.append(torch.cat([coef.mean(-1), coef.std(-1, correction=0)], dim=1))
        labels.extend(y.tolist())
        if i % 40 == 0 or i == len(loader):
            print(f"MFCC {name} {len(labels)}/{len(indices)}", flush=True)
    X = torch.cat(chunks).numpy()
    rows = dataset.annotations.iloc[indices]
    if X.shape != (len(rows), 80) or not np.isfinite(X).all() or not np.array_equal(labels, rows.classID):
        raise ValueError(f"Invalid features or labels for {name}.")
    elapsed = perf_counter() - start
    dest = HERE / "features"
    dest.mkdir(exist_ok=True)
    np.savez_compressed(dest / f"{name}.npz", X=X, y=np.asarray(labels), fold=rows.fold.to_numpy(),
                        filename=rows.slice_file_name.to_numpy(dtype=str), columns=FEATURE_NAMES,
                        seconds=elapsed)
    print(f"Saved {name} {X.shape} in {elapsed:.2f} s", flush=True)
    return X, np.asarray(labels), elapsed


if __name__ == "__main__":
    dataset, groups = mfcc_dataset(load_project(arguments()))
    for split in ("train", "validation"):
        extract(dataset, groups[split], split)
