"""Log-Mel features from the original lesson 09 waveform pipeline."""
import argparse
import hashlib
import sys
from pathlib import Path
from time import perf_counter

import torch
import torchaudio
from torch import nn
from torch.utils.data import DataLoader, Subset

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
MODELS = HERE / "models"
CACHE = HERE / ".cache"
GROUPS = {"train": (7079, set(range(1, 9))), "validation": (816, {9}), "test": (837, {10})}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def project():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=HERE.parent)
    return parser.parse_args().project.resolve()


def log_mel():
    return nn.Sequential(
        torchaudio.transforms.MelSpectrogram(sample_rate=22050, n_fft=1024, hop_length=512, n_mels=64),
        torchaudio.transforms.AmplitudeToDB(stype="power", top_db=80)
    )


def dataset(root):
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root / "Original_CNN"))
    import train
    if train.PROJECT_DIR != root or (train.SAMPLE_RATE, train.NUM_SAMPLES) != (22050, 22050):
        raise ValueError("Expected original lesson 09 and one-second 22.05 kHz input.")
    torch.set_num_threads(4)
    data = train.UrbanSoundDataset(str(train.DATASET_DIR / "metadata/UrbanSound8K.csv"),
                                  str(train.DATASET_DIR / "audio"), log_mel(),
                                  train.SAMPLE_RATE, train.NUM_SAMPLES, "cpu")
    groups = dict(zip(GROUPS, train.split_by_fold(data.annotations), strict=True))
    for name, (size, folds) in GROUPS.items():
        rows = data.annotations.iloc[groups[name]]
        if len(rows) != size or set(rows.fold) != folds:
            raise ValueError(f"Unexpected {name} split.")
    if not data.annotations.slice_file_name.is_unique:
        raise ValueError("Duplicate filenames.")
    return data, groups


@torch.no_grad()
def extract(data, indices, name):
    start = perf_counter()
    batches, labels = [], []
    loader = DataLoader(Subset(data, indices), batch_size=32, shuffle=False)
    for step, (x, y) in enumerate(loader, 1):
        batches.append(x)
        labels.append(y.long())
        if step % 40 == 0 or step == len(loader):
            print(f"{name} | {min(step*32,len(indices))}/{len(indices)}", flush=True)
    features, targets = torch.cat(batches), torch.cat(labels)
    if features.shape != (len(indices), 1, 64, 44) or not torch.isfinite(features).all():
        raise ValueError("Invalid log-Mel tensor.")
    rows = data.annotations.iloc[indices]
    if targets.tolist() != rows.classID.tolist():
        raise ValueError("Label order mismatch.")
    cache = dict(x=features, y=targets, names=rows.slice_file_name.tolist(),
                 extraction_seconds=perf_counter()-start, recipe=digest(Path(__file__)))
    CACHE.mkdir(exist_ok=True)
    torch.save(cache, CACHE / f"{name}.pt")
    print(f"{name} extraction {cache['extraction_seconds']:.2f} s")
    return features, targets


def cached(data, indices, name):
    cache = torch.load(CACHE / f"{name}.pt", weights_only=True, map_location="cpu")
    rows = data.annotations.iloc[indices]
    if (cache["recipe"] != digest(Path(__file__)) or cache["names"] != rows.slice_file_name.tolist()
            or cache["y"].tolist() != rows.classID.tolist()):
        raise ValueError("Feature recipe or metadata changed. Regenerate features.")
    return cache["x"], cache["y"]


if __name__ == "__main__":
    data, groups = dataset(project())
    for split in ("train", "validation"):
        extract(data, groups[split], split)
