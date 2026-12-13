"""Measure fixed-checkpoint training and validation accuracy without updating the CNN."""
import pandas as pd
import torch
import torchaudio
from torch.utils.data import DataLoader, Subset
from features import HERE, MEL, arguments, dataset_and_indices, load_project


@torch.inference_mode()
def score(root):
    train = load_project(root)
    mel = torchaudio.transforms.MelSpectrogram(sample_rate=train.SAMPLE_RATE, **MEL)
    data, groups = dataset_and_indices(train, mel)
    model = train.CNNNetwork()
    model.load_state_dict(torch.load(train.MODEL_PATH, map_location="cpu", weights_only=True))
    model.eval()
    parts = []
    for name in ("train", "validation"):
        idx = groups[name]
        loader = DataLoader(Subset(data, idx), batch_size=train.BATCH_SIZE, shuffle=False)
        rows = data.annotations.iloc[idx][["slice_file_name", "fold", "classID"]].copy()
        pred = []
        for step, (inputs, _) in enumerate(loader, 1):
            pred.extend(model(inputs).argmax(1).tolist())
            if step % 50 == 0:
                print(f"CNN {name} {len(pred)}/{len(idx)}", flush=True)
        rows["predicted_id"] = pred
        print(f"CNN {name} accuracy {rows.classID.eq(pred).mean():.6f}", flush=True)
        parts.append(rows)
    dest = HERE / "results"
    dest.mkdir(exist_ok=True)
    pd.concat(parts).to_csv(dest / "cnn_train_validation_predictions.csv", index=False)


if __name__ == "__main__":
    score(arguments())
