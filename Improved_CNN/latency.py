"""CPU latency from one preprocessed waveform to a predicted class, including features."""
from time import perf_counter_ns

import joblib
import numpy as np
import pandas as pd
import torch
import torchaudio
from threadpoolctl import threadpool_limits

from audio_data import OUT, dataset, log_mel, project
from evaluate_improved import NAMES, selected


@torch.inference_mode()
def measure(root):
    data, groups = dataset(root)
    from train import CNNNetwork, MODEL_PATH
    data.transformation = torch.nn.Identity()
    clips = [data[i][0] for i in groups["validation"]]
    mel = torchaudio.transforms.MelSpectrogram(sample_rate=22050, n_fft=1024, hop_length=512, n_mels=64)
    mfcc = torchaudio.transforms.MFCC(sample_rate=22050, n_mfcc=40,
                                     melkwargs=dict(n_fft=1024, hop_length=512, n_mels=64))
    db = log_mel()
    cnn = CNNNetwork()
    cnn.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    cnn.eval()
    svm = joblib.load(root / "SVM/mfcc_svm.joblib")
    _, net = selected()

    def svm_predict(wave):
        c = mfcc(wave)
        z = torch.cat([c.mean(-1), c.std(-1, correction=0)], dim=1)
        return int(svm.predict(z.numpy())[0])

    calls = [lambda w: cnn(mel(w).unsqueeze(0)).argmax(1).item(),
             svm_predict, lambda w: net(db(w).unsqueeze(0)).argmax(1).item()]
    runs = []
    # Single thread, rotated order to balance warm-up and background load.
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        for wave in clips[:20]:
            for fn in calls:
                fn(wave)
        for i, wave in enumerate(clips):
            for j in range(3):
                k = (i+j) % 3
                start = perf_counter_ns()
                pred = calls[k](wave)
                ms = (perf_counter_ns()-start)/1e6
                runs.append((i, NAMES[k], ms, pred))
    df = pd.DataFrame(runs, columns=["validation_index", "model", "ms", "predicted_id"])
    df.to_csv(OUT / "latency_samples.csv", index=False)
    summary = df.groupby("model", sort=False).ms.agg(count="count", median_ms="median",
                                                     p95_ms=lambda x: np.percentile(x, 95))
    summary.to_csv(OUT / "latency.csv")
    print(summary)


if __name__ == "__main__":
    measure(project())
