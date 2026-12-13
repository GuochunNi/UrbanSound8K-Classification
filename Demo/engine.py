"""Read-only local inference for the three UrbanSound8K experiments."""
import base64
import io
import json
import math
import sys
from pathlib import Path
from time import perf_counter_ns

import joblib
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
MAX_BYTES = 32 * 1024**2
MAX_SECONDS = 60
MODELS = ["MFCC + SVM", "Original CNN", "Improved CNN"]


def project_path():
    return HERE.parent


def wav64(signal, sr):
    buf = io.BytesIO()
    sf.write(buf, signal, sr, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def peaks(signal, bins=600):
    width = math.ceil(len(signal) / bins)
    padded = np.pad(signal, (0, (-len(signal)) % width))
    return np.abs(padded).reshape(-1, width).max(1).round(5).tolist()


def decode(data):
    try:
        with sf.SoundFile(io.BytesIO(data)) as f:
            if f.format not in {"WAV", "WAVEX", "RF64"}:
                raise ValueError("Please select a WAV recording.")
            if not 1 <= f.channels <= 8 or not 8000 <= f.samplerate <= 192000:
                raise ValueError("Use a WAV with 1–8 channels and a sample rate of 8–192 kHz.")
            if not 0 < f.frames <= MAX_SECONDS * f.samplerate:
                raise ValueError("Select a nonempty WAV of up to 60 seconds.")
            sr = f.samplerate
            raw = f.read(dtype="float32", always_2d=True)
    except (sf.LibsndfileError, RuntimeError) as exc:
        raise ValueError("The file could not be decoded. Select a valid WAV recording.") from exc
    if not len(raw) or not np.isfinite(raw).all():
        raise ValueError("This recording contains empty or invalid audio.")
    return raw, sr


class Engine:
    def __init__(self, root):
        sys.dont_write_bytecode = True
        sys.path[:0] = [str(root / "Improved_CNN"), str(root / "Original_CNN")]
        from cnn import CNNNetwork
        from audio_data import dataset, log_mel
        from evaluate_improved import selected
        from urbansounddataset import UrbanSoundDataset, DATASET_DIR, SAMPLE_RATE, NUM_SAMPLES
        if (DATASET_DIR / "metadata/UrbanSound8K.csv").is_file() and (DATASET_DIR / "audio/fold10").is_dir():
            self.data, groups = dataset(root)
            self.rows = self.data.annotations.iloc[groups["test"]].reset_index(drop=True)
            self.paths = [Path(self.data._get_audio_sample_path(i)) for i in groups["test"]]
            classes = self.rows
        else:
            # Uploaded WAVs only need preprocessing and the class ID mapping.
            self.data = UrbanSoundDataset(root / "evaluation/predictions.csv", DATASET_DIR / "audio",
                                          log_mel(), SAMPLE_RATE, NUM_SAMPLES, "cpu")
            classes = self.data.annotations
            self.rows = classes.iloc[:0]
            self.paths = []
        self.labels = [s.replace("_", " ").capitalize()
                       for s in classes.groupby("classID")["class"].first().loc[range(10)]]
        self.limits = threadpool_limits(limits=1)
        torch.set_num_threads(1)
        self.original = CNNNetwork()
        self.original.load_state_dict(torch.load(root / "cnn_best.pth", map_location="cpu", weights_only=True))
        self.original.eval()
        self.svm = joblib.load(root / "SVM/mfcc_svm.joblib")
        self.chosen, self.improved = selected()
        mel = dict(n_fft=1024, hop_length=512, n_mels=64)
        self.mfcc = torchaudio.transforms.MFCC(sample_rate=22050, n_mfcc=40, melkwargs=mel)
        self.mel = torchaudio.transforms.MelSpectrogram(sample_rate=22050, **mel)
        self.logmel = log_mel()
        table = pd.read_csv(root / "Improved_CNN/results/model_comparison.csv", index_col=0)
        self.info = dict(labels=self.labels, models=MODELS, scores=table[MODELS].to_dict(),
                         samples=[[r.slice_file_name, int(r.classID)] for r in self.rows.itertuples()])
        for _ in range(3):
            self.predict(torch.zeros(1, 22050))

    def preprocess(self, raw, sr):
        # Only a short prefix is needed. Keep a full second of filter context past the crop.
        wave = torch.from_numpy(raw[:2*sr].T.copy())
        if max(sr, 22050) // math.gcd(sr, 22050) > 2000:
            # Avoid allocating an enormous torchaudio kernel for unusual coprime rates.
            from scipy.signal import resample_poly
            wave = torch.from_numpy(resample_poly(wave.numpy(), 22050, sr, axis=1))
        else:
            wave = self.data._resample_if_necessary(wave, sr)
        wave = self.data._mix_down_if_necessary(wave)
        return self.data._right_pad_if_necessary(self.data._cut_if_necessary(wave))

    @torch.inference_mode()
    def predict(self, wave):
        results = []
        start = perf_counter_ns()
        c = self.mfcc(wave)
        z = torch.cat((c.mean(-1), c.std(-1, correction=0)), dim=1)
        idx = int(self.svm.predict(z.numpy())[0])
        results.append(dict(index=idx, ms=(perf_counter_ns()-start)/1e6))
        for transform, model in [(self.mel, self.original), (self.logmel, self.improved)]:
            start = perf_counter_ns()
            spec = transform(wave)
            logits = model(spec.unsqueeze(0))[0]
            probs = logits.softmax(0)
            idx = logits.argmax().item()
            ms = (perf_counter_ns()-start)/1e6
            if not torch.isfinite(probs).all():
                raise ValueError("Invalid signal levels. Try a different WAV.")
            results.append(dict(index=idx, ms=ms, probs=probs.tolist()))
        return results, spec.squeeze(0).numpy()

    def analyze(self, data, index=None):
        raw, sr = decode(data)
        wave = self.preprocess(raw, sr)
        results, spec = self.predict(wave)
        original = raw.mean(axis=1)
        snippet = wave[0].numpy()
        # PCM playback is mono. Keep up to 48 kHz for browser compatibility.
        if sr > 48000:
            from scipy.signal import resample_poly
            original = resample_poly(original, 48000, sr)
        return dict(truth=None if index is None else int(self.rows.iloc[index].classID),
                    duration=len(raw)/sr, rate=sr, channels=raw.shape[1],
                    results=results, mel=spec.round(3).tolist(), silent=bool(np.max(np.abs(snippet)) < 1e-6),
                    playback=[dict(wav=wav64(snippet, 22050), peaks=peaks(snippet)),
                              dict(wav=wav64(original, min(sr, 48000)), peaks=peaks(original))])
