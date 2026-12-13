# UrbanSound8K • One-second sound classification

How well can a model distinguish ten urban sounds from the first second of a recording? This project compares two convolutional neural networks (CNNs) and a support vector machine (SVM) on the same audio clips. A local [interactive demo](Demo/README.md) runs all three models on a WAV file and shows their predictions alongside the waveform and log-Mel spectrogram.

**The improved CNN correctly classified 646 of 837 test clips (77.18%).** It recognized 105 more clips than the MFCC + SVM baseline and 174 more than the original CNN.

| Model | Validation accuracy | Test accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| [Original CNN](Original_CNN/cnn.py) | 61.89% | 56.39% | 58.70% | 56.46% | 57.22% |
| [MFCC + SVM](SVM/README.md) | 66.30% | 64.64% | 67.06% | 67.27% | 66.94% |
| [Improved CNN](Improved_CNN/README.md) | **77.08%** | **77.18%** | **80.60%** | **78.97%** | **79.11%** |

Macro scores give each of the ten classes equal weight. All test scores use Fold 10.

![Comparison of the three models on UrbanSound8K](Improved_CNN/figures/model_comparison.png)

[Full results](Improved_CNN/results/model_comparison.csv) · [Per-class scores](Improved_CNN/results/per_class_comparison.csv) · [Normalized confusion matrix](Improved_CNN/figures/normalized_confusion_matrix.png) · [CPU timings](Improved_CNN/results/latency.csv)

## Verify the published numbers

Run `python verify_results.py` from the repository root with Python 3.11. It uses only the standard library. It aligns the three prediction files by filename and ground truth, rebuilds each confusion matrix, recomputes the four test metrics and checks both improved CNN checkpoint hashes. Expected correct counts are **472, 541 and 646**, respectively. This check needs no audio files. The separate audio test below reruns inference.

## Run the demo with your own audio

Download or clone the repository and open PowerShell in the folder containing this README. These commands use Python 3.11 on Windows. Only load model files from a source you trust.

```powershell
py -3.11 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python Demo/app.py
```

The browser opens a local page. Choose **Upload WAV** or drop a recording onto the page. Audio stays on your computer. Use **Model input** to hear the exact second the classifiers received. Each model must choose one of ten labels, even for silence or unrelated sounds. Stop the server with Ctrl+C. On later runs, double-click `Demo/Start Demo.bat`.

The [demo guide](Demo/README.md) includes a walkthrough using a labeled dog bark. The sample browser appears when the dataset is installed. Your own WAV files work without it.

## Experimental design

| Purpose | UrbanSound8K folds | Clips |
|---|---|---:|
| Training | 1–8 | 7,079 |
| Validation and selection | 9 | 816 |
| Testing | 10 | 837 |

[Shared preprocessing](Original_CNN/urbansounddataset.py) resamples each clip to 22,050 Hz, averages channels to mono, then retains the first 22,050 samples or pads the right side with zeros. The Mel spectrogram uses 64 bands, a 1,024-point FFT and a 512-sample hop.

1. **Original CNN.** Four convolutional blocks process Mel power spectrograms. The [training history](training_history.csv) shows the best validation accuracy at epoch 8. The [test evaluation](evaluation/) provides the reference predictions.
2. **MFCC + SVM.** Temporal means and standard deviations of 40 MFCCs form 80 features. Each candidate fits its scaler and RBF classifier on the training folds. The [25-point validation grid](SVM/results/validation_grid.csv) selected C = 10 and gamma = 0.005.
3. **Improved CNN.** The network uses log-Mel inputs standardized with training statistics, batch normalization, global average pooling and dropout. Adding time and frequency masking together with cosine learning-rate decay raised validation accuracy from 71.20% to 77.08%. The [selection record](Improved_CNN/results/selection.json) identifies epoch 21 of the augmented run. The [learning curves](Improved_CNN/figures/learning_curves.png) show both runs.

**Where it fails.** The improved CNN labeled 30 of 83 sirens as children playing. Its 98.06% training accuracy also suggests overfitting. A useful follow-up would test whether longer windows help capture a siren's pitch cycle.

**Scope.** This is a fixed split with one seed. The original baseline test results were known before redesign. The improved variants were compared on Fold 9 and only the selected variant was scored on Fold 10. The paired changes to masking and learning rate cannot be evaluated separately from these runs. Results should not be compared directly with ten-fold averages.

## Reproduce from audio

Obtain [UrbanSound8K](https://urbansounddataset.weebly.com/urbansound8k.html) separately under its dataset terms. Extract it under `datasets/UrbanSound8K/` or set `$env:URBANSOUND8K_DIR` to the absolute path of the extracted folder. It must contain `metadata/UrbanSound8K.csv` and `audio/fold1/` through `audio/fold10/`.

**Check the saved models.** In the same PowerShell session used for setup, run the following. The first command compares 2,511 live predictions with the saved outputs. The next two checks rebuild missing feature caches. None of these commands trains a model.

```powershell
& $python Demo/verify_demo.py
& $python SVM/verify.py
& $python Improved_CNN/verify.py
```

**Repeat training.** Use a separate copy because these commands replace weights and results. Run the original CNN first, followed by the SVM and improved CNN. The [SVM notes](SVM/README.md) and [improved CNN notes](Improved_CNN/README.md) detail the search, training times and feature caches. Hardware and library differences can change training results and latency.

```powershell
& $python Original_CNN/train.py
& $python Original_CNN/evaluate.py
& $python SVM/features.py
& $python SVM/fit_svm.py
& $python SVM/cnn_scores.py
& $python SVM/report.py
& $python Improved_CNN/audio_data.py
& $python Improved_CNN/experiment.py
& $python Improved_CNN/evaluate_improved.py
& $python Improved_CNN/figures.py
& $python Improved_CNN/latency.py
& $python verify_results.py
```

## Code origins and dataset credit

The baseline CNN architecture and audio dataset loader adapt lesson 09 of [Valerio Velardo’s PyTorch for Audio](https://github.com/musikalkemist/pytorchforaudio). The [upstream MIT license and copyright notice](Original_CNN/LICENSE) accompany the adapted code. Project extensions include the fixed-fold training and evaluation workflow, MFCC + SVM comparison, improved CNN experiments, error and latency analyses, and interactive demo.

Dataset citation: J. Salamon, C. Jacoby and J. P. Bello, [A Dataset and Taxonomy for Urban Sound Research](https://doi.org/10.1145/2647868.2655045), ACM Multimedia, 2014. This repository excludes raw audio and local feature caches.
