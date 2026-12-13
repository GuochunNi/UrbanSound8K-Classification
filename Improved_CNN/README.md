# Improved CNN for UrbanSound8K

The selected model is **models/augmented.pth**. It scored 646/837 (77.18%) on fold 10 with macro F1 of 79.11%. The checkpoint includes the training-set feature statistics and batch normalization buffers. Class indices follow UrbanSound8K classID, as listed in results/confusion_matrix.csv.

## Reproduce or verify

Place this directory beside Original_CNN, datasets, evaluation and SVM directories. Use the existing Python 3.11 environment with the packages pinned in the root requirements.txt. From the project directory containing cnn_best.pth, run the following PowerShell commands.

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -B .\Improved_CNN\verify.py
```

Verification reads the existing weights, rebuilds missing local feature caches from the audio, and checks predictions, metrics, model selection and training statistics. The cache is excluded from the archive. If audio changes, regenerate the features. To repeat the full experiment, run the following in order. This replaces the outputs under Improved_CNN, including the two model files. The original CNN and SVM files are read-only inputs.

```powershell
& $python -B .\Improved_CNN\audio_data.py
& $python -B .\Improved_CNN\experiment.py
& $python -B .\Improved_CNN\evaluate_improved.py
& $python -B .\Improved_CNN\figures.py
& $python -B .\Improved_CNN\latency.py
& $python -B .\Improved_CNN\verify.py
```

Skip experiment.py to evaluate the saved checkpoint without training. When using a separate working copy, pass --project with the absolute path to the project containing Original_CNN. The figure script only reads local results. Only load model files from trusted sources.

## Design

UrbanSoundDataset and split_by_fold are shared with the adapted lesson 09 baseline. The waveform is resampled to 22,050 Hz, averaged to mono and truncated or right-padded to 22,050 samples. Each clip yields a 64 × 44 Mel power spectrogram with a 1,024-point FFT and a 512-sample hop. The log transform uses power decibels with an 80 dB floor relative to the clip maximum. Each Mel band is standardized using the mean and population standard deviation across training clips and frames. No validation or test data enter these estimates.

The 192,946-parameter network uses four convolution, batch normalization and ReLU blocks with 24, 48, 96 and 160 channels. The first convolution uses a 5 × 5 kernel and stride 2. The remaining kernels are 3 × 3 with stride 1. The first three blocks end in 2 × 2 max pooling. Global average pooling, dropout (0.35) and a linear layer produce ten logits.

Both variants start independently with seed 42 and the same sample order. Training uses cross-entropy, AdamW, a batch size of 64, initial learning rate 0.001 and weight decay 0.01. Training stops after 30 epochs or eight epochs without a new best validation accuracy. Each run uses four PyTorch CPU threads.

| Variant | Training changes | Best epoch | Epochs run | Best fold 9 accuracy | Training time |
|---|---|---:|---:|---:|---:|
| A | Log-Mel CNN with fixed learning rate | 7 | 15 | 71.20% | 45.39 s |
| B | A with SpecAugment and cosine decay | 21 | 29 | 77.08% | 88.75 s |

B masks one frequency span of 0–7 bands and one time span of 0–6 frames independently per training clip. Masked values equal the standardized mean. Its learning rate follows a 30-epoch cosine schedule toward 0.00001. The combined change raised validation accuracy by 5.88 percentage points. This comparison cannot isolate the effects of masking and scheduling.

## Evaluation and interpretation

Selection used fold 9 (816 clips) only. The winning checkpoint was locked by SHA-256 before loading test audio. Neither variant was refitted on validation data. Only B was scored on fold 10. Existing CNN and SVM predictions were matched by filename, fold and true class. The comparison table uses fixed models on unaugmented data. Training curves instead record online metrics during weight updates, with augmentation enabled in B.

| Model | Train accuracy | Validation accuracy | Test accuracy | Test macro F1 |
|---|---:|---:|---:|---:|
| Original CNN | 76.72% | 61.89% | 56.39% | 57.22% |
| MFCC + SVM | 94.11% | 66.30% | 64.64% | 66.94% |
| Improved CNN | 98.06% | 77.08% | 77.18% | 79.11% |

B classified 105 more test clips correctly than the SVM. Sirens remained difficult, with 30 of 83 classified as children playing. The large gap between training and validation accuracy suggests remaining overfitting. The evidence covers a single seed and split. Prior baseline test scores were known before the experiment. All model choices within this experiment used validation scores only.

Training durations include epoch validation and checkpoint saves, excluding feature extraction. The latency benchmark measures single-threaded CPU time from a prepared one-second waveform through feature extraction and classification, excluding I/O, resampling and padding. Each system receives 20 warm-up calls and one timed call per validation clip in rotating order. Times depend on hardware and system load.

## Files

- models/ contains both best state dictionaries. Load the selected one with network.restore.
- results/selection.json records validation decisions and hashes. results/summary.json records held-out metrics and timings.
- results/ includes epoch histories, aligned predictions, per-class scores, confusion matrices, three-model comparisons and latency measurements. Rows represent true classes in both matrices. CSV metrics are fractions.
- figures/ contains 400 dpi PNG and scalable SVG graphics for the learning curves, comparison and both confusion matrices.
