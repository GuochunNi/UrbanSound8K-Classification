# MFCC + RBF SVM baseline for UrbanSound8K

## Reproducing the experiment

Use the existing Python 3.11 environment. In PowerShell, start in the project directory containing `cnn_best.pth`, `datasets`, `evaluation`, and `SVM`. The scripts default to this project when placed inside its SVM folder. For a separate working copy, pass `--project "path-to-directory-containing-cnn_best.pth"` to each script. Outputs always go beside the scripts.

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -B .\SVM\features.py
& $python -B .\SVM\fit_svm.py
& $python -B .\SVM\cnn_scores.py
& $python -B .\SVM\report.py
& $python -B .\SVM\verify.py
```

Install the dependencies from the root requirements.txt first. Rerunning the workflow replaces the SVM outputs and timings. To regenerate just the figures and reports, run report.py. To check the saved model and data without training, run verify.py. Only load trusted joblib files.

## Protocol

Both classifiers use the original lesson 09 split function and UrbanSoundDataset. The dataset resamples to 22,050 Hz, averages channels, keeps the first 22,050 samples and pads shorter recordings with zeros on the right. Both use 64 Mel bands, a 1,024-point FFT and a hop of 512 samples.

The baseline computes 40 orthonormal DCT-II MFCCs from the decibel-scaled Mel power spectrogram of each clip. The 80 input values concatenate temporal means and population standard deviations for coefficients 0 through 39. Each features/*.npz archive holds unscaled X, class IDs y, fold, filename, column names and extraction seconds.

Every candidate uses a StandardScaler and an RBF SVC fitted only on folds 1–8 (7,079 clips). The grid crosses C in {0.1, 1, 10, 100, 1000} with gamma in {0.0005, 0.002, 0.005, 0.0125, 0.05}. Selection maximizes accuracy on fold 9 (816 clips), breaking ties by smaller C then smaller gamma. The winning pipeline is saved to mfcc_svm.joblib before fold 10 features are extracted. No validation samples are used for refitting. The test set has 837 clips.

The CNN test predictions come from evaluation/predictions.csv. The report checks them against the original classification report and confusion matrix. cnn_scores.py evaluates cnn_best.pth in inference mode on training and validation clips. Training accuracy therefore describes the fixed checkpoint, whereas training_history.csv records predictions during optimization. The validation score is checked against the best logged value. The CNN history contains no training duration.

## Interpreting the results

- results/svm_summary.json contains the metrics and elapsed wall times. Training time covers one fit of the selected scaler and classifier. Search time includes all 25 fits and validation scoring, including the winning fit. Feature extraction is timed separately. Timings vary with machine load.
- results/validation_grid.csv records all candidate scores. results/svm_predictions.csv contains all three splits. results/test_predictions.csv contains fold 10 only.
- results/classification_report.csv includes per-class, macro and support-weighted metrics. Macro F1 averages the ten class F1 scores. The confusion matrices use true classes as rows and predicted classes as columns. Normalized rows sum to one.
- results/model_comparison.csv and results/per_class_comparison.csv use proportions. The difference column is in percentage points, calculated from unrounded scores.
- figures/ contains English figures as 400 dpi PNG and scalable SVG. The results apply to this fixed split and these models. They do not estimate performance across all ten possible test folds.
