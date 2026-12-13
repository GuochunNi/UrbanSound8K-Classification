# UrbanSound8K · Sound classifier

Double-click **Start Demo.bat** on Windows. Keep its console open. After loading the models, the default browser opens the local page, usually http://127.0.0.1:8765/. If the port is busy, use the address printed in the console. Stop the server with Ctrl+C in its console or close the console. Closing a browser tab alone leaves the server running.

Follow the [setup instructions](../README.md) first. The included models work with your own WAV files without downloading UrbanSound8K. The test sample browser needs the dataset metadata and audio/fold10. From the repository root, run `python Demo/app.py --no-browser` to launch without a browser.

## Presentation walkthrough with Fold 10 installed

1. Start with the default dog bark, 14468-3-5-0.wav. The SVM and improved CNN predict dog bark. The original CNN predicts siren. This clip was selected to illustrate disagreement.
2. Press Play to hear the exact one-second model window. Toggle Full clip to hear the recording in mono. Click the waveform to seek or use Loop. The displayed Log-Mel spectrogram always shows the model input. Each waveform is scaled to its own peak for visibility.
3. Switch between the two CNNs in Class probabilities. The scores are softmax values, not calibrated estimates of correctness. The RBF SVM has no probability calibration. Times are live elapsed milliseconds from the prepared waveform through feature extraction and classification. They vary with machine load.
4. Choose another Fold 10 test clip by class or use Random. Green checks and amber crosses compare the output with the dataset label. Upload WAV and drag-and-drop accept local WAV recordings up to 32 MiB and 60 seconds, 1–8 channels, 8–192 kHz. User recordings have no assumed ground truth. They are processed in memory on this computer.
5. Use Test results to show the aggregate comparison across all 837 clips, then return to Classifier.

## Input and models

The same waveform goes to all three models. It is resampled to 22,050 Hz, mixed down, cropped to the first second or padded on the right. A two-second read window provides filter context around the one-second cutoff. Unusual sampling ratios use SciPy polyphase resampling to bound memory use. Full-clip listening uses mono PCM at up to 48 kHz. All models always choose one of the ten training classes, including for unrelated sounds.

The app loads the existing SVM pipeline from SVM/mfcc_svm.joblib, the original CNN from cnn_best.pth and the selected improved CNN from Improved_CNN/results/selection.json with its checkpoint hash checked. The results tab reads Improved_CNN/results/model_comparison.csv. Only load trusted models. No training occurs. To compare live predictions with the three saved test runs, execute `python -B Demo/verify_demo.py` using the same environment.
