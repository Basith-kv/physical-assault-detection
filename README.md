# Physical Assault Detection

Deep learning system that classifies video as **Violence** or **Non-Violence**, with a real-time demo (video file or webcam).

> Educational prototype. It must not be used alone to make decisions about people. A human should always review alerts.

## Results

Evaluated on **293 unseen test videos** (143 Non-Violence, 150 Violence). The data was split by video, so no video appears in both training and test sets.

| Model | Accuracy | Violence precision | Violence recall |
|---|---|---|---|
| Baseline CNN (from scratch) | 0.95 | 0.94 | 0.95 |
| MobileNetV2 (transfer learning) | 0.95 | 0.94 | **0.97** |

Recall matters most here, because a missed assault is worse than a false alarm. MobileNetV2 reached the same accuracy with far less training (5 epochs vs 10).

![Confusion matrix](outputs/confusion_matrix_transfer_224.png)
![Training curves](outputs/training_curves_224.png)

## How it works

1. **Extract frames**: 16 evenly spaced frames per video (OpenCV), resized to 224x224.
2. **Split**: 70/15/15 train/validation/test, stratified, split by video to avoid data leakage.
3. **Train**: a small CNN built from scratch, and a MobileNetV2 (ImageNet weights, frozen base) with a new classification head.
4. **Video-level decision**: average the frame probabilities of a video, threshold 0.5.
5. **Real-time demo**: sliding window over the last 8 predictions, so the label does not flicker.
6. **Pose demo**: MediaPipe pose landmarks and wrist-motion speed (exploration only; not used by the classifier).

## Dataset

[Real Life Violence Situations Dataset](https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset) on Kaggle (1000 Violence and 951 Non-Violence videos used). The data is not included in this repository. Download it and place it in:

```
data/raw/Violence/
data/raw/NonViolence/
```

## Project structure

```
src/        data, model, training, evaluation, real-time demo, pose demo, alert
scripts/    setup and dataset checks
models/     trained models (.keras)
outputs/    graphs and confusion matrices
```

## Run it

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

python src/extract_frames.py
python src/split_data.py
python src/train_transfer.py
python src/evaluate.py
python src/realtime.py "path/to/video.mp4"
```

A trained model is included in `models/`, so you can run the real-time demo without training. Run `python src/realtime.py` with no argument to use the webcam. `evaluate.py` and `realtime.py` have a model path at the top that you can change.

## Limitations

- Trained on YouTube street-fight clips, not on CCTV or campus footage. Performance on real surveillance video will likely be lower (domain shift).
- The CNN looks at single frames and does not model motion directly. Averaging frames helps, but a temporal model (LSTM or 3D CNN) would be better.
- The test set is small (293 videos), so one video is about 0.3% accuracy.
- Optional email alert (`src/alert.py`) is a work in progress. It needs SMTP credentials in environment variables.

## Future work

Data augmentation, fine-tuning the MobileNetV2 base, a temporal model, pose-based features, and testing on real surveillance footage with proper permission and privacy safeguards.

## Tech stack

Python, TensorFlow/Keras, OpenCV, MediaPipe, scikit-learn, pandas, matplotlib