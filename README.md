# ASL Sign Language Recognition using MobileNetV2

This project implements a **real-time American Sign Language (ASL) recognition system** using **MobileNetV2** with **transfer learning** and **data augmentation**. It also includes evaluation with accuracy and confusion matrices.

## Features
- Recognizes 26 ASL letters + SPACE + DEL
- Real-time webcam prediction with smoothing
- Transfer learning with MobileNetV2 backbone
- Fine-tuning for improved accuracy
- Evaluation with accuracy/loss graphs and confusion matrix

## Tech Stack
- Python, TensorFlow, Keras, OpenCV, NumPy, Matplotlib, Seaborn

## Getting Started
1. Clone repository:
   ```bash
   git clone <repo-url>
   cd ASL_Sign_Language_Recognition```
2. Install dependencies:
   ```pip install -r requirements.txt```
3. Prepare dataset in data/ folder
4. Train model:
   ```python src/train.py```
5. Evaluate model:
   ```python src/evaluate.py```
6. Run real-time demo:
   ```python src/inference.py```

## Outputs
- Accuracy and Loss plots: outputs/graphs/accuracy_plot.png, outputs/graphs/loss_plot.png
- Confusion matrix: outputs/graphs/confusion_matrix.png
- Saved model: outputs/saved_models/asl_mobilenetv2_final.keras

## Results
- Stage 1 (Frozen backbone) validation accuracy: ~0.85
- Stage 2 (Fine-tuned top layers) validation accuracy: ~0.92
- Confusion matrix and classification reports available in outputs/graphs/

## Notes
- Webcam demo uses a smoothing window to reduce prediction jitter.
- Designed for educational purposes and real-time interaction.
