import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

def plot_history(history, save_dir="outputs/graphs/"):
    os.makedirs(save_dir, exist_ok=True)
    plt.figure()
    plt.plot(history.history['accuracy'], label="Train Accuracy")
    plt.plot(history.history['val_accuracy'], label="Val Accuracy")
    plt.legend()
    plt.savefig(os.path.join(save_dir, "accuracy_plot.png"))
    plt.close()

    plt.figure()
    plt.plot(history.history['loss'], label="Train Loss")
    plt.plot(history.history['val_loss'], label="Val Loss")
    plt.legend()
    plt.savefig(os.path.join(save_dir, "loss_plot.png"))
    plt.close()

def evaluate_model(model, val_ds, class_names):
    y_true, y_pred = [], []
    for batch_images, batch_labels in val_ds:
        preds = model.predict(batch_images, verbose=0)
        y_true.extend(batch_labels.numpy())
        y_pred.extend(np.argmax(preds, axis=1))
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12,10))
    sns.heatmap(cm, cmap='Blues', fmt='d', xticklabels=class_names, yticklabels=class_names)
    plt.savefig("outputs/graphs/confusion_matrix.png")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=3))
