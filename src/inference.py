import cv2
import numpy as np
import tensorflow as tf
from collections import deque, Counter
from src.model import IMG_SIZE

SMOOTHING_WINDOW = 7
CLASS_NAMES = [ ... ]  # same as before

def preprocess_roi(roi_bgr):
    img_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, IMG_SIZE)
    img_batch = np.expand_dims(img_resized.astype("float32"), axis=0)
    return img_batch

def get_smoothed_prediction(history):
    if not history:
        return None
    counter = Counter(history)
    label, _ = counter.most_common(1)[0]
    return label

# This is a live demo of the ASL prediction
# needs to run locally, not supported on google collab due to access restrictions
import cv2
import numpy as np
import tensorflow as tf
from collections import deque, Counter

IMG_SIZE = (160, 160)

CLASS_NAMES = [
    'A', 'B', 'C', 'D', 'DEL', 'E', 'F', 'G', 'H', 'I', 'J', 'K',
    'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'SPACE', 'T', 'U',
    'V', 'W', 'X', 'Y', 'Z'
]

MODEL_PATH = "\content\asl_mobilenetv2_final.keras"  # adjust if needed

SMOOTHING_WINDOW = 7

model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded.")


def preprocess_roi(roi_bgr):
    img_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, IMG_SIZE)
    img_resized = img_resized.astype("float32")
    img_batch = np.expand_dims(img_resized, axis=0)
    return img_batch

def get_smoothed_prediction(history):
    if not history:
        return None
    counter = Counter(history)
    label, _ = counter.most_common(1)[0]
    return label

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Press 'q' to quit.")
print("Show your hand sign inside the green box.")

prediction_history = deque(maxlen=SMOOTHING_WINDOW)
typed_text = ""

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    frame = cv2.flip(frame, 1)

    h, w, _ = frame.shape

    box_size = min(h, w) // 2
    x1 = w // 2 - box_size // 2
    y1 = h // 2 - box_size // 2
    x2 = x1 + box_size
    y2 = y1 + box_size

    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    roi = frame[y1:y2, x1:x2]

    pred_label = None
    pred_conf = None

    if roi.size != 0:
        img_batch = preprocess_roi(roi)
        preds = model.predict(img_batch, verbose=0)
        pred_idx = int(np.argmax(preds[0]))
        pred_conf = float(preds[0][pred_idx])
        pred_label = CLASS_NAMES[pred_idx]

        prediction_history.append(pred_label)
        smooth_label = get_smoothed_prediction(prediction_history)

        if pred_conf > 0.9 and smooth_label is not None:
            if smooth_label == "SPACE":
                if not typed_text.endswith(" "):
                    typed_text += " "
            elif smooth_label == "DEL":
                typed_text = typed_text[:-1]
            else:
                if not typed_text.endswith(smooth_label):
                    typed_text += smooth_label

        pred_text = f"{pred_label} ({pred_conf*100:.1f}%)"
        cv2.putText(
            frame,
            pred_text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )

    cv2.putText(
        frame,
        f"Text: {typed_text}",
        (10, h - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    cv2.imshow("ASL Real-Time Recognition", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
