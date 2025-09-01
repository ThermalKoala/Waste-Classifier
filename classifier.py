import cv2
import numpy as np
import tensorflow as tf

# Load the pretrained model (12 waste categories)
model = tf.keras.models.load_model("predictWaste12.h5")

# Define labels
labels = [
    "cardboard","glass","metal","paper",
    "plastic","trash","battery","battery_charged",
    "battery_discharged","bag","can","paper_plate"
]

# Define biodegradability mapping
biodegradability = {
    "cardboard": "Biodegradable",
    "glass": "Non-biodegradable",
    "metal": "Non-biodegradable",
    "paper": "Biodegradable",
    "plastic": "Non-biodegradable",
    "trash": "Non-biodegradable",
    "battery": "Non-biodegradable",
    "battery_charged": "Non-biodegradable",
    "battery_discharged": "Non-biodegradable",
    "bag": "Non-biodegradable",
    "can": "Non-biodegradable",
    "paper_plate": "Biodegradable"
}

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Cannot open webcam.")
    exit()

print("Running... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img = cv2.resize(frame, (224, 224))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    preds = model.predict(img)[0]
    idx = np.argmax(preds)
    label = labels[idx] if idx < len(labels) else f"Class {idx}"

    # Get biodegradability
    bio_status = biodegradability.get(label, "Unknown")

    # Display both on the frame
    cv2.putText(frame, f"{label}: {preds[idx]*100:.1f}%", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"Biodegradability: {bio_status}", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.imshow("Waste Classifier", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
