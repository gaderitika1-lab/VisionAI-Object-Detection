
from ultralytics import YOLO
import torch
import cv2

print("Loading AI model...")

# Load pretrained YOLO model
model = YOLO("yolo26n.pt")

print("AI model loaded successfully!")

print("PyTorch version:", torch.__version__)
print("OpenCV version:", cv2.__version__)

print("Running on CPU:", not torch.cuda.is_available())

# Test image detection
results = model.predict(
    source="https://ultralytics.com/images/bus.jpg",
    conf=0.25,
    save=True
)

print("Detection completed!")

for result in results:
    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        object_name = model.names[class_id]

        print(
            f"Object: {object_name} | "
            f"Confidence: {confidence:.2f}"
        )

print("Check the runs/detect folder for output.")
