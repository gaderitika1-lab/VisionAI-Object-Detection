
from ultralytics import YOLO
from pathlib import Path

MODEL_PATH = Path("models/yolo11n.pt")

# Load the AI model only once
model = None


def get_model():
    global model

    if model is None:
        if MODEL_PATH.exists():
            model = YOLO(str(MODEL_PATH))
        else:
            # Downloads pretrained weights automatically
            model = YOLO("yolo11n.pt")
            MODEL_PATH.parent.mkdir(
                parents=True,
                exist_ok=True
            )
            model.save(str(MODEL_PATH))

    return model


def detect_objects(image_path, confidence=0.25):
    ai_model = get_model()

    results = ai_model.predict(
        source=image_path,
        conf=confidence,
        imgsz=640,
        verbose=False
    )

    result = results[0]

    # Create image with bounding boxes
    output_image = result.plot()

    detections = []

    for box in result.boxes:
        class_id = int(box.cls[0])
        score = float(box.conf[0])

        x1, y1, x2, y2 = box.xyxy[0].tolist()

        detections.append({
            "name": ai_model.names[class_id],
            "confidence": round(score * 100, 2),
            "x1": round(x1, 2),
            "y1": round(y1, 2),
            "x2": round(x2, 2),
            "y2": round(y2, 2)
        })

    return output_image, detections
