"""YOLOv11(ultralytics) 가중치 로드 및 추론. train.py로 학습한 .pt 파일을 그대로 사용."""


def load(weights_path: str):
    from ultralytics import YOLO
    return YOLO(weights_path)


def detect(model, frame, conf: float = 0.25):
    """추론 결과를 (x, y, w, h, label, confidence) 리스트로 변환."""
    result = model.predict(frame, conf=conf, verbose=False)[0]
    names = result.names
    boxes = []
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        label = names[int(box.cls[0])]
        score = float(box.conf[0])
        boxes.append((int(x1), int(y1), int(x2 - x1), int(y2 - y1), label, score))
    return boxes
