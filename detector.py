"""탐지 파이프라인 코어 로직 (움직임 + YOLO + 추적).

프레임 1장을 받아 오버레이가 그려진 화면과 추적 결과를 돌려주는 부분만 담당한다.
main.py(CLI, cv2 창)와 app.py(UI 임베드 미리보기)가 동일한 로직을 공용으로 사용해서
탐지 결과가 서로 어긋나지 않도록 한다.
"""
import os

import cv2

import yolo_model
from motion import MotionDetector
from tracker import CentroidTracker


class FrameProcessor:
    """카메라/입력 프레임을 받아 탐지 + 추적을 수행하는 상태 저장 객체."""

    def __init__(self, mode="hybrid", weights="models/best.pt", conf=0.25,
                 min_area=15, max_area=5000, infer_every=1, roi=None):
        self.conf = conf
        self.infer_every = max(1, infer_every)
        self.roi = roi  # (x, y, w, h) or None = 전체 화면

        self.use_yolo = mode in ("yolo", "hybrid")
        self.weights_missing = False
        self.model = None
        if self.use_yolo:
            if os.path.exists(weights):
                self.model = yolo_model.load(weights)
            else:
                self.use_yolo = False
                self.weights_missing = True

        self.use_motion = mode in ("motion", "hybrid") or not self.use_yolo
        self.motion_detector = MotionDetector(min_area, max_area) if self.use_motion else None
        self.tracker = CentroidTracker()

        self.frame_idx = 0
        self.last_yolo_boxes = []

    def process(self, frame):
        """frame(줌/화질보정까지 적용된 BGR 이미지)을 받아 (표시용 이미지, {id: (x,y,w,h)})를 반환."""
        display = frame.copy()
        all_boxes = []

        if self.roi is not None:
            rx, ry, rw, rh = self.roi
            detect_frame = frame[ry:ry + rh, rx:rx + rw]
            cv2.rectangle(display, (rx, ry), (rx + rw, ry + rh), (0, 200, 0), 1)
        else:
            rx, ry = 0, 0
            detect_frame = frame

        if self.use_motion:
            m_boxes, _ = self.motion_detector.detect(detect_frame)
            m_boxes = [(x + rx, y + ry, w, h) for x, y, w, h in m_boxes]
            for x, y, w, h in m_boxes:
                cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 255), 1)
            all_boxes.extend(m_boxes)

        if self.use_yolo and self.frame_idx % self.infer_every == 0:
            raw_boxes = yolo_model.detect(self.model, detect_frame, self.conf)
            self.last_yolo_boxes = [(x + rx, y + ry, w, h, label, score) for x, y, w, h, label, score in raw_boxes]
        if self.use_yolo:
            for x, y, w, h, label, score in self.last_yolo_boxes:
                cv2.rectangle(display, (x, y), (x + w, y + h), (0, 0, 255), 2)
                cv2.putText(display, f"{label} {score:.2f}", (x, max(0, y - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            all_boxes.extend([(x, y, w, h) for x, y, w, h, _, _ in self.last_yolo_boxes])

        tracked = self.tracker.update(all_boxes)
        for oid, (x, y, w, h) in tracked.items():
            cx, cy = x + w // 2, y + h // 2
            cv2.circle(display, (cx, cy), 3, (255, 0, 0), -1)
            cv2.putText(display, f"ID {oid}", (x, y + h + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
            trail = self.tracker.trails.get(oid, [])
            for i in range(1, len(trail)):
                cv2.line(display, tuple(map(int, trail[i - 1])), tuple(map(int, trail[i])), (255, 0, 0), 1)

        self.frame_idx += 1
        return display, tracked
