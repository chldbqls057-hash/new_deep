"""배경 차분(MOG2) 기반 움직임 탐지. 학습된 모델이 없어도 바로 쓸 수 있는 탐지 수단."""
import cv2


class MotionDetector:
    def __init__(self, min_area: int = 15, max_area: int = 5000, history: int = 300, var_threshold: int = 24):
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=var_threshold, detectShadows=False
        )
        self.min_area = min_area
        self.max_area = max_area

    def detect(self, frame):
        """움직이는 영역의 bounding box 리스트 [(x, y, w, h), ...] 반환."""
        mask = self.bg_subtractor.apply(frame)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, None, iterations=1)
        mask = cv2.dilate(mask, None, iterations=1)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for c in contours:
            area = cv2.contourArea(c)
            if self.min_area <= area <= self.max_area:
                boxes.append(cv2.boundingRect(c))
        return boxes, mask
