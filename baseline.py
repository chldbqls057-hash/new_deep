"""빈 여과지 기준영상 캡처 + 기준영상 대비 차분 탐지.

흰개미 투입 전, 빈 페트리디쉬(여과지)만 있는 상태를 30프레임 찍어 평균한 뒤 기준영상으로 저장한다.
이후 매 프레임을 기준영상과 비교(absdiff)해서 달라진 부분(=흰개미)만 뽑아낸다.
motion.py의 MOG2 배경차분과 달리, "처음 한 번 찍어둔 고정 기준"과 비교하므로 카메라·조명·접시
위치를 바꾸지 않는 실험 환경에 적합하고 사멸(정지) 개체도 계속 검출된다.
"""
import cv2
import numpy as np


def _to_ref(frame_bgr):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (5, 5), 0)


class BaselineModel:
    def __init__(self):
        self.ref = None  # float32 그레이스케일 기준영상

    @property
    def ready(self):
        return self.ref is not None

    def capture(self, frames):
        """frames: BGR 프레임 리스트(권장 30장) -> 평균해서 기준영상으로 저장."""
        if not frames:
            raise ValueError("기준영상으로 쓸 프레임이 없습니다.")
        acc = np.zeros_like(_to_ref(frames[0]), dtype=np.float32)
        for f in frames:
            acc += _to_ref(f).astype(np.float32)
        self.ref = acc / len(frames)

    def detect(self, frame_bgr, diff_thresh=35, min_area=60, max_area=2500,
               denoise_strength=5, mask=None):
        """기준영상과의 차이로 개체 후보 박스를 찾는다.

        반환: (boxes, diff_mask) — boxes=[(x,y,w,h), ...], diff_mask=uint8 이진 마스크(시각화용).
        """
        if self.ref is None:
            return [], None

        cur = _to_ref(frame_bgr).astype(np.float32)
        diff = cv2.absdiff(cur, self.ref).astype(np.uint8)
        _, binary = cv2.threshold(diff, diff_thresh, 255, cv2.THRESH_BINARY)

        if mask is not None:
            binary = cv2.bitwise_and(binary, mask)

        k = max(1, int(denoise_strength)) | 1  # 항상 홀수 커널
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for c in contours:
            area = cv2.contourArea(c)
            if min_area <= area <= max_area:
                boxes.append(cv2.boundingRect(c))
        return boxes, binary
