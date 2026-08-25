"""실시간 화질 보정: 디지털 줌(크롭+확대), 샤프닝, 명암 대비 향상(CLAHE).

오스모 웹캠 모드는 해상도(보통 1080p 고정)와 초점/노출을 코드로 더 끌어올릴 수 없어서,
이 세 가지로 체감 화질과 탐지 정확도를 보완한다.
"""
import cv2
import numpy as np

_SHARPEN_KERNEL = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
_clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))


def sharpen(frame):
    return cv2.filter2D(frame, -1, _SHARPEN_KERNEL)


def clahe_contrast(frame):
    """LAB의 L채널에만 CLAHE 적용 -> 색은 유지, 명암 대비만 개선."""
    l, a, b = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB))
    l = _clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def digital_zoom(frame, zoom: float, center=None):
    """중심(또는 지정 좌표) 기준 crop 후 원래 크기로 확대. zoom<=1.0이면 원본 그대로."""
    if zoom <= 1.0:
        return frame
    h, w = frame.shape[:2]
    cx, cy = center if center else (w // 2, h // 2)
    cw, ch = int(w / zoom), int(h / zoom)
    x1 = max(0, min(cx - cw // 2, w - cw))
    y1 = max(0, min(cy - ch // 2, h - ch))
    return cv2.resize(frame[y1:y1 + ch, x1:x1 + cw], (w, h), interpolation=cv2.INTER_CUBIC)


def apply(frame, zoom: float = 1.0, do_sharpen: bool = False, do_clahe: bool = False, center=None):
    out = digital_zoom(frame, zoom, center) if zoom > 1.0 else frame
    if do_clahe:
        out = clahe_contrast(out)
    if do_sharpen:
        out = sharpen(out)
    return out
