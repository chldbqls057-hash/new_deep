"""페트리디쉬(여과지가 담긴 접시) 영역 검출.

원형 접시의 안쪽만 판독 대상으로 삼기 위해 (cx, cy, r) 원으로 영역을 표현한다.
자동 검출(Hough Circle)과 수동 지정(UI 드래그) 둘 다 이 원 표현을 공유한다.
"""
import cv2
import numpy as np


def detect_circle(frame_bgr):
    """프레임에서 가장 그럴듯한 원형 접시 경계를 찾는다. 못 찾으면 None.

    반환: (cx, cy, r) 정수 튜플, 원본 frame_bgr 좌표계 기준.
    """
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (9, 9), 2)
    h, w = gray.shape[:2]
    min_r = int(min(h, w) * 0.2)
    max_r = int(min(h, w) * 0.55)

    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1.5, minDist=min(h, w) // 2,
        param1=100, param2=60, minRadius=min_r, maxRadius=max_r,
    )
    if circles is None:
        return None

    # 화면 중앙에 가장 가까운 원을 접시로 간주 (여러 개 검출될 경우 오검출 배제).
    cx0, cy0 = w / 2, h / 2
    best = min(circles[0], key=lambda c: (c[0] - cx0) ** 2 + (c[1] - cy0) ** 2)
    x, y, r = best
    return int(x), int(y), int(r)


def circle_from_drag(x1, y1, x2, y2):
    """드래그 시작점을 중심, 드래그 거리를 반지름으로 하는 원을 만든다."""
    r = int(round(((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5))
    return int(x1), int(y1), max(1, r)


def circle_mask(shape, circle):
    """circle=(cx, cy, r) 내부만 255인 단일채널 마스크를 만든다."""
    h, w = shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    if circle is None:
        mask[:] = 255
        return mask
    cx, cy, r = circle
    cv2.circle(mask, (cx, cy), max(1, r), 255, -1)
    return mask
