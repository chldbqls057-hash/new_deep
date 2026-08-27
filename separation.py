"""접촉(뭉쳐 있는) 개체 자동 분리.

흰개미 여러 마리가 붙어 있으면 하나의 큰 덩어리로 검출된다. 개체 하나의 예상 면적보다
훨씬 큰 블롭만 골라 distanceTransform + watershed로 여러 개로 쪼갠다.
"""
import cv2
import numpy as np

# 분리 민감도: 값이 작을수록 "확실히 여러 마리로 보일 때만" 분리(보수적),
# 값이 클수록 조금만 커도 적극적으로 분리를 시도한다.
_SENSITIVITY = {
    "낮음": {"area_ratio": 1.8, "peak_ratio": 0.6},
    "중간": {"area_ratio": 1.5, "peak_ratio": 0.45},
    "높음": {"area_ratio": 1.2, "peak_ratio": 0.3},
}


def separate(mask, boxes, expected_single_area, sensitivity="낮음"):
    """mask: detect()가 만든 이진 마스크(uint8). boxes: [(x,y,w,h), ...].

    expected_single_area가 없거나(<=0) 분리 대상이 없으면 boxes를 그대로 반환.
    """
    if mask is None or not boxes or not expected_single_area or expected_single_area <= 0:
        return boxes

    cfg = _SENSITIVITY.get(sensitivity, _SENSITIVITY["낮음"])
    area_thresh = expected_single_area * cfg["area_ratio"]

    result = []
    for (x, y, w, h) in boxes:
        area = w * h
        if area < area_thresh:
            result.append((x, y, w, h))
            continue
        split = _split_blob(mask, x, y, w, h, expected_single_area, cfg["peak_ratio"])
        result.extend(split if split else [(x, y, w, h)])
    return result


def _split_blob(mask, x, y, w, h, expected_single_area, peak_ratio):
    """(x,y,w,h) 영역의 마스크 조각을 watershed로 분리해 [(x,y,w,h), ...]를 돌려준다."""
    pad = 4
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(mask.shape[1], x + w + pad), min(mask.shape[0], y + h + pad)
    roi = mask[y0:y1, x0:x1]
    if roi.size == 0:
        return None

    dist = cv2.distanceTransform(roi, cv2.DIST_L2, 5)
    max_val = dist.max()
    if max_val <= 0:
        return None
    _, sure_fg = cv2.threshold(dist, peak_ratio * max_val, 255, 0)
    sure_fg = sure_fg.astype(np.uint8)

    n_labels, markers = cv2.connectedComponents(sure_fg)
    if n_labels <= 2:  # 배경 포함 1개뿐 -> 분리 실패, 원래 박스 유지
        return None

    markers = markers + 1
    unknown = cv2.subtract(cv2.dilate(roi, None, iterations=1), sure_fg)
    markers[unknown == 255] = 0

    roi_bgr = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)
    cv2.watershed(roi_bgr, markers)

    boxes = []
    for label in range(2, n_labels + 1):
        blob = np.uint8(markers == label) * 255
        area = cv2.countNonZero(blob)
        if area < expected_single_area * 0.3:  # 너무 작은 파편은 무시
            continue
        bx, by, bw, bh = cv2.boundingRect(blob)
        boxes.append((bx + x0, by + y0, bw, bh))
    return boxes
