"""여과지 실험 판독 파이프라인: 페트리디쉬 마스크 -> 개체 검출(기준영상 차분 / 학습된 YOLO / 둘 다)
-> 접촉개체 분리 -> 추적/상태판정 -> 오버레이 그리기.
app.py의 백그라운드 스레드가 프레임마다 이 클래스 하나만 호출하면 된다.

검출 방식(mode)
  "diff"   : 빈 여과지 기준영상과의 차분만 사용 (학습 없이 바로 동작, 조명 변화에 약함)
  "yolo"   : train.py로 학습한 흰개미 전용 YOLO 가중치만 사용 (기준영상 촬영 불필요)
  "hybrid" : 둘 다 돌려서 합침 (YOLO 결과를 우선하고, YOLO가 놓친 걸 차분 결과로 보완)
YOLO는 정지(사멸 의심)해 있어도 모양만으로 계속 인식하므로, 움직임 여부와 무관하게 프레임마다
박스를 주는 diff 방식과 동일하게 activity_tracker의 무이동시간 기반 판정에 그대로 쓸 수 있다.
"""
import os
import time

import cv2

import petri
import separation
import yolo_model
from activity_tracker import ActivityTracker
from baseline import BaselineModel

STATE_COLOR = {
    "activity": (0, 200, 0),        # 초록 - 활동
    "observing": (0, 210, 230),     # 노랑 - 관찰 중
    "death_suspect": (0, 0, 230),   # 빨강 - 사멸 의심
}
STATE_LABEL = {"activity": "활동", "observing": "관찰", "death_suspect": "사멸의심"}


def _iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _merge_boxes(primary, secondary, overlap_thresh=0.25):
    """primary를 우선하고, secondary 중 primary와 많이 겹치지 않는 것만 추가한다(중복 카운트 방지)."""
    merged = list(primary)
    for b in secondary:
        if all(_iou(b, p) < overlap_thresh for p in primary):
            merged.append(b)
    return merged


class ExperimentProcessor:
    def __init__(self, baseline: BaselineModel, petri_circle=None, **settings):
        self.baseline = baseline
        self.petri_circle = petri_circle
        self.settings = {
            "death_seconds": 300,
            "min_area": 60,
            "max_area": 2500,
            "diff_thresh": 35,
            "denoise_strength": 5,
            "link_distance": 48.0,
            "move_distance": 5.0,
            "expected_count": 0,
            "show_mask": False,
            "auto_separate": True,
            "separation_sensitivity": "낮음",
            "mode": "yolo",             # "diff" | "yolo" | "hybrid"
            "weights_path": os.path.join("models", "best.pt"),
            "yolo_conf": 0.25,
            "infer_every": 1,           # N프레임마다 1번만 검출/추적 갱신 (카메라 여러 대 동시 처리 시 부하 완화용)
        }
        self.settings.update(settings)
        self.frame_idx = 0
        self._last_result = None  # (counts, tracked) 캐시 - infer_every로 건너뛴 프레임에 재사용
        self.activity_tracker = ActivityTracker(
            max_link_distance=self.settings["link_distance"],
            move_distance=self.settings["move_distance"],
            death_seconds=self.settings["death_seconds"],
        )
        self._mask_cache_shape = None
        self._mask = None

        self.yolo_model = None
        self.yolo_missing = False
        self._loaded_weights_path = None
        self._ensure_yolo_model()

    def update_settings(self, **kwargs):
        self.settings.update({k: v for k, v in kwargs.items() if v is not None})
        self.activity_tracker.update_settings(
            max_link_distance=self.settings["link_distance"],
            move_distance=self.settings["move_distance"],
            death_seconds=self.settings["death_seconds"],
        )
        self._ensure_yolo_model()

    def _ensure_yolo_model(self):
        """mode가 yolo/hybrid인데 가중치 경로가 바뀌었으면 (다시) 로드한다."""
        if self.settings["mode"] not in ("yolo", "hybrid"):
            return
        path = self.settings["weights_path"]
        if path == self._loaded_weights_path and (self.yolo_model is not None or self.yolo_missing):
            return
        if not os.path.exists(path):
            self.yolo_model = None
            self.yolo_missing = True
            self._loaded_weights_path = path
            return
        self.yolo_model = yolo_model.load(path)
        self.yolo_missing = False
        self._loaded_weights_path = path

    def set_petri_circle(self, circle):
        self.petri_circle = circle
        self._mask = None  # 재계산 유도

    def _mask_for(self, frame):
        if self._mask is not None and self._mask_cache_shape == frame.shape[:2]:
            return self._mask
        self._mask = petri.circle_mask(frame.shape, self.petri_circle)
        self._mask_cache_shape = frame.shape[:2]
        return self._mask

    @staticmethod
    def _center_in_mask(box, mask):
        x, y, w, h = box
        cx, cy = int(x + w / 2), int(y + h / 2)
        if cy < 0 or cy >= mask.shape[0] or cx < 0 or cx >= mask.shape[1]:
            return False
        return mask[cy, cx] > 0

    def process(self, frame_bgr):
        """반환: (display_bgr, counts, tracked)"""
        s = self.settings
        mode = s["mode"]
        mask = self._mask_for(frame_bgr)

        self.frame_idx += 1
        infer_every = max(1, int(s["infer_every"]))
        run_inference = self._last_result is None or (self.frame_idx % infer_every == 0)

        diff_mask = None
        if run_inference:
            diff_boxes, diff_mask = [], None
            if mode in ("diff", "hybrid") and self.baseline.ready:
                diff_boxes, diff_mask = self.baseline.detect(
                    frame_bgr, s["diff_thresh"], s["min_area"], s["max_area"], s["denoise_strength"], mask
                )

            yolo_boxes = []
            if mode in ("yolo", "hybrid") and self.yolo_model is not None:
                # 개체 최소/최대 면적(px²) 필터는 diff(기준영상 차분) 잡음 억제용으로 만든 값이라
                # 여기서는 적용하지 않는다: 학습 이미지(보통 640x640)와 실제 카메라 해상도(예: 1920x1080)가
                # 달라서 같은 흰개미라도 박스 면적이 몇 배 차이 날 수 있고, 그 결과 진짜 검출까지
                # 죄다 걸러지는 문제가 있었다. YOLO는 신뢰도(yolo_conf)로 이미 걸러졌으므로 면적은
                # 페트리디쉬 밖으로 벗어난 검출만 제외하는 데 쓴다.
                raw = yolo_model.detect(self.yolo_model, frame_bgr, s["yolo_conf"])
                for x, y, w, h, _label, _score in raw:
                    if self._center_in_mask((x, y, w, h), mask):
                        yolo_boxes.append((x, y, w, h))

            if mode == "yolo":
                boxes = yolo_boxes
            elif mode == "diff":
                boxes = diff_boxes
            else:  # hybrid: YOLO 결과를 우선(더 정확), diff는 YOLO가 놓친 것만 보완
                boxes = _merge_boxes(yolo_boxes, diff_boxes)

            if s["auto_separate"] and diff_mask is not None and mode in ("diff", "hybrid"):
                # 예상 투입 개체 수가 주어졌으면 "지금 보이는 전체 면적 / 예상 마리 수"가 더 정확한
                # 개체당 면적 추정치가 된다. 없으면 최소/최대 면적의 중간값으로 근사한다.
                # (YOLO는 개체를 이미 따로따로 인식하므로 diff 유래 박스에만 분리를 적용한다.)
                if s["expected_count"] > 0 and boxes:
                    total_area = sum(w * h for _, _, w, h in boxes)
                    expected_single_area = max(s["min_area"], total_area / s["expected_count"])
                else:
                    expected_single_area = (s["min_area"] + s["max_area"]) / 2
                boxes = separation.separate(diff_mask, boxes, expected_single_area, s["separation_sensitivity"])

            tracked = self.activity_tracker.update(boxes, now=time.time())
            counts = {"activity": 0, "observing": 0, "death_suspect": 0}
            for info in tracked.values():
                counts[info["state"]] += 1
            self._last_result = (counts, tracked)
        else:
            # infer_every로 건너뛴 프레임: 검출/추적은 다시 안 돌리고 마지막 결과를 그대로 재사용
            # (카메라 여러 대를 한 PC에서 동시에 돌릴 때 CPU 부하를 줄이기 위함)
            counts, tracked = self._last_result

        display = frame_bgr.copy()
        if s["show_mask"] and diff_mask is not None:
            overlay = display.copy()
            overlay[diff_mask > 0] = (255, 128, 0)
            display = cv2.addWeighted(overlay, 0.35, display, 0.65, 0)

        if self.petri_circle is not None:
            cx, cy, r = self.petri_circle
            cv2.circle(display, (cx, cy), r, (0, 200, 0), 2)

        for oid, info in tracked.items():
            state = info["state"]
            x, y, w, h = info["box"]
            color = STATE_COLOR[state]
            cx, cy = x + w // 2, y + h // 2
            cv2.rectangle(display, (x, y), (x + w, y + h), color, 2)
            cv2.putText(display, f"{STATE_LABEL[state]} #{oid}", (x, max(0, y - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
            trail = info["trail"]
            for i in range(1, len(trail)):
                cv2.line(display, tuple(map(int, trail[i - 1])), tuple(map(int, trail[i])), color, 1)

        return display, counts, tracked
