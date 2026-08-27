"""ID 추적(tracker.CentroidTracker) + 개체별 활동 상태(활동/관찰 중/사멸 의심) 판정.

판정 규칙:
  - 직전 위치 대비 이동거리 >= move_distance(활동 인정 이동거리) -> 방금 움직임 시각(last_move_ts) 갱신
  - now - last_move_ts <= active_grace(고정 3초, 프레임간 미세 떨림 흡수용 유예) -> "activity"(초록)
  - now - last_move_ts >= death_seconds(사멸 의심 무이동 시간) -> "death_suspect"(빨강)
  - 그 외(움직이지 않은 지 얼마 안 됐지만 사멸 판정 시간에는 못 미침) -> "observing"(노랑, 기본 상태)
"""
import time

from tracker import CentroidTracker

ACTIVE_GRACE_SEC = 3.0  # 스크린샷 UI에 없는 내부 튜닝값: 이 시간 안에 움직였으면 "활동"으로 표시


class ActivityTracker:
    def __init__(self, max_link_distance=48.0, move_distance=5.0, death_seconds=300, max_disappeared=15):
        self.tracker = CentroidTracker(max_disappeared=max_disappeared, max_distance=max_link_distance)
        self.move_distance = move_distance
        self.death_seconds = death_seconds
        self.last_move_ts = {}   # id -> 마지막으로 유의미하게 움직인 시각
        self.first_seen_ts = {}  # id -> 처음 등록된 시각

    def update_settings(self, max_link_distance=None, move_distance=None, death_seconds=None):
        if max_link_distance is not None:
            self.tracker.max_distance = max_link_distance
        if move_distance is not None:
            self.move_distance = move_distance
        if death_seconds is not None:
            self.death_seconds = death_seconds

    def update(self, boxes, now=None):
        """boxes: [(x,y,w,h), ...] -> {id: {"box","state","trail","idle_sec"}}"""
        now = now if now is not None else time.time()
        tracked = self.tracker.update(boxes)

        alive_ids = set(self.tracker.objects.keys())
        for store in (self.last_move_ts, self.first_seen_ts):
            for oid in list(store):
                if oid not in alive_ids:
                    del store[oid]

        result = {}
        for oid, box in tracked.items():
            # tracker.CentroidTracker.update()는 이번 프레임에 실제로 매칭 안 된(사라진) id도
            # 가장 가까운 박스에 억지로 재부착해서 돌려준다 -> 그대로 쓰면 물체가 튀어 새 id가
            # 생길 때 같은 박스가 신규 id + 기존(사라진) id 이중으로 세어진다. disappeared==0
            # (이번 프레임에 진짜로 매칭됨)인 id만 판독 결과에 포함해 이중 계산을 막는다.
            if self.tracker.disappeared.get(oid, 1) != 0:
                continue
            trail = self.tracker.trails.get(oid, [])
            if oid not in self.first_seen_ts:
                self.first_seen_ts[oid] = now
                self.last_move_ts[oid] = now  # 신규 등록 시점부터 무이동 시간 카운트 시작

            if len(trail) >= 2:
                (px, py), (cx, cy) = trail[-2], trail[-1]
                if ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5 >= self.move_distance:
                    self.last_move_ts[oid] = now

            idle = now - self.last_move_ts.get(oid, now)
            if idle <= ACTIVE_GRACE_SEC:
                state = "activity"
            elif idle >= self.death_seconds:
                state = "death_suspect"
            else:
                state = "observing"

            result[oid] = {"box": box, "state": state, "trail": trail, "idle_sec": idle}
        return result
