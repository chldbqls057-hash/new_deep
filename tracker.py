"""중심점(centroid) 기반 다중 개체 추적기. 프레임마다 들어오는 박스에 ID를 부여하고 궤적을 기록."""
from collections import OrderedDict

import numpy as np


class CentroidTracker:
    def __init__(self, max_disappeared: int = 15, max_distance: int = 60, trail_len: int = 30):
        self.next_id = 0
        self.objects = OrderedDict()      # id -> centroid
        self.disappeared = OrderedDict()  # id -> 연속으로 안 보인 프레임 수
        self.trails = OrderedDict()       # id -> [centroid, ...]
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.trail_len = trail_len

    def _register(self, centroid):
        self.objects[self.next_id] = centroid
        self.disappeared[self.next_id] = 0
        self.trails[self.next_id] = [centroid]
        self.next_id += 1

    def _deregister(self, object_id):
        del self.objects[object_id]
        del self.disappeared[object_id]
        del self.trails[object_id]

    def update(self, boxes):
        """boxes: [(x, y, w, h), ...] -> {id: (x, y, w, h)}"""
        centroids = np.array([(x + w / 2, y + h / 2) for x, y, w, h in boxes]) if boxes else np.empty((0, 2))

        if len(centroids) == 0:
            for oid in list(self.disappeared):
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    self._deregister(oid)
            return {}

        if not self.objects:
            for c in centroids:
                self._register(tuple(c))
        else:
            ids = list(self.objects.keys())
            existing = np.array(list(self.objects.values()))
            dist = np.linalg.norm(existing[:, None] - centroids[None, :], axis=2)

            rows = dist.min(axis=1).argsort()
            cols = dist.argmin(axis=1)[rows]

            used_rows, used_cols = set(), set()
            for row, col in zip(rows, cols):
                if row in used_rows or col in used_cols or dist[row, col] > self.max_distance:
                    continue
                oid = ids[row]
                self.objects[oid] = tuple(centroids[col])
                self.disappeared[oid] = 0
                self.trails[oid].append(tuple(centroids[col]))
                if len(self.trails[oid]) > self.trail_len:
                    self.trails[oid].pop(0)
                used_rows.add(row)
                used_cols.add(col)

            for row in set(range(dist.shape[0])) - used_rows:
                oid = ids[row]
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    self._deregister(oid)

            for col in set(range(dist.shape[1])) - used_cols:
                self._register(tuple(centroids[col]))

        result = {}
        for oid, centroid in self.objects.items():
            best_idx, best_dist = None, float("inf")
            for i, (x, y, w, h) in enumerate(boxes):
                d = (x + w / 2 - centroid[0]) ** 2 + (y + h / 2 - centroid[1]) ** 2
                if d < best_dist:
                    best_dist, best_idx = d, i
            if best_idx is not None:
                result[oid] = boxes[best_idx]
        return result
