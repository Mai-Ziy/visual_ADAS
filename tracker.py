"""极简 IoU 跟踪器（无第三方依赖）。

它存在的唯一理由：给每个目标攒一段「框高 / 距离随时间变化」的序列，
供 fcw.py 求接近速度。没有跟踪，跳帧检测时框会闪断，斜率算不出来。

两个细节是踩过坑之后加的：
  1) 关联回退：目标近距离快速放大时，相邻两帧的 IoU 会掉到 0.25 以下，
     框被判成"新目标"，历史清零，接近速度归零 —— 正好在最危险的时候失明。
     所以 IoU 配不上时，再退一步用「中心点落在旧框外扩 35% 的区域内」配对。
  2) 类别跳变：同一辆车被在 car / truck 之间来回判，真实高度假设从 1.5m
     跳到 3.2m，换算距离瞬间翻倍，看起来像"猛地倒车"。这里在类别切换时
     按高度比把历史距离整体缩放，保持序列连续；比值过大（>1.8x）则视为
     换了个目标，直接清空历史。
"""

from collections import deque


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = ix2 - ix1, iy2 - iy1
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = float(iw * ih)
    area = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / area if area > 0 else 0.0


def _center(b):
    return (b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5


def center_dist_norm(a, b) -> float:
    """中心点距离，用两框平均对角线长度归一化（尺度无关）。"""
    ax, ay = _center(a)
    bx, by = _center(b)
    dist = ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5
    size = 0.5 * (((a[2] - a[0]) + (a[3] - a[1])) + ((b[2] - b[0]) + (b[3] - b[1])))
    return dist / max(1.0, size)


class Track:
    __slots__ = ("id", "cls", "bbox", "conf", "dist_m", "real_h", "hist", "misses", "hits")

    def __init__(self, tid, det, ts):
        self.id = tid
        self.cls = det.class_name
        self.bbox = det.bbox
        self.conf = det.confidence
        self.dist_m = det.distance_m
        self.real_h = float(getattr(det, "real_h_m", 1.5) or 1.5)
        self.hist = deque(maxlen=16)
        self.hist.append((ts, float(max(1, det.bbox[3] - det.bbox[1])), float(det.distance_m)))
        self.misses = 0
        self.hits = 1

    def update(self, det, ts):
        new_h = float(getattr(det, "real_h_m", 1.5) or 1.5)
        if self.cls != det.class_name and abs(new_h - self.real_h) > 1e-6:
            ratio = new_h / max(1e-3, self.real_h)
            if 1 / 1.8 < ratio < 1.8:
                # 距离与真实高度成正比：h_px 没变，H 变了，距离按比例缩放
                self.hist = deque(
                    ((t, h, d * ratio) for t, h, d in self.hist), maxlen=16
                )
            else:
                self.hist.clear()
            self.real_h = new_h

        self.cls = det.class_name
        self.bbox = det.bbox
        self.conf = det.confidence
        self.dist_m = det.distance_m
        self.hist.append((ts, float(max(1, det.bbox[3] - det.bbox[1])), float(det.distance_m)))
        self.misses = 0
        self.hits += 1

    def mark_missed(self):
        self.misses += 1


class IoUTracker:
    """贪心 IoU 关联 + 中心距回退 + 短时记忆，够用且零依赖。"""

    def __init__(self, iou_thr=0.25, max_age=12, min_hits=2, center_thr=0.35):
        self.iou_thr = iou_thr
        self.max_age = max_age
        self.min_hits = min_hits
        self.center_thr = center_thr
        self.tracks = []
        self._next_id = 1

    def update(self, dets, ts):
        pairs = []
        for di, d in enumerate(dets):
            for ti, t in enumerate(self.tracks):
                if t.cls != d.class_name:
                    continue
                v = iou(t.bbox, d.bbox)
                if v >= self.iou_thr:
                    pairs.append((v, di, ti))
        pairs.sort(reverse=True)

        used_d, used_t = set(), set()
        for _, di, ti in pairs:
            if di in used_d or ti in used_t:
                continue
            self.tracks[ti].update(dets[di], ts)
            dets[di].track_id = self.tracks[ti].id
            used_d.add(di)
            used_t.add(ti)

        # —— 回退：IoU 配不上的，用中心距再配一次 ——
        # 近距离目标每帧会放大 20%~40%，IoU 掉得很快；中心点却几乎不动。
        fallback = []
        for di, d in enumerate(dets):
            if di in used_d:
                continue
            for ti, t in enumerate(self.tracks):
                if ti in used_t or t.cls != d.class_name:
                    continue
                cd = center_dist_norm(t.bbox, d.bbox)
                if cd <= self.center_thr:
                    fallback.append((cd, di, ti))
        fallback.sort()
        for _, di, ti in fallback:
            if di in used_d or ti in used_t:
                continue
            self.tracks[ti].update(dets[di], ts)
            dets[di].track_id = self.tracks[ti].id
            used_d.add(di)
            used_t.add(ti)

        for di, d in enumerate(dets):
            if di in used_d:
                continue
            t = Track(self._next_id, d, ts)
            self._next_id += 1
            d.track_id = t.id
            self.tracks.append(t)

        for ti, t in enumerate(self.tracks):
            if ti not in used_t:
                t.mark_missed()

        self.tracks = [t for t in self.tracks if t.misses <= self.max_age]
        return [t for t in self.tracks if t.hits >= self.min_hits]
