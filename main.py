import cv2
import numpy as np
import argparse
import time
import sys
import csv
import os
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from tracker import IoUTracker
from fcw import FCW, FCWConfig, lane_metrics, ENABLE_SIDE_CROSS_WARN

# ---------------------------------------------------------------------------
# Optional YOLO import — gracefully degrade if not installed
# ---------------------------------------------------------------------------
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("[WARN] ultralytics not installed. Run: pip install ultralytics")
    print("[WARN] RKNN (.rknn) NPU mode does not need ultralytics; continuing.\n")


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class LaneData:
    left_line: Optional[np.ndarray] = None
    right_line: Optional[np.ndarray] = None
    center_offset: float = 0.0
    curvature: float = 0.0
    left_conf: float = 0.0
    right_conf: float = 0.0
    lane_width_px: float = 0.0
    vanish_y: float = 0.0
    departure: str = "CENTER"


@dataclass
class VehicleDetection:
    class_name: str
    confidence: float
    bbox: tuple
    distance_m: float
    color: tuple = (0, 200, 255)
    in_lane: bool = False
    risk_score: float = 0.0
    speed_kmh: float = 0.0
    track_id: int = -1
    overlap: float = 0.0
    lat: float = 0.0
    crossing: bool = False      # 正在压我方车道线（邻道车压线告警）
    clipped: bool = False       # 框被画面左右边缘截断（中心不可信）
    real_h_m: float = 1.5       # 该类目标的真实高度假设，追踪器做类别切换时要用


@dataclass
class SystemState:
    fps: float = 0.0
    frame_count: int = 0
    detections: list = field(default_factory=list)
    lane: LaneData = field(default_factory=LaneData)
    threat_level: str = "SAFE"
    speed_kmh: float = 0.0
    uptime_s: float = 0.0
    lane_visible: bool = False
    traffic_light_state: str = "UNKNOWN"
    closest_distance_m: float = float("inf")
    ttc_s: float = float("inf")
    ego_speed_kmh: float = 0.0
    stage: int = 0
    alert_action: str = "keep"
    closing_kmh: float = 0.0
    target_id: int = -1
    video_ts: float = 0.0
    side_warn: bool = False
    side_enabled: bool = False
    side_id: int = -1
    side_hold_s: float = 0.0
    side_dist_m: float = float("inf")
    # 当前接近速度下的三级触发距离（米），由 fcw 的制动距离模型给出
    need_warn: float = 0.0
    need_decel: float = 0.0
    need_brake: float = 0.0


# ---------------------------------------------------------------------------
# Event Logger
# ---------------------------------------------------------------------------

class EventLogger:
    def __init__(self, output_path: str = "session_events.csv"):
        self.path = output_path
        self._last_level = "SAFE"
        self._file = open(self.path, "w", newline="")
        self._writer = csv.writer(self._file)
        self._last_side = False
        self._writer.writerow([
            "timestamp_s", "event", "closest_m", "ego_speed_kmh",
            "lane_pos", "traffic_light", "side_hold_s"
        ])
        print(f"[INFO] Event log: {os.path.abspath(self.path)}")

    def log(self, state: "SystemState"):
        level = state.threat_level
        if level in ("WARN", "DECEL", "BRAKE") and level != self._last_level:
            self._writer.writerow([
                f"{state.video_ts:.1f}",
                level,
                f"{state.closest_distance_m:.1f}" if state.closest_distance_m != float("inf") else "N/A",
                f"{state.ego_speed_kmh:.1f}",
                state.lane.departure,
                state.traffic_light_state,
                "",
            ])
            self._file.flush()

        # 邻道车压线：独立事件，和三级告警并列记录（只记进入时刻）
        if state.side_warn and not self._last_side:
            self._writer.writerow([
                f"{state.video_ts:.1f}",
                "SIDE",
                f"{state.side_dist_m:.1f}" if state.side_dist_m != float("inf") else "N/A",
                f"{state.ego_speed_kmh:.1f}",
                state.lane.departure,
                state.traffic_light_state,
                f"{state.side_hold_s:.1f}",
            ])
            self._file.flush()
        self._last_side = state.side_warn

        self._last_level = level

    def close(self):
        self._file.close()
        print(f"[INFO] Events saved to: {self.path}")


# ---------------------------------------------------------------------------
# Ego Speed Estimation via Optical Flow (Optimized)
# ---------------------------------------------------------------------------

class EgoSpeedEstimator:
    PIXELS_PER_METER = 8.0
    SMOOTH = 15

    def __init__(self):
        self._prev_gray = None
        self._prev_pts = None
        self._speed_buf = deque(maxlen=self.SMOOTH)
        self._frame_counter = 0

        self._lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
        )

        self._feature_params = dict(
            maxCorners=80,
            qualityLevel=0.3,
            minDistance=10,
            blockSize=7,
        )

    def update(self, frame: np.ndarray, dt: float) -> float:
        self._frame_counter += 1

        # Reduce work: resize frame and keep lower half only
        small = cv2.resize(frame, (640, 360))
        small = small[180:, :]  # lower half
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        if self._prev_gray is None or self._prev_pts is None or len(self._prev_pts) < 10:
            self._prev_gray = gray
            self._prev_pts = cv2.goodFeaturesToTrack(gray, mask=None, **self._feature_params)
            return 0.0

        new_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray, gray, self._prev_pts, None, **self._lk_params
        )

        if new_pts is None or status is None:
            self._prev_gray = gray
            self._prev_pts = None
            return 0.0

        good_old = self._prev_pts[status == 1]
        good_new = new_pts[status == 1]

        if len(good_old) < 5:
            self._prev_gray = gray
            self._prev_pts = cv2.goodFeaturesToTrack(gray, mask=None, **self._feature_params)
            return 0.0

        displacements = np.linalg.norm(good_new - good_old, axis=1)
        median_disp = float(np.median(displacements))

        speed_mps = (median_disp / self.PIXELS_PER_METER) / max(dt, 1e-6)
        speed_kmh = speed_mps * 3.6
        self._speed_buf.append(speed_kmh)

        if self._frame_counter % 10 == 0:
            self._prev_pts = cv2.goodFeaturesToTrack(gray, mask=None, **self._feature_params)
        else:
            self._prev_pts = good_new.reshape(-1, 1, 2)

        self._prev_gray = gray
        return round(float(np.mean(self._speed_buf)), 1) if self._speed_buf else 0.0


# ---------------------------------------------------------------------------
# Traffic Light Classifier
# ---------------------------------------------------------------------------

class TrafficLightClassifier:
    @staticmethod
    def classify(frame: np.ndarray, bbox: tuple) -> str:
        x1, y1, x2, y2 = bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return "UNKNOWN"

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        h, w = hsv.shape[:2]
        if h < 6:
            return "UNKNOWN"

        third = h // 3

        def count_color(region, lower, upper):
            mask = cv2.inRange(region, lower, upper)
            return cv2.countNonZero(mask)

        red_lo1 = np.array([0, 120, 100])
        red_hi1 = np.array([10, 255, 255])
        red_lo2 = np.array([160, 120, 100])
        red_hi2 = np.array([180, 255, 255])
        yellow_lo = np.array([15, 100, 100])
        yellow_hi = np.array([40, 255, 255])
        green_lo = np.array([40, 60, 100])
        green_hi = np.array([90, 255, 255])

        top = hsv[0:third, :]
        mid = hsv[third:2 * third, :]
        bottom = hsv[2 * third:, :]

        r = count_color(top, red_lo1, red_hi1) + count_color(top, red_lo2, red_hi2)
        y = count_color(mid, yellow_lo, yellow_hi)
        g = count_color(bottom, green_lo, green_hi)

        total = max(r + y + g, 1)
        if r / total > 0.25:
            return "RED"
        if y / total > 0.20:
            return "YELLOW"
        if g / total > 0.15:
            return "GREEN"
        return "UNKNOWN"


# ---------------------------------------------------------------------------
# TTC
# ---------------------------------------------------------------------------

def compute_ttc(distance_m: float, ego_speed_kmh: float, target_speed_kmh: float = 0.0) -> float:
    rel_speed_kmh = ego_speed_kmh - target_speed_kmh
    if rel_speed_kmh <= 0.5:
        return float("inf")
    rel_speed_mps = rel_speed_kmh / 3.6
    return round(distance_m / rel_speed_mps, 1)


# ---------------------------------------------------------------------------
# Lane Detection (Optimized)
# ---------------------------------------------------------------------------

class LaneDetector:
    def __init__(self, frame_h: int, frame_w: int):
        self.h = frame_h
        self.w = frame_w

        self.left_buf = deque(maxlen=10)
        self.right_buf = deque(maxlen=10)

        self.last_good_left = None
        self.last_good_right = None
        self.last_lane_width = None
        self.last_vanish_y = None

    def process(self, frame: np.ndarray):
        # Run Canny + Hough on half resolution (~11ms instead of ~80-380ms on RK3566 CPU).
        # Line coordinates are mapped back to the original frame scale before classification,
        # so lane_metrics / FCW consume full-frame coordinates as usual.
        s = 0.5
        sw, sh = max(2, int(round(self.w * s))), max(2, int(round(self.h * s)))
        small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = self._adaptive_canny(blurred)
        masked = self._roi(edges)

        min_len = max(14, int(sw * 0.05))
        lines = cv2.HoughLinesP(
            masked,
            rho=1,
            theta=np.pi / 90,
            threshold=15,
            minLineLength=min_len,
            maxLineGap=int(min_len * 2)
        )
        if lines is not None:
            lines = (np.asarray(lines).reshape(-1, 4).astype(np.float32) / s).reshape(-1, 1, 4)

        data = self._classify_lines(lines)
        data = self._recover_missing_lane(data)
        edge_bgr = cv2.cvtColor(masked, cv2.COLOR_GRAY2BGR)
        if edge_bgr.shape[0] != self.h or edge_bgr.shape[1] != self.w:
            edge_bgr = cv2.resize(edge_bgr, (self.w, self.h), interpolation=cv2.INTER_NEAREST)

        return data, edge_bgr

    def _adaptive_canny(self, gray: np.ndarray) -> np.ndarray:
        median_val = np.median(gray)
        lower = int(max(0, 0.66 * median_val))
        upper = int(min(255, 1.33 * median_val))
        return cv2.Canny(gray, lower, upper)

    def _roi(self, edges: np.ndarray) -> np.ndarray:
        mask = np.zeros_like(edges)
        h, w = edges.shape

        # ROI 上沿从 0.58h 提到 0.52h：原来只喂给拟合画面下方 42%，
        # 车道线只能外推很短一段，看起来就是"识别长度很短"。
        pts = np.array([[
            (int(w * 0.06), h),
            (int(w * 0.94), h),
            (int(w * 0.62), int(h * 0.52)),
            (int(w * 0.38), int(h * 0.52)),
        ]], dtype=np.int32)

        cv2.fillPoly(mask, pts, 255)
        return cv2.bitwise_and(edges, mask)

    def _classify_lines(self, lines) -> LaneData:
        data = LaneData()
        if lines is None:
            return data

        left_lines, right_lines = [], []
        cx = self.w / 2

        # OpenCV >= 4.5 的 HoughLinesP 返回 (N, 4)；旧版本返回 (N, 1, 4)。
        # 统一压成 (N, 4)，避免在新版上 line[0] 拿到标量而不是坐标数组。
        segments = np.asarray(lines).reshape(-1, 4)

        for seg in segments:
            x1, y1, x2, y2 = int(seg[0]), int(seg[1]), int(seg[2]), int(seg[3])

            if x1 == x2:
                continue

            slope = (y2 - y1) / (x2 - x1)
            intercept = y1 - slope * x1
            length = np.hypot(x2 - x1, y2 - y1)

            if abs(slope) < 0.35:
                continue

            # 用线段中点判左右，而不是要求两个端点都在中轴同侧。
            # 原来的写法会把"从左边缘一直伸到画面中间"的长线段整条丢掉，
            # 越长的车道线越容易被丢，正好解释了识别长度短的问题。
            xm = (x1 + x2) * 0.5
            if slope < 0 and xm < cx:
                left_lines.append((slope, intercept, length))
            elif slope > 0 and xm > cx:
                right_lines.append((slope, intercept, length))

        left_avg = self._weighted_avg(left_lines)
        right_avg = self._weighted_avg(right_lines)

        if left_avg is not None:
            self.left_buf.append(left_avg)
            data.left_conf = min(1.0, len(left_lines) / 6)

        if right_avg is not None:
            self.right_buf.append(right_avg)
            data.right_conf = min(1.0, len(right_lines) / 6)

        smooth_left = np.mean(self.left_buf, axis=0) if self.left_buf else None
        smooth_right = np.mean(self.right_buf, axis=0) if self.right_buf else None

        y_bottom = self.h
        y_top = int(self.h * 0.49)   # 车道线往上多外推 11% 画面高度

        if smooth_left is not None:
            data.left_line = self._slope_to_coords(smooth_left, y_bottom, y_top)
            self.last_good_left = data.left_line

        if smooth_right is not None:
            data.right_line = self._slope_to_coords(smooth_right, y_bottom, y_top)
            self.last_good_right = data.right_line

        if data.left_line is not None and data.right_line is not None:
            left_x = data.left_line[0]
            right_x = data.right_line[0]
            lane_mid = (left_x + right_x) / 2.0
            data.lane_width_px = abs(right_x - left_x)
            self.last_lane_width = data.lane_width_px

            offset_px = lane_mid - cx
            data.center_offset = offset_px / max(data.lane_width_px, 1) * 3.7

            if abs(data.center_offset) < 0.20:
                data.departure = "CENTER"
            elif data.center_offset > 0:
                data.departure = "RIGHT"
            else:
                data.departure = "LEFT"

        return data

    def _vanish_y(self, left, right):
        """两条车道线的交点 y（≈地平线）。平行/发散时返回 None。"""
        try:
            xl, y1l, x2l, y2l = [float(v) for v in left[:4]]
            xr, y1r, x2r, y2r = [float(v) for v in right[:4]]
            kl = (x2l - xl) / (y2l - y1l) if abs(y2l - y1l) > 1e-6 else None
            kr = (x2r - xr) / (y2r - y1r) if abs(y2r - y1r) > 1e-6 else None
            if kl is None or kr is None or abs(kl - kr) < 1e-6:
                return None
            return y1l + (xr - xl) / (kl - kr)
        except Exception:
            return None

    def _recover_missing_lane(self, data: LaneData) -> LaneData:
        if data.left_line is None and self.last_good_left is not None:
            data.left_line = self.last_good_left
            data.left_conf *= 0.6

        if data.right_line is None and self.last_good_right is not None:
            data.right_line = self.last_good_right
            data.right_conf *= 0.6

        if data.left_line is not None and data.right_line is not None:
            left_x = data.left_line[0]
            right_x = data.right_line[0]
            data.lane_width_px = abs(right_x - left_x)
            self.last_lane_width = data.lane_width_px

            cx = self.w / 2
            lane_mid = (left_x + right_x) / 2.0
            offset_px = lane_mid - cx
            data.center_offset = offset_px / max(data.lane_width_px, 1) * 3.7

            # 消失点 y = 地平线在该帧的位置。两条线的交点，只由几何决定，
            # 单侧丢线时靠它把「记忆车道宽」外推到目标所在行，替代不可靠的历史老线。
            yv = self._vanish_y(data.left_line, data.right_line)
            if yv is not None and 0.15 * self.h < yv < 0.95 * self.h:
                self.last_vanish_y = (yv if self.last_vanish_y is None
                                      else 0.8 * self.last_vanish_y + 0.2 * yv)

        if self.last_vanish_y is not None:
            data.vanish_y = self.last_vanish_y
        else:
            data.vanish_y = 0.46 * self.h

        # 单侧丢线时把测宽记忆带上（标量，比历史线的位置安全得多）
        if data.lane_width_px <= 1.0 and self.last_lane_width:
            data.lane_width_px = self.last_lane_width

            if abs(data.center_offset) < 0.20:
                data.departure = "CENTER"
            elif data.center_offset > 0:
                data.departure = "RIGHT"
            else:
                data.departure = "LEFT"

        return data

    @staticmethod
    def _weighted_avg(lines):
        if not lines:
            return None

        slopes, intercepts, lengths = zip(*lines)
        total = sum(lengths)
        s = sum(sl * l for sl, l in zip(slopes, lengths)) / total
        i = sum(ic * l for ic, l in zip(intercepts, lengths)) / total
        return (s, i)

    @staticmethod
    def _slope_to_coords(params, y1, y2):
        slope, intercept = params
        if abs(slope) < 1e-6:
            return None

        x1 = int((y1 - intercept) / slope)
        x2 = int((y2 - intercept) / slope)
        return np.array([x1, y1, x2, y2])


# ---------------------------------------------------------------------------
# Vehicle Detection (Optimized YOLO)
# ---------------------------------------------------------------------------

VEHICLE_CLASSES = {
    "car": (0, 180, 255),
    "truck": (0, 140, 255),
    "bus": (255, 140, 0),
    "motorcycle": (0, 255, 120),
    "bicycle": (80, 255, 80),
    "person": (255, 80, 80),
    "traffic light": (255, 255, 0),
    "stop sign": (0, 60, 255),
}

# 各类目标的真实高度（米），用于单目测距 dist = H*f/h。
# 货车/客车原来和轿车一样按 1.5m 算，距离会被低估一半以上。
CLASS_HEIGHT_M = {
    "car": 1.5,
    "truck": 3.2,
    "bus": 3.2,
    "motorcycle": 1.5,
    "bicycle": 1.7,
    "person": 1.7,
}

class VehicleDetector:
    def __init__(self, model_name: str = "yolov8n.pt", conf_threshold: float = 0.40,
                 yolo_size: int = 640, focal_px: float = 700.0, backend: str = "auto"):
        from rknn_detector import default_rknn_model_path
        default_rknn = default_rknn_model_path()

        # Resolve which inference backend to use.
        use_rknn = False
        rknn_path = model_name if model_name.endswith(".rknn") else default_rknn
        if model_name.endswith(".rknn") or backend == "rknn":
            use_rknn = True
        elif backend == "auto" and os.path.isfile(default_rknn):
            import importlib.util
            use_rknn = importlib.util.find_spec("rknnlite") is not None

        if use_rknn:
            try:
                from rknn_detector import RKNPYOLO
                print(f"[INFO] Loading RKNN NPU model: {rknn_path} ...")
                self.model = RKNPYOLO(rknn_path, conf_threshold)
                self.backend = "rknn"
            except Exception as e:
                if backend == "rknn" or model_name.endswith(".rknn"):
                    raise
                print(f"[WARN] RKNN backend unavailable ({e}); falling back to Ultralytics.")
                use_rknn = False

        if not use_rknn:
            if not YOLO_AVAILABLE:
                raise RuntimeError("ultralytics not installed (or pass --backend rknn with a .rknn model)")
            print(f"[INFO] Loading YOLO model: {model_name} ...")
            self.model = YOLO(model_name)
            self.backend = "ultralytics"

        print(f"[INFO] Detector backend: {self.backend}")
        self.conf = conf_threshold
        self.yolo_size = yolo_size
        # 单目测距只剩焦距这一个自由参数：dist = H*f/h。
        # f 无法从单张图里推出来（f 和 Z 在成像方程里是可交换的），
        # 只能按常见 720p 车载广角给个先验，再用 --focal 标定。
        self.focal_px = float(focal_px)
        self._class_ids = None
        print("[INFO] YOLO ready.\n")

    def _vehicle_class_ids(self):
        if self._class_ids is None:
            self._class_ids = [i for i, n in self.model.names.items()
                               if any(k in n.lower() for k in VEHICLE_CLASSES)]
        return self._class_ids

    def detect(self, frame: np.ndarray, lane: Optional[LaneData] = None) -> list:
        orig_h, orig_w = frame.shape[:2]
        size = self.yolo_size

        # letterbox：保持长宽比缩放到正方形画布后居中补边。
        # 原来是 cv2.resize(frame,(640,640)) 直接拉伸，16:9 画面被纵向拉长 2 倍，
        # 远处车辆被压扁、尺度先验失真，只剩近处大目标能被检出。
        r = min(size / orig_w, size / orig_h)
        nw, nh = max(1, int(round(orig_w * r))), max(1, int(round(orig_h * r)))
        canvas = np.full((size, size, 3), 114, np.uint8)
        dx, dy = (size - nw) // 2, (size - nh) // 2
        canvas[dy:dy + nh, dx:dx + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)

        results = self.model(canvas, verbose=False, conf=self.conf,
                             iou=0.45, max_det=40, classes=self._vehicle_class_ids())[0]

        detections = []

        for box in results.boxes:
            cls_id = int(box.cls[0])
            cls_name = self.model.names[cls_id].lower()

            relevant = any(k in cls_name for k in VEHICLE_CLASSES)
            if not relevant:
                continue

            conf = float(box.conf[0])
            bx1, by1, bx2, by2 = box.xyxy[0]

            # 从 letterbox 画布坐标还原到原图坐标
            x1 = int((float(bx1) - dx) / r)
            x2 = int((float(bx2) - dx) / r)
            y1 = int((float(by1) - dy) / r)
            y2 = int((float(by2) - dy) / r)
            x1, x2 = max(0, min(orig_w - 1, x1)), max(0, min(orig_w - 1, x2))
            y1, y2 = max(0, min(orig_h - 1, y1)), max(0, min(orig_h - 1, y2))

            box_h = max(y2 - y1, 1)
            focal_px = self.focal_px

            # 按类别给真实高度：原来 car/truck/bus 一律按 1.5m 算，
            # 一辆 3.5m 高的货车会被算成"距离只有实际的一半"，
            # 于是 30 米外的货车显示 14 米，直接落进减速/急刹门限。
            real_h_m = CLASS_HEIGHT_M.get(cls_name, 1.5)

            dist = (real_h_m * focal_px) / box_h
            color = VEHICLE_CLASSES.get(cls_name, (200, 200, 200))

            det = VehicleDetection(
                class_name=cls_name,
                confidence=conf,
                bbox=(x1, y1, x2, y2),
                distance_m=round(dist, 1),
                color=color,
                clipped=bool(x1 <= 2 or x2 >= orig_w - 3),
                real_h_m=real_h_m,
            )

            if lane is not None:
                m = lane_metrics(det.bbox, lane, orig_w, orig_h)
                det.overlap = m["overlap"]
                det.lat = m["lat"]
                # 与 FCW 同一套判据：|lat| <= 0.5（中心在车道内）才算本车道目标。
                # 这样框上的 IN-LANE 标签和三级告警的取舍完全一致，不会再"显示在本车道却不告警"。
                det.in_lane = bool(m["valid"] and abs(m["lat"]) <= 0.50)
                # 被画面边缘截断且没有实质压进本车道 → 中心不可信，不标本车道
                if det.clipped and m["overlap"] < 0.70:
                    det.in_lane = False
                det.risk_score = self._compute_risk(det)

            detections.append(det)

        return detections

    def _is_in_lane(self, det: VehicleDetection, lane: LaneData) -> bool:
        return det.in_lane

    def _x_at_y(self, line: np.ndarray, y: int) -> Optional[int]:
        x1, y1, x2, y2 = line
        if y2 == y1:
            return None
        t = (y - y1) / (y2 - y1)
        x = x1 + t * (x2 - x1)
        return int(x)

    def _compute_risk(self, det: VehicleDetection) -> float:
        distance_factor = max(0.0, 1.0 - det.distance_m / 30.0)
        lane_factor = 1.0 if det.in_lane else 0.45
        conf_factor = det.confidence
        return round(distance_factor * lane_factor * conf_factor, 2)


# ---------------------------------------------------------------------------
# Renderer
# ---------------------------------------------------------------------------

class Renderer:
    FONT = cv2.FONT_HERSHEY_SIMPLEX
    FONT_MONO = cv2.FONT_HERSHEY_DUPLEX
    GREEN = (0, 255, 120)
    CYAN = (0, 220, 255)
    YELLOW = (0, 200, 255)
    RED = (60, 60, 255)
    WHITE = (220, 220, 220)
    DARK = (10, 10, 20)

    TL_COLORS = {
        "RED": (50, 50, 220),
        "YELLOW": (50, 220, 220),
        "GREEN": (50, 220, 50),
        "UNKNOWN": (120, 120, 120),
    }

    def __init__(self, h: int, w: int):
        self.h = h
        self.w = w

    def draw_lanes(self, frame: np.ndarray, lane: LaneData) -> None:
        overlay = frame.copy()

        if lane.left_line is not None and lane.right_line is not None:
            pts = np.array([
                [lane.left_line[0], lane.left_line[1]],
                [lane.left_line[2], lane.left_line[3]],
                [lane.right_line[2], lane.right_line[3]],
                [lane.right_line[0], lane.right_line[1]],
            ], dtype=np.int32)

            color = (0, 180, 60) if lane.departure == "CENTER" else (0, 100, 200)
            cv2.fillPoly(overlay, [pts], color)
            cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)

        if lane.left_line is not None:
            x1, y1, x2, y2 = lane.left_line
            cv2.line(frame, (x1, y1), (x2, y2), self.GREEN, 3, cv2.LINE_AA)

        if lane.right_line is not None:
            x1, y1, x2, y2 = lane.right_line
            cv2.line(frame, (x1, y1), (x2, y2), self.CYAN, 3, cv2.LINE_AA)

    def draw_detections(self, frame: np.ndarray, dets: list) -> None:
        # 压线车最后画，保证它的 CROSSING 标签压在其他框的标签之上
        for det in sorted(dets, key=lambda d: (bool(d.crossing), d.distance_m)):
            x1, y1, x2, y2 = det.bbox

            if det.crossing:
                c = self.YELLOW
                thickness = 3
            elif det.in_lane and det.distance_m < 15:
                c = self.RED
                thickness = 3
            else:
                c = det.color
                thickness = 2

            cv2.rectangle(frame, (x1, y1), (x2, y2), c, thickness)

            label = f"{det.class_name.upper()} {det.confidence:.0%}"
            if det.crossing:
                label += " | CROSSING"
            elif det.in_lane:
                label += " | IN-LANE"

            dist_lb = f"{det.distance_m}m"
            (lw, lh), _ = cv2.getTextSize(label, self.FONT, 0.45, 1)
            top_y = max(0, y1 - lh - 10)
            cv2.rectangle(frame, (x1, top_y), (x1 + lw + 8, y1), c, -1)
            cv2.putText(frame, label, (x1 + 4, max(12, y1 - 4)),
                        self.FONT, 0.45, self.DARK, 1, cv2.LINE_AA)

            cv2.putText(frame, dist_lb, (x2 + 4, (y1 + y2) // 2),
                        self.FONT, 0.45, c, 1, cv2.LINE_AA)

    def draw_hud(self, frame: np.ndarray, state: SystemState) -> None:
        h, w = frame.shape[:2]
        lane = state.lane

        panel_w, panel_h = 300, 315
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, h - panel_h - 10), (10 + panel_w, h - 10), (5, 8, 18), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
        cv2.rectangle(frame, (10, h - panel_h - 10), (10 + panel_w, h - 10), (40, 50, 60), 1)

        x0, y0 = 20, h - panel_h + 5

        def row(label, value, color=self.WHITE):
            nonlocal y0
            cv2.putText(frame, label, (x0, y0),
                        self.FONT, 0.38, (100, 120, 140), 1, cv2.LINE_AA)
            cv2.putText(frame, str(value), (x0 + 130, y0),
                        self.FONT_MONO, 0.42, color, 1, cv2.LINE_AA)
            y0 += 20

        cv2.putText(frame, "AUTOPILOT HUD", (x0, y0),
                    self.FONT_MONO, 0.45, self.CYAN, 1, cv2.LINE_AA)
        y0 += 25

        STAGE_COLORS = {
            "SAFE": self.GREEN,
            "WARN": self.YELLOW,
            "DECEL": (0, 165, 255),
            "BRAKE": self.RED,
        }
        threat_color = STAGE_COLORS.get(state.threat_level, self.WHITE)

        row("FPS", f"{state.fps:.1f}")
        row("Objects", len(state.detections))
        row("Lane pos.", lane.departure,
            self.GREEN if lane.departure == "CENTER" else self.YELLOW)
        row("Lane conf", f"{lane.left_conf:.0%}/{lane.right_conf:.0%}",
            self.GREEN if state.lane_visible else self.YELLOW)
        row("Lane visible", "YES" if state.lane_visible else "NO",
            self.GREEN if state.lane_visible else self.RED)
        row("FCW stage", f"{state.threat_level}  TGT:{state.target_id}", threat_color)
        row("Action", state.alert_action, threat_color)
        if state.side_enabled:
            if state.side_warn:
                row("Side cross", f"CROSS {state.side_hold_s:.1f}s", self.YELLOW)
            else:
                row("Side cross", "-", self.WHITE)
        # 判据只看接近速度：同速跟随哪怕 5 米也不该报。自车绝对车速在这里
        # 拿不到（没有 CAN/GPS，单目光流在高速下彻底失效），所以不参与判断，
        # HUD 也不再显示那个常年 0.1km/h 的假数字。
        row("Closing", f"{state.closing_kmh:.0f} km/h",
            self.RED if state.closing_kmh > 20 else self.WHITE)
        if state.need_warn > 0:
            # 三级触发距离随接近速度自动变化，显示出来便于现场校对
            row("Need W/D/B", f"{state.need_warn:.0f}/{state.need_decel:.0f}/"
                              f"{state.need_brake:.0f} m", self.CYAN)

        tl_color = self.TL_COLORS.get(state.traffic_light_state, self.WHITE)
        row("Traffic light", state.traffic_light_state, tl_color)

        if state.closest_distance_m != float("inf"):
            row("Closest obj", f"{state.closest_distance_m:.1f} m",
                self.RED if state.closest_distance_m < 10 else self.WHITE)
            if state.ttc_s != float("inf"):
                if state.ttc_s <= 1.7:
                    ttc_color = self.RED
                elif state.ttc_s <= 3.2:
                    ttc_color = (0, 165, 255)
                elif state.ttc_s <= 6.0:
                    ttc_color = self.YELLOW
                else:
                    ttc_color = self.GREEN
                row("TTC", f"{state.ttc_s:.1f} s", ttc_color)

    def draw_title_bar(self, frame: np.ndarray, state: SystemState) -> None:
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 36), (5, 8, 18), -1)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)

        cv2.putText(frame, "SELF-DRIVING VISION SYSTEM",
                    (10, 24), self.FONT_MONO, 0.55, self.CYAN, 1, cv2.LINE_AA)

        status = f"{state.fps:4.1f}fps {len(state.detections)}obj {state.threat_level}"
        if state.stage >= 3:
            color = self.RED
        elif state.stage == 2:
            color = (0, 165, 255)
        elif state.stage == 1:
            color = self.YELLOW
        else:
            color = self.GREEN

        cv2.putText(frame, status, (w - 240, 24),
                    self.FONT, 0.48, color, 1, cv2.LINE_AA)

        tl = state.traffic_light_state
        tl_color = self.TL_COLORS.get(tl, (120, 120, 120))
        cv2.circle(frame, (w - 268, 18), 8, tl_color, -1)

    def draw_edge_preview(self, frame: np.ndarray, edge_frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        ph, pw = h // 5, w // 5
        resized = cv2.resize(edge_frame, (pw, ph))

        x0, y0 = w - pw - 10, h - ph - 10
        frame[y0:y0 + ph, x0:x0 + pw] = resized
        cv2.rectangle(frame, (x0, y0), (x0 + pw, y0 + ph), (40, 50, 60), 1)
        cv2.putText(frame, "EDGE DETECT", (x0 + 4, y0 + 12),
                    self.FONT, 0.33, self.CYAN, 1, cv2.LINE_AA)

    def draw_ttc_bar(self, frame: np.ndarray, state: SystemState) -> None:
        if state.closest_distance_m == float("inf"):
            return

        h, w = frame.shape[:2]
        bar_w, bar_h = 190, 14
        x0, y0 = w // 2 - bar_w // 2, 45

        # 进度条的 100% = 当前接近速度下的"该喊了"距离，而不是固定 30 米。
        # 这样条形长度表达的是"离告警还有多远"，而不是绝对距离。
        ref = max(state.need_warn, 8.0)
        ratio = 1.0 - min(state.closest_distance_m / ref, 1.0)
        fill_w = int(bar_w * ratio)

        bar_color = {3: (50, 50, 220), 2: (50, 150, 255), 1: (50, 200, 220)}.get(
            state.stage, (50, 220, 50))

        cv2.rectangle(frame, (x0, y0), (x0 + bar_w, y0 + bar_h), (40, 50, 60), -1)
        if fill_w > 0:
            cv2.rectangle(frame, (x0, y0), (x0 + fill_w, y0 + bar_h), bar_color, -1)
        cv2.rectangle(frame, (x0, y0), (x0 + bar_w, y0 + bar_h), (80, 90, 100), 1)

        label = f"CLOSEST: {state.closest_distance_m:.1f}m"
        if state.need_warn > 0:
            label += f"  NEED:{state.need_warn:.0f}m"
        cv2.putText(frame, label, (x0, y0 - 4),
                    self.FONT, 0.38, self.WHITE, 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Threat Assessment
# ---------------------------------------------------------------------------

def assess_threat(dets: list, lane: LaneData, traffic_light: str = "UNKNOWN") -> str:
    if traffic_light == "RED" and not dets:
        return "WARNING"

    if not dets:
        if lane.departure != "CENTER" and abs(lane.center_offset) > 0.7:
            return "WARNING"
        return "SAFE"

    for det in dets:
        if det.in_lane and det.distance_m < 8:
            return "DANGER"

    for det in dets:
        if det.in_lane and det.distance_m < 18:
            return "WARNING"

    for det in dets:
        if det.distance_m < 10:
            return "WARNING"

    if lane.departure != "CENTER" and abs(lane.center_offset) > 0.7:
        return "WARNING"

    return "SAFE"


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser(description="Self-Driving Vision System")
    ap.add_argument("--source", default="0", help="Camera index or path to video file")
    ap.add_argument("--model", default="yolov8n.pt", help="YOLOv8 weights (.pt) or RKNN model path (.rknn)")
    ap.add_argument("--backend", choices=["auto", "rknn", "yolo"], default="auto",
                    help="Object detector backend: auto (prefer RKNN NPU when converted model exists), "
                         "rknn (force NPU), yolo (force Ultralytics CPU/PyTorch)")
    ap.add_argument("--loop", action="store_true", help="Loop video file endlessly instead of exiting on EOF")
    ap.add_argument("--conf", type=float, default=0.30, help="YOLO confidence threshold")
    ap.add_argument("--no-yolo", action="store_true", help="Disable YOLO")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--save", default=None, help="Save output video path")
    ap.add_argument("--no-log", action="store_true", help="Disable CSV event logging")
    ap.add_argument("--yolo-interval", type=int, default=3, help="Run YOLO every N frames")
    ap.add_argument("--ego-flow", action=argparse.BooleanOptionalAction, default=False,
                    help="Enable optical-flow ego speed estimation (default OFF, saves ~19ms/frame; "
                         "does not affect closing_kmh or FCW). Use --ego-flow / --no-ego-flow.")
    ap.add_argument("--yolo-size", type=int, default=640, help="YOLO inference image size")
    ap.add_argument("--hide-edge", action="store_true", help="Disable edge preview for more FPS")
    ap.add_argument("--no-display", action="store_true", help="Headless: no imshow window, use with --save")
    ap.add_argument("--no-side-warn", action="store_true",
                    help="Disable the adjacent-vehicle line-crossing warning "
                         "(runtime override of ENABLE_SIDE_CROSS_WARN in fcw.py)")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="Downscale factor applied right after decode (0.5 -> half size). "
                         "Lane/HUD/YOLO/writer all work at the scaled size. First RK3566 optimisation step.")
    ap.add_argument("--start", type=float, default=0.0,
                    help="Seek to this timestamp (seconds) before processing; video_ts stays global")
    ap.add_argument("--max-frames", type=int, default=0,
                    help="Stop after N frames (0 = whole file), handy for quick previews")
    ap.add_argument("--audio", action="store_true",
                    help="Keep the source audio track: after rendering the silent video, "
                         "mux the original soundtrack back in with ffmpeg (needs imageio-ffmpeg). "
                         "Only used together with --save.")
    ap.add_argument("--focal", type=float, default=700.0,
                    help="Focal length in pixels for monocular distance (dist = H*f/h). "
                         "Calibrate once on flat ground: park at a measured 20m, "
                         "read the reported Closest obj, scale f by the ratio.")
    return ap.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run():
    args = parse_args()

    src = int(args.source) if args.source.isdigit() else args.source
    is_camera = isinstance(src, int) or (isinstance(src, str) and src.startswith("/dev/video"))
    # Force V4L2 for cameras: CAP_ANY may select the OBSensor backend on RK3566 builds
    # and fail to deliver frames.
    cap = cv2.VideoCapture(src, cv2.CAP_V4L2) if is_camera else cv2.VideoCapture(src)
    if is_camera:
        # Force MJPG so USB webcams can sustain 720p@30fps instead of falling back
        # to uncompressed YUYV (~10fps at 1280x720).
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

    if not cap.isOpened():
        print(f"[ERROR] Cannot open source: {args.source}")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # --scale：解码后立刻等比降采样。车道线/HUD/YOLO/写盘全部在缩放后的尺寸上工作。
    # 等比缩放不改变框高与画面高的比值，所以 TTC 的 dh/dt 判据不受影响。
    scale = args.scale if args.scale and args.scale > 0 else 1.0
    if abs(scale - 1.0) > 1e-6:
        actual_w = max(2, int(round(actual_w * scale)))
        actual_h = max(2, int(round(actual_h * scale)))
        print(f"[INFO] Downscale x{scale:g} -> {actual_w}x{actual_h}")

    print(f"[INFO] Source: {args.source} | Resolution: {actual_w}x{actual_h}")

    # 视频/摄像头时间轴的真实帧率。TTC 靠 dh/dt 求，时间基准错了结果全错，
    # 所以绝不能拿处理耗时当时间轴（播放 4.6fps 的视频文件时 dt 会放大 6 倍）。
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or src_fps != src_fps or src_fps <= 1.0 or src_fps > 240:
        src_fps = 30.0
    print(f"[INFO] Source FPS: {src_fps:.2f}")

    frame_offset = 0
    if args.start and args.start > 0:
        frame_offset = int(args.start * src_fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_offset)
        print(f"[INFO] Seek to {args.start:.1f}s (frame {frame_offset})")

    lane_detector = LaneDetector(actual_h, actual_w)
    renderer = Renderer(actual_h, actual_w)
    state = SystemState()
    state.frame_count = frame_offset      # 让 video_ts 保持全片时间轴
    start_ts = time.time()

    tracker = IoUTracker(iou_thr=0.25, max_age=12, min_hits=2)
    fcw = FCW(FCWConfig(), side_enabled=(ENABLE_SIDE_CROSS_WARN and not args.no_side_warn))

    state.side_enabled = fcw.side_enabled
    if state.side_enabled:
        cfg_side = fcw.cfg
        print(f"[INFO] Side-cross warning: ON "
              f"(dist<={cfg_side.side_dist_m:.0f}m, hold>={cfg_side.side_hold_s:.1f}s)")
    else:
        print("[INFO] Side-cross warning: OFF")

    speed_estimator = EgoSpeedEstimator() if args.ego_flow else None
    print(f"[INFO] Optical-flow ego speed: {'ON' if speed_estimator is not None else 'OFF (closing_kmh unaffected)'}")
    tl_classifier = TrafficLightClassifier()
    event_logger = None if args.no_log else EventLogger()

    vehicle_detector = None
    want_rknn = args.backend in ("auto", "rknn") or args.model.endswith(".rknn")
    use_yolo = not args.no_yolo and (YOLO_AVAILABLE or want_rknn)
    if use_yolo:
        try:
            vehicle_detector = VehicleDetector(args.model, args.conf, args.yolo_size, args.focal, args.backend)
        except Exception as e:
            print(f"[WARN] YOLO init failed: {e}")
            use_yolo = False

    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.save, fourcc, 30, (actual_w, actual_h))
        print(f"[INFO] Saving output to: {args.save}")

    fps_deque = deque(maxlen=30)
    prev_time = time.time()

    print("\n[INFO] Running — press Q to quit, S to screenshot, P to pause\n")

    paused = False
    processed = 0            # 本次实际处理的帧数（--start 时与 frame_count 不同）
    last_detections = []
    tracks = []

    while True:
        if not paused:
            ret, frame = cap.read()
            if (not ret or frame is None) and is_camera:
                # USB cameras may briefly re-enumerate on UVC probe/format negotiation.
                # Keep the window alive (Q/Esc still works) and try reopening the device.
                print("[WARN] Camera frame lost, reconnecting...", flush=True)
                try:
                    cap.release()
                except Exception:
                    pass
                reconnect_until = time.time() + 30.0
                cancelled = False
                while time.time() < reconnect_until:
                    k = (cv2.waitKey(30) & 0xFF) if not args.no_display else 0xFF
                    if k == ord('q') or k == 27:
                        cancelled = True
                        break
                    time.sleep(0.2)
                    cand = cv2.VideoCapture(src, cv2.CAP_V4L2)
                    if cand.isOpened():
                        cand.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                        cand.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
                        cand.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
                        cand.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                        ok_c, frame_c = cand.read()
                        if ok_c and frame_c is not None:
                            cap = cand
                            frame = frame_c
                            ret = True
                            prev_time = time.time()
                            print("[INFO] Camera reconnected.", flush=True)
                            break
                    cand.release()
                if cancelled:
                    break
                if not ret or frame is None:
                    print("[INFO] Camera reconnect timed out.")
                    break
            if not ret or frame is None:
                if args.loop and isinstance(src, str):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                print("[INFO] Stream ended.")
                break
            if abs(scale - 1.0) > 1e-6:
                frame = cv2.resize(frame, (actual_w, actual_h), interpolation=cv2.INTER_AREA)
            if args.max_frames and processed >= args.max_frames:
                print(f"[INFO] Reached --max-frames {args.max_frames}.")
                break
            processed += 1

        key = (cv2.waitKey(1) & 0xFF) if not args.no_display else 0xFF
        if key == ord('q') or key == 27:  # q or Esc
            break
        if key == ord('p'):
            paused = not paused
            continue
        if key == ord('s'):
            ts = time.strftime("%Y%m%d_%H%M%S")
            cv2.imwrite(f"screenshot_{ts}.png", frame)
            print(f"[INFO] Screenshot saved: screenshot_{ts}.png")

        if paused:
            cv2.imshow("Self-Driving Vision", frame)
            continue

        now = time.time()
        dt = max(now - prev_time, 1e-6)
        fps_deque.append(1.0 / dt)
        prev_time = now

        state.fps = sum(fps_deque) / len(fps_deque)
        state.frame_count += 1
        state.uptime_s = now - start_ts
        # Video files are processed frame-by-frame so frame_count/src_fps matches PTS;
        # live cameras run slower than capture FPS, so use wall-clock time for FCW/TTC.
        state.video_ts = state.uptime_s if is_camera else (state.frame_count / src_fps)

        # Ego speed (optional optical flow; closing_kmh comes from FCW track dh/dt)
        if speed_estimator is not None:
            state.ego_speed_kmh = speed_estimator.update(frame, dt)

        # Lane detection only once
        state.lane, edge_frame = lane_detector.process(frame)
        state.lane_visible = (state.lane.left_conf >= 0.2 and state.lane.right_conf >= 0.2)

        # YOLO every N frames；跟踪器按视频时间轴累积，供 FCW 求导
        if use_yolo and vehicle_detector is not None:
            if state.frame_count % max(1, args.yolo_interval) == 0:
                last_detections = vehicle_detector.detect(frame, state.lane)
                tracks = tracker.update(last_detections, state.video_ts)
            state.detections = last_detections
        else:
            state.detections = []
            tracks = []

        # Largest traffic light box only
        state.traffic_light_state = "UNKNOWN"
        traffic_lights = [d for d in state.detections if "traffic light" in d.class_name]
        if traffic_lights:
            best_tl = max(
                traffic_lights,
                key=lambda d: (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1])
            )
            state.traffic_light_state = tl_classifier.classify(frame, best_tl.bbox)

        # 前向碰撞预警：三级（提示 / 建议减速 / 请求急刹）
        # 判据是 TTC（由框高增长率得出，天然含相对速度），不再用"距离小于 8 米"
        decision = fcw.evaluate(tracks, state.lane, actual_h, actual_w)
        state.stage = decision["stage"]
        state.threat_level = decision["text"]
        state.alert_action = decision["action"]
        state.target_id = decision["track_id"]
        state.ttc_s = decision["ttc"]
        state.closing_kmh = decision["closing_kmh"]
        state.need_warn = decision.get("need_warn", 0.0)
        state.need_decel = decision.get("need_decel", 0.0)
        state.need_brake = decision.get("need_brake", 0.0)
        state.closest_distance_m = (
            decision["dist_m"] if decision["track_id"] >= 0 else float("inf")
        )

        # 邻道车压线告警（独立通道，受 ENABLE_SIDE_CROSS_WARN 宏控制）
        side = decision.get("side") or {}
        state.side_warn = bool(side.get("active"))
        state.side_id = int(side.get("track_id", -1)) if state.side_warn else -1
        state.side_hold_s = float(side.get("hold_s", 0.0))
        state.side_dist_m = float(side.get("dist_m", float("inf")))
        if state.side_enabled:
            for d in state.detections:
                d.crossing = state.side_warn and d.track_id == state.side_id

        if event_logger:
            event_logger.log(state)

        # Render
        renderer.draw_lanes(frame, state.lane)
        renderer.draw_detections(frame, state.detections)
        renderer.draw_hud(frame, state)
        renderer.draw_title_bar(frame, state)
        renderer.draw_ttc_bar(frame, state)

        if not args.hide_edge:
            renderer.draw_edge_preview(frame, edge_frame)

        # 三级告警可视化：黄=提示 / 橙=建议减速 / 红=请求急刹
        if state.stage > 0:
            tint = {1: (0, 220, 220), 2: (0, 165, 255), 3: (0, 0, 255)}[state.stage]
            alpha = {1: 0.08, 2: 0.12, 3: 0.16}[state.stage]
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (actual_w, actual_h), tint, -1)
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

            banner = {1: "FCW 1/3 : VEHICLE AHEAD",
                      2: "FCW 2/3 : SLOW DOWN",
                      3: "FCW 3/3 : BRAKE NOW"}[state.stage]
            bw = 12 * len(banner)
            bx = max(8, actual_w // 2 - bw // 2)
            by = int(actual_h * 0.17)
            cv2.rectangle(frame, (bx - 12, by - 26), (bx + bw, by + 8), (10, 12, 20), -1)
            cv2.putText(frame, banner, (bx - 6, by),
                        renderer.FONT_MONO, 0.62, tint, 2, cv2.LINE_AA)
            if state.ttc_s != float("inf"):
                cv2.putText(frame,
                            f"CLOSING {state.closing_kmh:.0f}km/h   NEED {state.need_warn:.0f}m",
                            (bx - 6, by + 26), renderer.FONT_MONO, 0.42, tint, 1, cv2.LINE_AA)
            cv2.rectangle(frame, (3, 3), (actual_w - 3, actual_h - 3), tint, 3)

        elif state.side_warn:
            # 邻道车压线：只给 WARNING（黄），不抢 FCW 的减速/急刹通道
            tint = (0, 220, 220)
            banner = "WARNING : SIDE VEHICLE CROSSING YOUR LINE"
            bw = 12 * len(banner)
            bx = max(8, actual_w // 2 - bw // 2)
            by = int(actual_h * 0.17)
            cv2.rectangle(frame, (bx - 12, by - 26), (bx + bw, by + 8), (10, 12, 20), -1)
            cv2.putText(frame, banner, (bx - 6, by),
                        renderer.FONT_MONO, 0.60, tint, 2, cv2.LINE_AA)
            cv2.putText(frame,
                        f"{state.side_dist_m:.1f}m  CROSSING {state.side_hold_s:.1f}s",
                        (bx - 6, by + 26), renderer.FONT_MONO, 0.42, tint, 1, cv2.LINE_AA)
            cv2.rectangle(frame, (3, 3), (actual_w - 3, actual_h - 3), tint, 2)

        if not args.no_display:
            cv2.imshow("Self-Driving Vision", frame)

        if writer:
            writer.write(frame)

    cap.release()
    if writer:
        writer.release()
    if event_logger:
        event_logger.close()

    # 原始音轨：VideoWriter 只能写画面，所以渲染完再把原片音轨 copy 回来。
    # 失败不中断流程——无声版已经落盘，报一声让用户知道即可。
    if args.audio and args.save and isinstance(src, str):
        try:
            from mux_audio import mux_audio
            audio_out = os.path.splitext(args.save)[0] + "_audio.mp4"
            mux_audio(args.save, src, audio_out)
            print(f"[INFO] 带声音版本：{audio_out}")
        except Exception as e:
            print(f"[WARN] 音轨混入失败，保留无声版本：{e}")

    if not args.no_display:
        cv2.destroyAllWindows()

    print(f"\n[INFO] Session complete. Frames processed: {processed}")


if __name__ == "__main__":
    run()

