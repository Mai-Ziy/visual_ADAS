"""RK3566 / RK3568 / RK3588 NPU YOLOv8 backend for visual_ADAS.

Uses the pre-compiled RKNN model (models/yolov8n_rk3566/yolov8n_rk3566.rknn) where the
graph ends at the 6 head convolution outputs (box DFL logits + class logits at
strides 8/16/32). The lightweight DFL + NMS decode runs on CPU in vectorised NumPy
and C++ OpenCV NMS, avoiding the slow 80-class FP32 tail.onnx pass.

Compatibility notes for Orange Pi 3B (RK3566, rknpu driver 0.9.6):
  - The board ships librknnrt.so 1.4.0 which cannot load model-format v6 models.
    A user-space librknnrt.so (e.g. 2.5.0 at ~/.local/lib/rknn/librknnrt.so) is
    loaded via a temporary ctypes.CDLL redirect during init_runtime(). System
    /usr/lib/librknnrt.so is NOT modified and no root is required.
  - RK3566 has a single NPU core: init_runtime() must NOT pass a core_mask.
"""

from __future__ import annotations

import ctypes
import os
from types import SimpleNamespace

import cv2
import numpy as np

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]


def _candidate_runtime_libs() -> list[str]:
    here = os.path.dirname(os.path.abspath(__file__))
    paths = [
        os.environ.get("RKNN_RUNTIME_LIB", ""),
        "/home/orangepi/.local/lib/rknn/librknnrt.so",
        os.path.join(here, "runtime", "librknnrt.so"),
        os.path.expanduser("~/.local/lib/rknn/librknnrt.so"),
    ]
    return [p for p in paths if p and os.path.isfile(p)]


def _load_rknnlite_class(user_lib: str | None):
    """Import RKNNLite and return it.

    Note: rknnlite's compiled extension caches a reference to ctypes.CDLL at import
    time on some builds, so callers must install the CDLL redirect BEFORE calling
    this and keep it until init_runtime() has finished.
    """
    try:
        from rknnlite.api import RKNNLite
    except ImportError as e:
        raise RuntimeError("rknn-toolkit-lite2 is not installed in this environment") from e
    return RKNNLite


def default_rknn_model_path() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(here, "models", "yolov8n_rk3566", "yolov8n_rk3566.rknn")


class RKNPYOLO:
    """Drop-in subset of Ultralytics YOLO() used by VehicleDetector."""

    def __init__(self, model_path: str, conf_threshold: float = 0.3):
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"RKNN model not found: {model_path}")
        self.model_path = model_path
        self.names = {i: n for i, n in enumerate(COCO_NAMES)}
        libs = _candidate_runtime_libs()
        user_lib = libs[0] if libs else None

        # Redirect librknnrt.so loading BEFORE importing rknnlite and keep the hook
        # active until init_runtime() completes (no side effects afterwards).
        orig_cdll = ctypes.CDLL

        def _cdll_redirect(path, *args, **kwargs):
            if user_lib and isinstance(path, str) and path.endswith("librknnrt.so"):
                path = user_lib
            return orig_cdll(path, *args, **kwargs)

        try:
            ctypes.CDLL = _cdll_redirect
            RKNNLite = _load_rknnlite_class(user_lib)
            self.rknn = RKNNLite(verbose=False)
            if self.rknn.load_rknn(model_path) != 0:
                raise RuntimeError(f"load_rknn failed for {model_path}")
            # RK3566 has a single NPU core -> use default NPU_CORE_AUTO (0), no core_mask.
            ret = self.rknn.init_runtime()
        finally:
            ctypes.CDLL = orig_cdll

        if ret != 0:
            raise RuntimeError(
                f"RKNN init_runtime() failed (ret={ret}). Check /dev/dri permissions "
                f"and librknnrt.so version (user lib: {user_lib})."
            )

        # Precompute anchor centers and DFL bins for fast vectorised decoding.
        self.bins = np.arange(16, dtype=np.float32)
        self._grids: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for s in (80, 40, 20):
            gy, gx = np.meshgrid(
                np.arange(s, dtype=np.float32) + 0.5,
                np.arange(s, dtype=np.float32) + 0.5,
                indexing="ij",
            )
            self._grids[s] = (gx.ravel(), gy.ravel())
        self._default_conf = conf_threshold
        print(f"[INFO] RKNN NPU backend ready: {os.path.basename(model_path)} (librknnrt: {user_lib or 'system'})")

    def _split_head_outputs(self, outs: list[np.ndarray]) -> tuple[dict, dict]:
        """Group NPU outputs into box-regression (64ch) and class (80ch) maps by H."""
        box_maps, cls_maps = {}, {}
        for o in outs:
            if o.ndim != 4:
                continue
            # RKNN output layout may be NCHW (1,C,H,W) or NHWC (1,H,W,C).
            if o.shape[1] in (64, 80) and o.shape[2] == o.shape[3]:
                arr = o[0]
            else:
                arr = np.transpose(o, (0, 3, 1, 2))[0]
            c, h, _ = arr.shape
            if c == 64:
                box_maps[h] = arr
            elif c == 80:
                cls_maps[h] = arr
        return box_maps, cls_maps

    def __call__(self, canvas_bgr: np.ndarray, verbose: bool = False, conf: float = 0.3,
                 iou: float = 0.45, max_det: int = 40, classes: list[int] | None = None):
        size = canvas_bgr.shape[0]
        rgb = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB)
        inp = np.expand_dims(rgb, axis=0)  # uint8 NHWC (mean=0, std=255 fused in model)

        try:
            outs = self.rknn.inference(inputs=[inp], reuse_outputs=True)
        except TypeError:
            outs = self.rknn.inference(inputs=[inp])
        if outs is None:
            return [SimpleNamespace(boxes=[])]

        box_maps, cls_maps = self._split_head_outputs(outs)
        cls_ids = np.asarray(classes if classes is not None else range(80), dtype=np.int32)
        if cls_ids.size == 0:
            return [SimpleNamespace(boxes=[])]

        n_cls = cls_ids.size
        all_boxes, all_scores, all_cls = [], [], []
        for s in sorted(box_maps.keys(), reverse=True):
            if s not in cls_maps:
                continue
            stride = float(size) // s
            if s not in self._grids:
                gy, gx = np.meshgrid(
                    np.arange(s, dtype=np.float32) + 0.5,
                    np.arange(s, dtype=np.float32) + 0.5,
                    indexing="ij",
                )
                self._grids[s] = (gx.ravel(), gy.ravel())

            # 1) Score-only filter FIRST: only run DFL on anchors above conf threshold.
            logits = cls_maps[s][cls_ids].reshape(n_cls, s * s)
            prob = 1.0 / (1.0 + np.exp(-logits))
            best_ci = np.argmax(prob, axis=0)
            best_cf = prob[best_ci, np.arange(s * s)]
            keep = np.flatnonzero(best_cf >= conf)
            if keep.size == 0:
                continue

            # 2) DFL decode only on surviving anchors (typically a few hundred out of 8400).
            b = box_maps[s].reshape(4, 16, s * s)[:, :, keep]
            b = b - b.max(axis=1, keepdims=True)
            e = np.exp(b)
            dist = ((e / e.sum(axis=1, keepdims=True)) * self.bins[:, None]).sum(axis=1) * stride

            gx = self._grids[s][0][keep] * stride
            gy = self._grids[s][1][keep] * stride
            x1 = gx - dist[0]
            y1 = gy - dist[1]
            x2 = gx + dist[2]
            y2 = gy + dist[3]
            all_boxes.append(np.stack([x1, y1, x2 - x1, y2 - y1], axis=1))
            all_scores.append(best_cf[keep])
            all_cls.append(cls_ids[best_ci[keep]])

        boxes_out = []
        if all_boxes:
            boxes = np.concatenate(all_boxes, axis=0)
            scores = np.concatenate(all_scores, axis=0)
            cids = np.concatenate(all_cls, axis=0)

            # Class-aware NMS using OpenCV's C++ NMSBoxes by offsetting per-class coordinates.
            offset_boxes = boxes.copy()
            offset_boxes[:, 0] += cids * float(size)
            offset_boxes[:, 1] += cids * float(size)
            rects = [[float(bx), float(by), float(bw), float(bh)]
                     for bx, by, bw, bh in offset_boxes[:, [0, 1, 2, 3]]]
            ids = cv2.dnn.NMSBoxes(rects, scores.tolist(), float(conf), float(iou))
            if len(ids):
                ids = np.asarray(ids).flatten()
                # Sort by confidence descending and cap at max_det.
                ids = ids[np.argsort(-scores[ids])][:max_det]
                for i in ids:
                    bx1 = float(np.clip(boxes[i, 0], 0, size - 1))
                    by1 = float(np.clip(boxes[i, 1], 0, size - 1))
                    bx2 = float(np.clip(boxes[i, 0] + boxes[i, 2], 0, size))
                    by2 = float(np.clip(boxes[i, 1] + boxes[i, 3], 0, size))
                    cid = int(cids[i])
                    boxes_out.append(SimpleNamespace(
                        cls=np.array([cid]),
                        conf=np.array([float(scores[i])]),
                        xyxy=np.array([[bx1, by1, bx2, by2]]),
                    ))

        return [SimpleNamespace(boxes=boxes_out)]

    def close(self):
        try:
            self.rknn.release()
        except Exception:
            pass
