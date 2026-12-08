"""调试探针：打印每个候选目标的 dist / 框高 / 接近速度 / 触发距离。

用法：python debug_fcw.py --source bili_rearcam.mp4 --start 53 --end 56
不写视频、不画图，只输出时间轴表格，用来定位"为什么 40m 降到 27m 还不报警"。
"""
import argparse
import cv2
import numpy as np

from main import LaneDetector, VehicleDetector
from tracker import IoUTracker
from fcw import FCW, FCWConfig, lane_metrics, closing_mps, VEHICLE_LIKE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="bili_rearcam.mp4")
    ap.add_argument("--start", type=float, default=48.0)
    ap.add_argument("--end", type=float, default=58.0)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--yolo-interval", type=int, default=3)
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--focal", type=float, default=700.0)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) * args.scale)
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) * args.scale)
    f0 = int(args.start * fps)
    total = int((args.end - args.start) * fps)

    lane_det = LaneDetector(H, W)
    veh = VehicleDetector("yolov8n.pt", args.conf, 640, args.focal)
    tracker = IoUTracker(iou_thr=0.25, max_age=12, min_hits=2)
    cfg = FCWConfig()
    fcw = FCW(cfg)

    print(f"# {args.source} {W}x{H} @{fps:.1f}fps  window {args.start}-{args.end}s")
    print(f"{'ts':>7} {'stage':>6} {'tgt':>4} {'D':>6} {'v_rel':>6} {'W/D/B':>14} "
          f"| candidates: id:cls:d_m:h: v_rel:lat")
    last = []
    tracks = []
    # 热身，避免窗口开头的空历史
    warm = int(3 * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, f0 - warm))
    frame_idx = max(0, f0 - warm)
    n = 0
    while n < warm + total:
        ret, frame = cap.read()
        if not ret:
            break
        if args.scale != 1.0:
            frame = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
        frame_idx += 1
        n += 1
        ts = frame_idx / fps
        lane, _ = lane_det.process(frame)
        if frame_idx % max(1, args.yolo_interval) == 0:
            last = veh.detect(frame, lane)
            tracks = tracker.update(last, ts)
        decision = fcw.evaluate(tracks, lane, H, W)

        if ts < args.start:
            continue

        cands = []
        for t in tracks:
            if t.cls not in VEHICLE_LIKE:
                continue
            m = lane_metrics(t.bbox, lane, W, H)
            if not m["valid"]:
                continue
            v = closing_mps(t, cfg)
            hs = [h for _, h, _ in t.hist]
            h_px = np.median(hs[-3:]) if hs else 0
            cands.append(f"{t.id}:{t.cls[:3]}:{t.dist_m:.0f}m:{h_px:.0f}px:"
                         f"{(-1 if v is None else v):.1f}:{m['lat']:+.2f}")
        nd = decision
        print(f"{ts:7.2f} {decision['text']:>6} {decision['track_id']:>4} "
              f"{decision['dist_m']:6.1f} {nd['closing_kmh'] / 3.6:6.1f} "
              f"{nd['need_warn']:4.0f}/{nd['need_decel']:3.0f}/{nd['need_brake']:2.0f}   | "
              + "  ".join(cands))

    cap.release()


if __name__ == "__main__":
    main()
