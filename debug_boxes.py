"""在指定时间点渲染检测框（带 track_id / 距离 / lat），用于人工核对目标是谁。"""
import argparse
import cv2

from main import LaneDetector, VehicleDetector
from tracker import IoUTracker
from fcw import lane_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="bili_rearcam.mp4")
    ap.add_argument("--at", type=float, nargs="+", default=[53.2])
    ap.add_argument("--focal", type=float, default=700.0)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    lane_det = LaneDetector(H, W)
    veh = VehicleDetector("yolov8n.pt", 0.30, 640, args.focal)
    tracker = IoUTracker(iou_thr=0.25, max_age=12, min_hits=2)

    start = max(0.0, min(args.at) - 2.0)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(start * fps))
    fi = int(start * fps)
    targets = sorted(args.at)
    ti = 0
    tracks, last = [], []
    while ti < len(targets):
        ret, frame = cap.read()
        if not ret:
            break
        fi += 1
        ts = fi / fps
        lane, _ = lane_det.process(frame)
        if fi % 3 == 0:
            last = veh.detect(frame, lane)
            tracks = tracker.update(last, ts)
        if ts < targets[ti]:
            continue
        img = frame.copy()
        # 画车道中心线参考
        for t in tracks:
            m = lane_metrics(t.bbox, lane, W, H)
            if not m["valid"]:
                continue
            x1, y1, x2, y2 = t.bbox
            inl = abs(m["lat"]) <= 0.5
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 80) if inl else (160, 160, 160), 2)
            cv2.putText(img, f"{t.id}:{t.dist_m:.0f}m lat{m['lat']:+.2f}",
                        (x1, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 255, 255) if inl else (200, 200, 200), 2, cv2.LINE_AA)
            cv2.circle(img, (int(m["center"]), int(m["y"])), 5, (0, 0, 255), -1)
        cv2.putText(img, f"t={ts:.2f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.imwrite(f"dbg/boxes_{targets[ti]:.2f}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print("saved", f"dbg/boxes_{targets[ti]:.2f}.jpg")
        ti += 1
    cap.release()


if __name__ == "__main__":
    main()
