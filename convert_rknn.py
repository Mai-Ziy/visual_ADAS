"""Convert bundled yolov8n.pt -> RKNN INT8 model for RK3566 NPU (visual_ADAS).

Run inside an environment with `rknn-toolkit2` (2.5.0 tested), `ultralytics`,
`onnx`, and `onnxruntime`, AND with real NPU device nodes (/dev/dri) visible —
on Orange Pi 3B build inside a normal terminal or via systemd-run --user.

Usage:
    python convert_rknn.py --pt yolov8n.pt --out models/yolov8n_rk3566

Notes:
  - Uses Ultralytics' official INT8 head-cut strategy: NPU computes the backbone and
    the 6 head conv outputs (cv2/cv3 at strides 8/16/32); DFL decode runs on CPU
    (implemented in vectorised NumPy inside rknn_detector.py, so tail.onnx is saved
    for reference/debugging only and is NOT needed at runtime).
  - `disable_rules=['seperate_conv_rs_split']` avoids a toolkit2 2.5.0 crash on newer
    Ultralytics ONNX exports.
import argparse
import os
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", default="yolov8n.pt")
    ap.add_argument("--out", default="models/yolov8n_rk3566")
    ap.add_argument("--platform", default="rk3566")
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    import cv2
    import numpy as np
    import onnx
    from ultralytics import YOLO
    from ultralytics.utils.export.onnx import head_outputs, save_head_tail
    from rknn.api import RKNN

    # 1) Export ONNX (simplify=False keeps a clean graph for RKNN fusion).
    yolo = YOLO(args.pt)
    onnx_file = yolo.export(format="onnx", opset=13, simplify=False, dynamic=False, imgsz=args.imgsz)

    # 2) Build calibration set from bundled dashcam clips (or user videos).
    os.makedirs("calib_images", exist_ok=True)
    paths = []
    for vid in ("dashcam2.mp4", "dashcam4.mp4"):
        if not os.path.isfile(vid):
            continue
        cap = cv2.VideoCapture(vid)
        idx = len(paths)
        i = 0
        while len(paths) < 160:
            ret, f = cap.read()
            if not ret:
                break
            if i % 5 == 0:
                p = os.path.abspath(f"calib_images/cal_{len(paths):04d}.jpg")
                cv2.imwrite(p, f)
                paths.append(p)
            i += 1
        cap.release()
    dataset_txt = os.path.abspath("calib_dataset.txt")
    Path(dataset_txt).write_text("\n".join(paths) + "\n")

    # 3) Head-cut ONNX graph: stop at the 6 head output convs.
    graph = onnx.load(onnx_file).graph
    head = f"/model.{len(yolo.model.model) - 1}/"
    outputs = head_outputs(graph, head)
    print("Head cut scope:", head, "outputs:", outputs)

    # 4) Compile INT8 RKNN.
    rknn = RKNN(verbose=False)
    assert rknn.config(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]],
                       target_platform=args.platform,
                       disable_rules=["seperate_conv_rs_split"]) == 0
    assert rknn.load_onnx(model=onnx_file, inputs=["images"], outputs=outputs,
                          input_size_list=[[1, 3, args.imgsz, args.imgsz]]) == 0
    assert rknn.build(do_quantization=True, dataset=dataset_txt) == 0
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rknn_path = out_dir / f"yolov8n_{args.platform}.rknn"
    assert rknn.export_rknn(str(rknn_path)) == 0
    rknn.release()
    save_head_tail(onnx_file, out_dir, outputs, graph)
    print("Saved:", rknn_path, "(tail.onnx saved for reference; runtime uses NumPy decode)")


if __name__ == "__main__":
    main()
