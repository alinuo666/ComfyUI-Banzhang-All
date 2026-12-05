"""SAM track boxes, DWPose formatting, and transport to the GPU pose worker."""

from pathlib import Path
import json
import subprocess
import sys
import tempfile

import cv2
import numpy as np

AUTO_POSE = "自动"
EXTERNAL_POSE = "外接 DWPose"
DEFAULT_ROI = "DWPose · SAM ROI"
ROI_MODELS = {
    DEFAULT_ROI: "dw-ll_ucoco_384.onnx",
    "RTMW Lightweight · SAM ROI": "rtmw-m.onnx",
    "RTMW Balanced · SAM ROI": "rtmw-l.onnx",
}

# COCO-WholeBody to DWPose OpenPose order. Index 133 is the synthesized neck.
BODY_ORDER = [0, 133, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3]
MEAN = np.asarray([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.asarray([58.395, 57.12, 57.375], dtype=np.float32)


def resolve_backend(choice, external_keypoints, prompt, node_id):
    if choice != AUTO_POSE:
        return choice
    inputs = ((prompt or {}).get(str(node_id)) or {}).get("inputs", {})
    if external_keypoints is not None or isinstance(inputs.get("pose_keypoint"), list):
        return EXTERNAL_POSE
    return DEFAULT_ROI


def model_path(models_dir, choice):
    if choice not in ROI_MODELS:
        raise ValueError(f"未知骨骼模型：{choice}")
    root = (Path(models_dir) / "onnx" / "h3_pose").resolve()
    path = (root / ROI_MODELS[choice]).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"请将 {ROI_MODELS[choice]} 放入 models/onnx/h3_pose。")
    return path


def mask_box(mask):
    x, y, width, height = cv2.boundingRect((mask > 0.5).astype(np.uint8))
    return (x, y, x + width, y + height) if width and height else None


def roi_affine(box, input_width, input_height):
    x0, y0, x1, y1 = box
    # Same centered, 1.25-padded top-down affine used by the MMPose SDK.
    scale = max((x1 - x0) / input_width, (y1 - y0) / input_height) * 1.25
    return np.array([
        [1 / scale, 0, input_width / 2 - (x0 + x1) / (2 * scale)],
        [0, 1 / scale, input_height / 2 - (y0 + y1) / (2 * scale)],
    ])


def openpose_person(points, scores, width, height):
    neck = (points[5] + points[6]) * 0.5
    points = np.vstack([points, neck])
    scores = np.append(scores, float(min(scores[5], scores[6]) > 0.3))
    visible = (scores >= 0.3) & np.isfinite(points).all(axis=1)
    values = np.zeros((134, 3), dtype=np.float32)
    values[visible, :2] = points[visible] / (width, height)
    values[visible, 2] = 1
    return {
        "pose_keypoints_2d": values[BODY_ORDER].ravel().tolist(),
        "face_keypoints_2d": values[[*range(23, 91), 2, 1]].ravel().tolist() if visible[23:91].any() else None,
        "hand_left_keypoints_2d": values[91:112].ravel().tolist() if visible[91:112].any() else None,
        "hand_right_keypoints_2d": values[112:133].ravel().tolist() if visible[112:133].any() else None,
    }


def infer_tracks(video, slot_masks, checkpoint, device, interrupt):
    if device.type != "cuda":
        raise RuntimeError("SAM ROI 骨骼需要可用的 NVIDIA CUDA 设备。")
    _, height, width, _ = video.shape
    tracked = {slot: [None] * len(video) for slot in slot_masks}
    script = Path(__file__).with_name("pose_cuda.py")
    args = [sys.executable, "-B", str(script), str(checkpoint), str(device.index or 0), str(height), str(width)]
    with tempfile.TemporaryFile() as errors, subprocess.Popen(
        args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as worker:
        def failure():
            errors.seek(0)
            message = errors.read().decode("utf-8", errors="replace").strip().splitlines()
            return RuntimeError(f"SAM ROI CUDA 骨骼运行失败：{message[-1] if message else 'GPU 工作进程未返回结果'}")

        try:
            if worker.stdout.readline() != b"ready\n":
                raise failure()
            for i, frame in enumerate(video):
                interrupt()
                targets = [(slot, box) for slot, mask in slot_masks.items() if (box := mask_box(mask[i])) is not None]
                if not targets:
                    continue
                worker.stdin.write(json.dumps([box for _, box in targets]).encode() + b"\n")
                worker.stdin.write((frame.numpy() * 255).astype(np.uint8).tobytes())
                worker.stdin.flush()
                size = len(targets) * 133 * 3 * 4
                data = worker.stdout.read(size)
                if len(data) != size:
                    raise failure()
                poses = np.frombuffer(data, dtype=np.float32).reshape(len(targets), 133, 3)
                for (slot, _), points in zip(targets, poses):
                    tracked[slot][i] = openpose_person(points[:, :2], points[:, 2], width, height)
            worker.stdin.close()
            if worker.wait() != 0:
                raise failure()
        except BrokenPipeError as error:
            raise failure() from error
        finally:
            if worker.poll() is None:
                worker.kill()
    return tracked
