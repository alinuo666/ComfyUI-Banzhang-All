"""Match source people on SAM masks when segment overlap loses the target."""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import os
from pathlib import Path
import subprocess
import sys
import tempfile


APPEARANCE_SCORE = 0.65
APPEARANCE_MARGIN = 0.05


def crop_person(frame, mask):
    ys, xs = np.nonzero(mask)
    if len(ys) == 0 or ys.max() - ys.min() < 24 or xs.max() - xs.min() < 12:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y1 = y0 + round((y1 - y0) * 0.75)
    pixels = frame[y0:y1, x0:x1].float()
    if frame.dtype == torch.uint8:
        pixels.div_(255)
    foreground = torch.from_numpy(mask[y0:y1, x0:x1]).unsqueeze(-1)
    pixels = torch.where(foreground, pixels, 0.45)
    crop = F.interpolate(pixels.permute(2, 0, 1)[None], (168, 112), mode="bilinear",
                         align_corners=False, antialias=True)[0]
    return crop.mul(255).round_().byte().numpy()


@torch.no_grad()
def _features(path, crops):
    from safetensors import safe_open
    from comfy import model_management, model_patcher, ops
    from comfy.image_encoders.dino2 import Dinov2Model
    from comfy.ldm.moge.model import _detect_dinov2, _remap_state_dict

    device = model_management.get_torch_device()
    if device.type != "cuda":
        return None
    prefix = "encoder.backbone."
    with safe_open(str(path), framework="pt") as file:
        weights = _remap_state_dict({k: file.get_tensor(k) for k in file.keys() if k.startswith(prefix)})
    config = _detect_dinov2(weights, prefix)
    offload = model_management.text_encoder_offload_device()
    dtype = model_management.text_encoder_dtype(device)
    encoder = Dinov2Model(config, dtype, offload, ops.manual_cast).eval()
    encoder.load_state_dict({k[len(prefix):]: v for k, v in weights.items()})
    del weights
    patcher = model_patcher.CoreModelPatcher(encoder, load_device=device, offload_device=offload)
    model_management.load_model_gpu(patcher)
    try:
        features = []
        for start in range(0, len(crops), 8):
            model_management.throw_exception_if_processing_interrupted()
            images = torch.from_numpy(np.stack(crops[start:start + 8])).to(device=device, dtype=torch.float32).div_(255)
            mean = images.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
            std = images.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
            patches, _, pooled, _ = encoder((images - mean) / std)
            pooled = F.normalize(pooled.float(), dim=-1)
            local = F.normalize(patches[:, 1:].float().mean(dim=1), dim=-1)
            features.append(torch.cat((pooled, local), dim=-1).cpu().numpy() / np.sqrt(2))
        return np.concatenate(features)
    finally:
        model_management.unload_model_and_clones(patcher, unload_additional_models=False)


def _face_features(model_dir, crops):
    from comfy import model_management

    detector = Path(model_dir) / "antelopev2" / "scrfd_10g_bnkps.onnx"
    recognizer = detector.with_name("glintr100.onnx")
    device = model_management.get_torch_device()
    runtime = Path(sys.prefix) / "Lib" / "bzms_pose_ort"
    if device.type != "cuda" or not detector.is_file() or not recognizer.is_file() or not runtime.is_dir():
        return None
    with tempfile.TemporaryDirectory() as work:
        inputs = Path(work) / "people.npy"
        outputs = Path(work) / "features.npy"
        np.save(inputs, np.stack(crops), allow_pickle=False)
        cmd = [sys.executable, "-B", __file__, str(runtime), str(detector), str(recognizer),
               str(device.index or 0), str(inputs), str(outputs)]
        result = subprocess.run(cmd, capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                                env={**os.environ, "NO_ALBUMENTATIONS_UPDATE": "1"})
        if result.returncode != 0:
            detail = result.stderr.decode(errors="replace").strip().splitlines()
            print(f"[H3 多角色替换] 人脸交叉验证不可用：{detail[-1] if detail else 'CUDA 工作进程未返回结果'}")
            return None
        return np.load(outputs, allow_pickle=False)


def find_people(video, masks, bank, slots):
    import folder_paths

    checkpoint = folder_paths.get_full_path("geometry_estimation", "moge_2_vits_normal.safetensors")
    if not checkpoint or not all(slot in bank for slot in slots):
        return {}
    crops, entries = [], []
    for frame, candidates in masks.items():
        for oid, mask in candidates.items():
            crop = crop_person(video[frame], mask)
            if crop is not None:
                crops.append(crop)
                entries.append((frame, oid))
    if not entries:
        return {}
    references = [(slot, crop) for slot, examples in bank.items() for crop in examples]
    all_crops = [crop for _, crop in references] + crops
    features = _features(checkpoint, all_crops)
    if features is None:
        return {}
    faces = _face_features(folder_paths.models_dir, all_crops)
    has_faces = faces is not None and bool(faces[len(references):].any())

    scores = features[len(references):] @ features[:len(references)].T
    face_scores = (faces[len(references):] @ faces[:len(references)].T) if has_faces else None
    by_frame = {}
    for i, (frame, oid) in enumerate(entries):
        by_frame.setdefault(frame, []).append((i, oid))

    recovered = {}
    used = set()

    # 通道 A：优先用人脸 + 外观联合高置信匹配
    if has_faces and face_scores is not None:
        for slot in slots:
            target = np.array([s == slot for s, _ in references])
            if not faces[:len(references)][target].any():
                continue
            pos = scores[:, target].max(axis=1)
            face = face_scores[:, target].max(axis=1)
            rivals = face_scores[:, ~target].max(axis=1) if (~target).any() else np.zeros_like(face)
            accepted = []
            for frame, candidates in sorted(by_frame.items()):
                ranked = sorted(candidates, key=lambda c: face[c[0]], reverse=True)
                i, oid = ranked[0]
                if (frame, oid) in used:
                    continue
                alternative = face[ranked[1][0]] if len(ranked) > 1 else 0.0
                margin = face[i] - max(rivals[i], alternative)
                if pos[i] >= 0.50 and face[i] >= 0.34 and margin >= 0.06:
                    accepted.append((frame, oid, float(face[i])))
            # 两帧一致确认（优先，更稳），若无则取单帧高置信人脸（>=0.45）
            chosen = None
            for (frame, oid, score), (later, _, _) in zip(accepted, accepted[1:]):
                if later - frame <= 32 and (frame, oid) not in used:
                    chosen = (frame, oid, score)
                    break
            if chosen is None and accepted:
                best = max(accepted, key=lambda x: x[2])
                if best[2] >= 0.45:
                    chosen = best
            if chosen is not None:
                frame, oid, score = chosen
                recovered[slot] = [(frame, masks[frame][oid])]
                used.add((frame, oid))
                print(f"[H3 多角色替换] 槽位 {slot} 在第 {frame + 1} 帧自动续认（人脸相似度 {score:.3f}）。")

    # 通道 B：侧脸/背影/远景未检出正脸的槽位，降级用 DINOv2 全身外观特征兜底匹配
    missing = [slot for slot in slots if slot not in recovered]
    if missing:
        for slot in missing:
            target = np.array([s == slot for s, _ in references])
            if not target.any():
                continue
            pos = scores[:, target].max(axis=1)
            rivals = scores[:, ~target].max(axis=1) if (~target).any() else np.zeros_like(pos)
            best_cand = None  # (score, frame, oid)
            for frame, candidates in sorted(by_frame.items()):
                avail = [(i, oid) for i, oid in candidates if (frame, oid) not in used]
                if not avail:
                    continue
                ranked = sorted(avail, key=lambda c: pos[c[0]], reverse=True)
                i, oid = ranked[0]
                alternative = pos[ranked[1][0]] if len(ranked) > 1 else 0.0
                margin = pos[i] - max(rivals[i], alternative)
                if pos[i] >= APPEARANCE_SCORE and margin >= APPEARANCE_MARGIN:
                    if best_cand is None or pos[i] > best_cand[0]:
                        best_cand = (float(pos[i]), frame, oid)
            if best_cand is not None:
                score, frame, oid = best_cand
                recovered[slot] = [(frame, masks[frame][oid])]
                used.add((frame, oid))
                print(f"[H3 多角色替换] 槽位 {slot} 在第 {frame + 1} 帧自动续认（外观相似度 {score:.3f}）。")

    return recovered if len(recovered) == len(slots) else {}


def _track_anchor_motion(mask, anchor, distance):
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8, copy=False))
    ax, ay, aw, ah = cv2.boundingRect(anchor.astype(np.uint8, copy=False))
    if not (w and h and aw and ah):
        return False
    shift = np.hypot(x + w / 2 - ax - aw / 2, y + h / 2 - ay - ah / 2)
    # 搜索范围随时间差增长，短距离纠错仍要符合连续动作。
    reach = max(np.hypot(aw, ah), np.hypot(w, h)) * (0.75 + distance / 12)
    return shift <= reach


def match_track_anchors(video, masks, seeds, searches, reserved, overlap_ratio):
    """原始绑定提供身份，异常区间只接纳可区分且运动可达的候选。"""
    import folder_paths

    checkpoint = folder_paths.get_full_path("geometry_estimation", "moge_2_vits_normal.safetensors")
    if not checkpoint:
        return {}
    references = []
    for slot, anchors in seeds.items():
        for frame, mask in anchors:
            crop = crop_person(video[frame], mask > 0.5)
            if crop is not None:
                references.append((slot, crop))
    candidates = []
    for frame, people in masks.items():
        for oid, mask in people.items():
            crop = crop_person(video[frame], mask)
            if crop is not None:
                candidates.append((frame, oid, mask, crop))
    if not references or not candidates:
        return {}

    crops = [crop for _, crop in references] + [item[3] for item in candidates]
    features = _features(checkpoint, crops)
    if features is None:
        return {}
    count = len(references)
    similarities = features[count:] @ features[:count].T
    reference_slots = np.array([slot for slot, _ in references])
    by_frame = {}
    for i, (frame, oid, mask, _) in enumerate(candidates):
        by_frame.setdefault(frame, []).append((i, oid, mask))

    matches = {}
    for slot, frames in searches.items():
        target = reference_slots == slot
        if not target.any():
            continue
        scores = similarities[:, target].max(axis=1)
        rivals = similarities[:, ~target].max(axis=1) if (~target).any() else np.zeros_like(scores)
        for frame, (anchor_frame, anchor_mask) in frames.items():
            options = []
            for i, oid, mask in by_frame.get(frame, ()):
                if not _track_anchor_motion(mask, anchor_mask, abs(frame - anchor_frame)):
                    continue
                if any(other != slot and overlap_ratio(mask, used) > 0.60
                       for other, used in reserved.get(frame, {}).items()):
                    continue
                options.append((i, oid, mask))
            if not options:
                continue
            options.sort(key=lambda item: scores[item[0]], reverse=True)
            i, oid, mask = options[0]
            alternative = scores[options[1][0]] if len(options) > 1 else 0
            if scores[i] >= APPEARANCE_SCORE and scores[i] - max(rivals[i], alternative) >= APPEARANCE_MARGIN:
                matches.setdefault((frame, oid), []).append((slot, mask))
    accepted = {}
    for (frame, _), owners in matches.items():
        if len(owners) == 1:
            slot, mask = owners[0]
            accepted.setdefault(slot, {})[frame] = mask
    return accepted


def _face_worker():
    runtime, detector, recognizer, device, inputs, outputs = sys.argv[1:]
    sys.path.insert(0, runtime)
    import onnxruntime as ort
    from insightface import model_zoo
    from insightface.utils import face_align

    torch.cuda.set_device(int(device))
    options = ort.SessionOptions()
    options.log_severity_level = 3
    providers = [("CUDAExecutionProvider", {"device_id": device, "cudnn_conv_algo_search": "HEURISTIC",
                                            "cudnn_conv_use_max_workspace": "0"})]
    locator = model_zoo.get_model(detector, providers=providers, sess_options=options)
    embed = model_zoo.get_model(recognizer, providers=providers, sess_options=options)
    for model in (locator, embed):
        model.session.disable_fallback()
        if model.session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("人脸模型未成功启用 CUDA。")
    locator.prepare(int(device), input_size=(320, 320), det_thresh=0.5)
    embed.prepare(int(device))

    crops = np.load(inputs, allow_pickle=False)
    features = np.zeros((len(crops), 512), dtype=np.float32)
    for i, crop in enumerate(crops):
        bgr = np.ascontiguousarray(crop[::-1].transpose(1, 2, 0))
        boxes, points = locator.detect(bgr, max_num=2)
        if len(boxes) != 1 or points is None:
            continue
        face = face_align.norm_crop(bgr, landmark=points[0], image_size=112)
        vector = embed.get_feat(face).reshape(-1)
        features[i] = vector / max(float(np.linalg.norm(vector)), 1e-6)
    np.save(outputs, features, allow_pickle=False)


if __name__ == "__main__":
    _face_worker()
