# -*- coding: utf-8 -*-
"""SAM3.1 人脸追踪结果持久化缓存（调参重跑秒过检测）。

仅缓存轻量元数据与压缩低分辨率 bool 掩码（mask_low），不落盘全尺寸 float32 掩码；
读取时按需从 mask_low 重建 union frame_masks，磁盘占用极低，自动 LRU 清理（默认最多 20 份）。
"""

import hashlib
import os
import tempfile

import numpy as np
import torch

CACHE_VERSION = 1
MAX_CACHE_FILES = 20


def cache_directory():
    """优先使用 ComfyUI 临时目录下的持久子目录，不污染插件仓库目录。"""
    base = None
    try:
        import folder_paths
        base = folder_paths.get_temp_directory()
    except Exception:
        base = tempfile.gettempdir()
    path = os.path.join(base, "bz_facefix_detect_cache")
    os.makedirs(path, exist_ok=True)
    return path


def build_cache_key(images, sam3_prompt, sam3_threshold, sam3_model=None):
    """按视频帧抽样内容指纹 + 提示词 + 阈值生成唯一缓存键（耗时 <5ms）。"""
    h = hashlib.sha256()
    t, hh, ww = int(images.shape[0]), int(images.shape[1]), int(images.shape[2])
    h.update(("v%d|%d|%d|%d|" % (CACHE_VERSION, t, hh, ww)).encode("utf-8"))
    h.update(("%s|%.4f|" % (str(sam3_prompt or "").strip(), float(sam3_threshold))).encode("utf-8"))
    if sam3_model is not None:
        m_name = type(getattr(sam3_model, "model", sam3_model)).__name__
        h.update(m_name.encode("utf-8"))

    # 均匀抽样最多 8 帧，步长采样像素点，兼顾速度与精确防碰撞
    sample_n = min(t, 8)
    indices = [int(round(x)) for x in np.linspace(0, max(0, t - 1), sample_n)] if sample_n > 0 else []
    step_y = max(1, hh // 32)
    step_x = max(1, ww // 32)
    for idx in indices:
        patch = images[idx, ::step_y, ::step_x, :3].detach().cpu().float().numpy()
        u8 = np.clip(np.rint(patch * 255.0), 0, 255).astype(np.uint8)
        h.update(u8.tobytes())
    return h.hexdigest()[:32]


def _rebuild_frame_masks(faces, T, H, W):
    if not faces or not all(f.get("mask_low") is not None for f in faces):
        return None
    union_low = torch.zeros_like(faces[0]["mask_low"], dtype=torch.bool)
    for f in faces:
        union_low |= f["mask_low"].bool()
    return torch.nn.functional.interpolate(
        union_low.float()[:, None], size=(H, W), mode="nearest-exact")[:, 0]


def load_detection(key, T, H, W, cache_dir=None):
    """命中缓存返回 det dict（含重建后的 frame_masks），未命中或损坏返回 None。"""
    cdir = cache_dir or cache_directory()
    path = os.path.join(cdir, "det_%s.pt" % key)
    if not os.path.isfile(path):
        return None
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict) or int(payload.get("version", -1)) != CACHE_VERSION:
            return None
        if tuple(payload.get("shape", ())) != (int(T), int(H), int(W)):
            return None
        faces = payload.get("faces") or []
        for f in faces:
            if isinstance(f.get("mask_low"), torch.Tensor):
                f["mask_low"] = f["mask_low"].bool().cpu()
        frame_masks = _rebuild_frame_masks(faces, T, H, W)
        try:
            os.utime(path, None)
        except OSError:
            pass
        return {
            "backend": payload.get("backend", "sam3"),
            "faces": faces,
            "frame_masks": frame_masks,
            "shots": payload.get("shots"),
            "note": payload.get("note", ""),
        }
    except Exception:
        return None


def _prune_lru(cdir, max_files=MAX_CACHE_FILES):
    try:
        entries = []
        for name in os.listdir(cdir):
            if name.startswith("det_") and name.endswith(".pt"):
                p = os.path.join(cdir, name)
                entries.append((os.path.getmtime(p), p))
        if len(entries) <= max_files:
            return
        entries.sort(key=lambda x: x[0])
        for _, p in entries[:len(entries) - max_files]:
            try:
                os.remove(p)
            except OSError:
                pass
    except OSError:
        pass


def save_detection(key, det, T, H, W, cache_dir=None):
    """原子落盘检测结果（仅保存轻量 faces + bool mask_low + shots）。"""
    if not isinstance(det, dict) or not det.get("faces"):
        return False
    cdir = cache_dir or cache_directory()
    os.makedirs(cdir, exist_ok=True)
    path = os.path.join(cdir, "det_%s.pt" % key)
    slim_faces = []
    for f in det.get("faces", []):
        nf = dict(f)
        if isinstance(nf.get("mask_low"), torch.Tensor):
            nf["mask_low"] = nf["mask_low"].detach().cpu().bool()
        slim_faces.append(nf)
    payload = {
        "version": CACHE_VERSION,
        "shape": (int(T), int(H), int(W)),
        "backend": det.get("backend", "sam3"),
        "note": det.get("note", ""),
        "shots": det.get("shots"),
        "faces": slim_faces,
    }
    fd, tmp_path = tempfile.mkstemp(prefix=".det_", suffix=".tmp", dir=cdir)
    os.close(fd)
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
        _prune_lru(cdir)
        return True
    except Exception:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        return False
