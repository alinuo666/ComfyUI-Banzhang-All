"""只把低分辨率预览传给前端；推理仍使用完整原始张量。"""
import base64
from io import BytesIO
from PIL import Image
import torch


def jpeg(frame, limit=480):
    arr = (frame.detach().cpu().float().clamp(0, 1) * 255).byte().numpy()
    image = Image.fromarray(arr)
    image.thumbnail((limit, limit), Image.Resampling.LANCZOS)
    out = BytesIO()
    image.save(out, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode("ascii")


def _subject_thumbs(panel, source_frames):
    """按检测框从真实源帧裁剪候选人物缩略图，供角色卡片展示真实头像。"""
    if source_frames is None or not panel or not panel.get("frames"):
        return {}
    thumbs = {}
    indices = [int(i) for i in panel.get("indices", [])]
    n, h, w = int(source_frames.shape[0]), int(source_frames.shape[1]), int(source_frames.shape[2])
    for idx, frame_info in zip(indices, panel.get("frames", [])):
        if idx < 0 or idx >= n:
            continue
        frame_tensor = source_frames[idx]
        for obj in frame_info.get("objects", []):
            oid = str(obj.get("id", ""))
            box = obj.get("box")
            if not oid or oid in thumbs or not box or len(box) != 4:
                continue
            bx, by, bw, bh = [float(v) for v in box]
            x0 = max(0, min(w - 1, int(bx * w)))
            y0 = max(0, min(h - 1, int(by * h)))
            x1 = max(x0 + 1, min(w, int((bx + bw) * w)))
            y1 = max(y0 + 1, min(h, int((by + bh) * h)))
            crop = frame_tensor[y0:y1, x0:x1]
            if crop.numel() > 0:
                thumbs[oid] = jpeg(crop, limit=140)
    return thumbs


def payload(panel, result, refs, state, stage, mode, report, prompt="", source_frames=None):
    indices = [int(i) for i in panel["indices"]]
    # 额外保留整个镜头的追踪时间轴（上游产生的真实预览），而非伪造动画。
    # 引导序列使用确定性 approval 哈希复用缓存，避免重复预览在 temp 目录堆积。
    guide_key = "guide:" + (state.get("approval") or state.get("source_key") or "default")
    if mode in ("骨骼引导", "法线引导"):
        guide_key += ":track-recovery-v1"
    if mode == "骨骼引导":
        guide_key += ":adaptive-blocks-v3"
    source_sequence = frame_files(source_frames, "source:" + state["source_key"]) if source_frames is not None else None
    guide_sequence = None
    if stage != "识别人物":
        guide_sequence = source_sequence if result[4] is source_frames else frame_files(result[4], guide_key)
    return {
        "panels": panel["frames"],
        "indices": indices,
        "count": int(panel["count"]),
        "timeline": panel.get("timeline", []),
        "lost": panel.get("lost", []),
        "track_recovery": report.get("track_recovery", {}),
        "cuts": report.get("cuts", []),
        "refs": [jpeg(x[0], 180) if x is not None else None for x in refs],
        "subject_thumbs": _subject_thumbs(panel, source_frames),
        "guides": [jpeg(result[4][i]) for i in indices] if stage != "识别人物" else [],
        "maps": [jpeg(result[5][i]) for i in indices] if len(result) > 5 and stage != "识别人物" else [],
        "state": state,
        "stage": stage,
        "mode": mode,
        "prompt": prompt,
        "source_sequence": source_sequence,
        "guide_sequence": guide_sequence,
    }


def frame_files(frames, key):
    """低分辨率 JPEG 时间轴；由 ComfyUI temp 管理，不在 WS 中传整段 base64。"""
    import os
    from concurrent.futures import ThreadPoolExecutor
    import folder_paths
    from pathlib import Path
    from hashlib import sha256
    subfolder = "bz_h3_multiswap/" + sha256(key.encode()).hexdigest()
    root = Path(folder_paths.get_temp_directory()) / subfolder
    root.mkdir(parents=True, exist_ok=True)

    todo = []
    n_frames = len(frames)
    for i in range(n_frames):
        path = root / f"{i:06d}.jpg"
        if not path.exists():
            todo.append((i, path))

    def _write_one(item):
        idx, path = item
        frame = frames[idx]
        t = frame.detach().cpu()
        if t.dtype == torch.uint8:
            arr = t.numpy()
        else:
            arr = (t.float().clamp(0, 1) * 255).byte().numpy()
        image = Image.fromarray(arr)
        image.thumbnail((640, 480), Image.Resampling.LANCZOS)
        tmp = path.with_suffix(".tmp")
        image.save(tmp, format="JPEG", quality=78)
        tmp.replace(path)

    if len(todo) > 4:
        workers = min(8, os.cpu_count() or 4, len(todo))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_write_one, todo))
    else:
        for item in todo:
            _write_one(item)
    return {"subfolder": subfolder, "type": "temp", "count": n_frames}
