"""多角色/单人替换后端引擎（零 BFSNodes 运行时依赖）。

完全基于 ComfyUI 原生节点接口实现：
- 分割与追踪：comfy_extras.nodes_sam3 (SAM3_Detect / SAM3_VideoTrack / SAM3_TrackToMask)
- 条件与引导：comfy_extras.nodes_minimax_h3 (MiniMaxH3ReferenceToVideo / MiniMaxH3AddGuide)
- 引导合成：Preprocessor Map 红/蓝/绿法线混合引导、DWPose 骨骼+面部绘制、单人原视频直出引导
"""

from collections import OrderedDict
import json
import math
import re
from pathlib import Path
from hashlib import sha256

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import pose_roi, reentry, ref_binding

# 关键帧 SAM3_Detect 内存 LRU 缓存，避免「识别人物 → 预览引导 → 执行替换」重复检测
_KF_DETECT_CACHE = OrderedDict()
_KF_DETECT_CACHE_MAX = 4


SUBJECT_COLOR_NAMES = ["red", "blue", "green"]
SUBJECT_RGB = {1: (235, 40, 40), 2: (35, 110, 235), 3: (60, 205, 60)}

# OpenPose 18 点身体骨架连线（兼容 DWPose 输出）
_BODY_LIMBS = [
    (1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7),
    (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13),
    (1, 0), (0, 14), (14, 16), (0, 15), (15, 17),
]
_HAND_LIMBS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]

_BODY_SWAP_V11_PROMPT = (
    "body_swap: subject_definitions: <Subject 1> is the person shown in <Picture 1>, "
    "whose identity, face, head, hair or fur, skin, body shape, proportions and clothing "
    "define the character in the target video. The guide video provides the scene and the "
    "performance: its background, environment, lighting, camera, framing, body pose, hand "
    "and arm movement, head rotation, gaze direction, lip movement and facial expression, "
    "frame by frame; only the main subject of the guide video is replaced: its face, hair, "
    "body and clothing become <Subject 1>.  summary: [video generation + reference] Replace "
    "the guide subject with <Subject 1>, keeping the scene, camera and the complete motion "
    "and performance of the guide video.  detailed_description: [Shot 1] <Subject 1> takes "
    "the exact place of the guide subject and moves with the same timing, body pose, "
    "gestures, head motion, gaze, speech and facial expressions, while keeping the complete "
    "identity from <Picture 1>: facial structure, hair or fur, skin, body shape and clothing "
    "stay stable in every frame. The background, lighting, colors and camera of the guide "
    "video are preserved. Prevent identity drift, clothing changes, texture crawling and "
    "flicker."
)


def _unpack(out):
    if hasattr(out, "args"):
        return out.args
    if isinstance(out, tuple):
        return out
    return (out,)


def _normals_caption(k):
    c = SUBJECT_COLOR_NAMES
    defs = "\n".join(
        f"<Subject {j}> is the subject marked by the {c[j - 1]} normal map in the guide video; "
        f"its appearance comes from <Picture {j}>, its pose and motion from the {c[j - 1]} mark."
        for j in range(1, k + 1)
    )
    ret = "\n".join(
        f"<Subject {j}>: attribute_transfer - keeps the pose and motion of the {c[j - 1]} mark "
        f"and takes the face, hair, body and whole outfit of <Picture {j}> in every frame."
        for j in range(1, k + 1)
    )
    who = ", ".join(f"the {c[j - 1]} subject replaced by <Picture {j}>" for j in range(1, k + 1))
    return (
        "character_swap:\nsubject_definitions:\nThe guide video is the source of the edit. In it, "
        "each subject to replace is marked with its surface-normal map colorized in one solid color "
        "(its 3D surface, without its real colors); the mark says who changes, not where the new look "
        "must end, and everything else in the guide is the real video.\n"
        + defs
        + f"\nsummary: [video editing + reference generation] The target video is the guide video with {who}, "
        "from the first frame to the last, following each mark's pose and motion. Every other person, the layout, "
        "the backgrounds, the camera and the motion stay exactly as in the guide video. Keep held objects and "
        "foreground occluders in their original positions, shapes and colors; they are separate from the subject "
        "being replaced.\nretention_analysis:\n"
        + ret
        + "\nEveryone else, held objects, foreground occluders, the layout and the backgrounds: fully_preserved."
        + "\nNever transfer or bleed the red, blue or green normal-map guide tint onto the generated clothing, "
        "skin, hair or background; render only the real colors and materials from each <Picture>."
    )


def _pose_caption(k):
    c = SUBJECT_COLOR_NAMES
    defs = "\n".join(
        f"<Subject {j}> is the subject marked by the {c[j - 1]} pose skeleton in the guide video; "
        f"its appearance comes from <Picture {j}>, its pose, motion, facial expression and mouth "
        f"movement from the {c[j - 1]} skeleton."
        for j in range(1, k + 1)
    )
    ret = "\n".join(
        f"<Subject {j}>: attribute_transfer - keeps the pose, motion, expression and lip movement "
        f"of the {c[j - 1]} skeleton and takes the face, hair, body shape and whole outfit of "
        f"<Picture {j}> in every frame."
        for j in range(1, k + 1)
    )
    who = ", ".join(f"the {c[j - 1]} subject replaced by <Picture {j}>" for j in range(1, k + 1))
    return (
        "character_swap:\nsubject_definitions:\nThe guide video is the source of the edit. In it, "
        "each subject to replace is erased to plain gray and shown only as its pose skeleton (body, "
        "hands and face, with the eyes and the mouth opening) drawn in one color; the mark gives the "
        "pose and the expression, not the body shape, and everything else in the guide is the real video.\n"
        + defs
        + f"\nsummary: [video editing + reference generation] The target video is the guide video with {who}, "
        "from the first frame to the last, following each skeleton's pose, expression and mouth. Every other "
        "person, the layout, the backgrounds, the camera and the motion stay exactly as in the guide video.\n"
        "retention_analysis:\n"
        + ret
        + "\nEveryone else, the layout and the backgrounds: fully_preserved."
    )


def _sample_keyframe_indices(n_frames, strip_frames, user_frames):
    k = max(1, min(int(strip_frames), int(n_frames)))
    if k == 1:
        base = {0}
    else:
        base = {int(round(i * (n_frames - 1) / (k - 1))) for i in range(k)}
    for fk in (user_frames or {}).keys():
        if str(fk).isdigit():
            idx = int(fk)
            if 0 <= idx < n_frames:
                base.add(idx)
    return sorted(base)


def _save_temp_png(arr_uint8, subfolder, name):
    import folder_paths
    root = Path(folder_paths.get_temp_directory()) / subfolder
    root.mkdir(parents=True, exist_ok=True)
    path = root / name
    if not path.exists():
        tmp = path.with_suffix(".tmp")
        Image.fromarray(arr_uint8).save(tmp, format="PNG")
        tmp.replace(path)
    return {"filename": name, "subfolder": subfolder, "type": "temp"}


def _as_float01(tensor: torch.Tensor) -> torch.Tensor:
    """将 uint8 [0..255] 或浮点 IMAGE 统一转为 float32 [0..1]。"""
    if tensor.dtype == torch.uint8:
        return tensor.to(dtype=torch.float32).mul_(1.0 / 255.0)
    return tensor.float()


def _save_temp_jpg(frame_tensor, subfolder, name, limit=640):
    import folder_paths
    root = Path(folder_paths.get_temp_directory()) / subfolder
    root.mkdir(parents=True, exist_ok=True)
    path = root / name
    if not path.exists():
        t = frame_tensor.detach().cpu()
        if t.dtype == torch.uint8:
            arr = t.numpy()
        else:
            arr = (t.float().clamp(0, 1) * 255).byte().numpy()
        im = Image.fromarray(arr)
        im.thumbnail((limit, limit), Image.Resampling.LANCZOS)
        tmp = path.with_suffix(".tmp")
        im.save(tmp, format="JPEG", quality=82)
        tmp.replace(path)
    return {"filename": name, "subfolder": subfolder, "type": "temp"}


def _encode_sam3_text(sam_clip, text="person"):
    prompts = [part.strip() for part in text.split(",") if part.strip()]
    prompts = [part if re.search(r":\s*\d+(?:\.\d+)?\s*$", part) else f"{part}:8" for part in prompts]
    tokens = sam_clip.tokenize(", ".join(prompts))
    return sam_clip.encode_from_tokens_scheduled(tokens)


def _extract_mask_objects(masks, h, w, min_area=0.002):
    """将 SAM3_Detect 返回的 [K, H, W] 掩码张量解析为候选对象列表。"""
    objs = []
    if masks is None or masks.ndim != 3 or masks.shape[0] <= 0:
        return objs
    for idx in range(int(masks.shape[0])):
        m = (masks[idx].detach().cpu().float() > 0.5).numpy()
        area = float(m.mean())
        if area < min_area:
            continue
        ys, xs = np.where(m)
        if len(xs) == 0:
            continue
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        objs.append({
            "id": "",
            "label": "person",
            "area": area,
            "box": [x0 / w, y0 / h, (x1 - x0 + 1) / w, (y1 - y0 + 1) / h],
            "mask_np": m,
        })
    return objs


def _mask_overlap_ratio(m_new: np.ndarray, m_old: np.ndarray) -> tuple[float, float]:
    """返回 (IoU, 新掩码被旧掩码覆盖的比例)。"""
    inter = float(np.logical_and(m_new, m_old).sum())
    if inter <= 0.0:
        return 0.0, 0.0
    union = float(np.logical_or(m_new, m_old).sum())
    new_area = float(m_new.sum())
    return inter / max(union, 1.0), inter / max(new_area, 1.0)


def _detect_frame_objects(sam_model, sam_cond, frame_bhwc, threshold, added_points, h, w,
                          min_expected=1):
    """在单帧上用 ComfyUI 原生 SAM3_Detect 检出所有候选人物与点选补漏对象。

    自动智能阈值优化：当默认阈值检出人数少于预期替换人数（如连了 3 张参考图但只检出 2 人）
    时，自动降档重试并按面积/重叠去重补捞漏检人物，无需用户手动调阈值。
    """
    from comfy_extras.nodes_sam3 import SAM3_Detect

    # 1) 常规阈值文字检测（person）
    base_thr = float(threshold)
    out = _unpack(
        SAM3_Detect.execute(
            model=sam_model,
            image=frame_bhwc,
            conditioning=sam_cond,
            threshold=base_thr,
            refine_iterations=2,
            individual_masks=True,
        )
    )
    objects = _extract_mask_objects(out[0], h, w, min_area=0.002)

    # 2) 自适应低阈值补漏：仅在检出人数 < min_expected 且当前阈值 > 0.22 时触发
    target_n = max(1, int(min_expected or 1))
    if len(objects) < target_n and base_thr > 0.22:
        fallback_thr = max(0.20, min(base_thr - 0.15, 0.25))
        fb_out = _unpack(
            SAM3_Detect.execute(
                model=sam_model,
                image=frame_bhwc,
                conditioning=sam_cond,
                threshold=fallback_thr,
                refine_iterations=2,
                individual_masks=True,
            )
        )
        # 按面积从大到小优先补捞完整人物，过滤微小噪点与已检出人物的重叠碎片
        fb_cands = _extract_mask_objects(fb_out[0], h, w, min_area=0.005)
        fb_cands.sort(key=lambda o: o["area"], reverse=True)
        for cand in fb_cands:
            dup = False
            for existing in objects:
                iou, cover = _mask_overlap_ratio(cand["mask_np"], existing["mask_np"])
                if iou > 0.35 or cover > 0.60:
                    dup = True
                    break
            if not dup:
                objects.append(cand)

    # 按从左到右排序后再分配稳定 p1/p2/p3 ID（与前端绑定一致）
    objects.sort(key=lambda o: o["box"][0])
    for idx, obj in enumerate(objects):
        obj["id"] = f"p{idx + 1}"

    # 3) 用户点选补漏对象
    for item in added_points:
        oid = str(item.get("id", ""))
        pts = item.get("points") or []
        if not oid or not pts:
            continue
        coords = [{"x": int(round(float(p["x"]) * w)), "y": int(round(float(p["y"]) * h))} for p in pts]
        p_out = _unpack(
            SAM3_Detect.execute(
                model=sam_model,
                image=frame_bhwc,
                positive_coords=json.dumps(coords),
                threshold=min(base_thr, 0.25),
                refine_iterations=2,
                individual_masks=False,
            )
        )
        pm = p_out[0]
        if pm is not None and pm.ndim >= 2:
            m2 = pm[0] if pm.ndim == 3 else pm
            m = (m2.detach().cpu().float() > 0.5).numpy()
            ys, xs = np.where(m)
            if len(xs) == 0:
                continue
            x0, x1 = int(xs.min()), int(xs.max())
            y0, y1 = int(ys.min()), int(ys.max())
            objects.append({
                "id": oid,
                "label": "person",
                "area": float(m.mean()),
                "box": [x0 / w, y0 / h, (x1 - x0 + 1) / w, (y1 - y0 + 1) / h],
                "mask_np": m,
            })

    # 按从左到右排序，稳定对象视觉顺序
    objects.sort(key=lambda o: o["box"][0])
    return objects


# Preprocessor Map rendering adapted from alisson-anjos/ComfyUI-BFSNodes
# bfs_video_segment_picker.py at 84857e7347c30adbcc06c9734f7ad9045c388bd2 (GPL-3.0).
def _clean_mask_batch(binary_b1hw: torch.Tensor, close_px: int = 2, open_px: int = 1) -> torch.Tensor:
    """GPU 形态学遮罩净化：闭运算填补快动作/遮挡孔洞 + 开运算清除边缘毛刺碎点。"""
    m = binary_b1hw
    if close_px > 0:
        k = 2 * close_px + 1
        # 闭运算 = 先膨胀后腐蚀，填平人物衣服上的小空洞/裂缝
        dilated = F.max_pool2d(m, kernel_size=k, stride=1, padding=close_px)
        m = 1.0 - F.max_pool2d(1.0 - dilated, kernel_size=k, stride=1, padding=close_px)
    if open_px > 0:
        k = 2 * open_px + 1
        # 开运算 = 先腐蚀后膨胀，去掉孤立噪点与边缘毛刺
        eroded = 1.0 - F.max_pool2d(1.0 - m, kernel_size=k, stride=1, padding=open_px)
        m = F.max_pool2d(eroded, kernel_size=k, stride=1, padding=open_px)
    return (m > 0.5).float()


def _feather_mask_batch(binary_b1hw: torch.Tensor, feather_px: int, gauss_kernel: torch.Tensor | None) -> torch.Tensor:
    """在张量设备上批量计算内边缘羽化 alpha（等价于向内距离渐变 + 高斯平滑，严格限制在 binary 内）。"""
    if feather_px <= 0:
        return binary_b1hw
    # 连续向内 3x3 腐蚀 feather_px 步并累加归一化，得到 [0, 1] 内距离渐变
    cur = binary_b1hw
    acc = binary_b1hw.clone()
    for _ in range(feather_px - 1):
        # min_pool2d(x) = 1 - max_pool2d(1 - x)
        cur = 1.0 - F.max_pool2d(1.0 - cur, kernel_size=3, stride=1, padding=1)
        acc = acc + cur
        if not cur.any():
            break
    alpha = (acc / float(feather_px)).clamp_(0.0, 1.0)
    if gauss_kernel is not None:
        pad = gauss_kernel.shape[-1] // 2
        alpha = F.conv2d(F.pad(alpha, (pad, pad, pad, pad), mode="reflect"), gauss_kernel)
    return (alpha * binary_b1hw).clamp_(0.0, 1.0)


def _make_gauss_kernel_2d(sigma: float, device: torch.device) -> torch.Tensor:
    radius = max(1, int(round(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    g1 = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    g1 = g1 / g1.sum()
    g2 = torch.outer(g1, g1)
    return g2.view(1, 1, g2.shape[0], g2.shape[1])


def _compose_normal_guide(video, normals, slot_masks, lock_mask, convention):
    n, h, w, _ = video.shape
    video_cpu = video.detach().cpu()
    normals_cpu = normals.detach().cpu()
    guide = torch.empty((n, h, w, 3), dtype=torch.float32)
    union = torch.zeros((n, h, w), dtype=torch.float32)

    try:
        from comfy import model_management
        dev = model_management.get_torch_device()
    except Exception:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    feather_px = round(min(h, w) * 0.01)
    gauss_kernel = _make_gauss_kernel_2d(0.8, dev) if feather_px > 0 else None
    axis = torch.tensor([1.0, -1.0 if convention == "normal_opengl" else 1.0, -1.0],
                        dtype=torch.float32, device=dev)
    luma_w = torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32, device=dev)
    sorted_slots = sorted(slot_masks)
    colors = {slot: torch.tensor(SUBJECT_RGB[slot], dtype=torch.float32, device=dev) / 255.0
              for slot in sorted_slots}

    chunk_size = 16 if dev.type != "cpu" else 8
    with torch.no_grad():
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            v_chunk = _as_float01(video_cpu[start:end]).to(dev, non_blocking=True)
            n_chunk = _as_float01(normals_cpu[start:end]).to(dev, non_blocking=True)

            rgb = ((n_chunk * 2.0 - 1.0) * axis * 0.5 + 0.5).clamp_(0.0, 1.0)
            gray = (rgb * luma_w).sum(dim=-1)  # [B, H, W]
            g_min = gray.amin(dim=(1, 2), keepdim=True)
            g_max = gray.amax(dim=(1, 2), keepdim=True)
            gray = (gray - g_min) / (g_max - g_min + 1e-6)
            detail = (0.25 + 0.75 * gray).unsqueeze(-1)  # [B, H, W, 1]

            protected = None
            if lock_mask is not None:
                lm = torch.from_numpy((lock_mask[start:end] > 0.5).astype(np.float32)).to(dev, non_blocking=True)
                protected = F.max_pool2d(lm.unsqueeze(1), kernel_size=5, stride=1, padding=2) > 0.5

            u_chunk = torch.zeros((end - start, h, w), dtype=torch.float32, device=dev)
            for slot in sorted_slots:
                m_np = (slot_masks[slot][start:end] > 0.5).astype(np.float32)
                target = torch.from_numpy(m_np).to(dev, non_blocking=True).unsqueeze(1)  # [B, 1, H, W]
                if not target.any():
                    continue
                target = _clean_mask_batch(target, close_px=2, open_px=1)
                if protected is not None:
                    target = target * (~protected).float()
                if not target.any():
                    continue
                alpha = _feather_mask_batch(target, feather_px, gauss_kernel).squeeze(1)  # [B, H, W]
                u_chunk = torch.maximum(u_chunk, alpha)
                blend = alpha.unsqueeze(-1)
                fill = detail * colors[slot] * 0.75 + detail * 0.25
                v_chunk = v_chunk * (1.0 - blend) + fill * blend

            guide[start:end] = v_chunk.cpu()
            union[start:end] = u_chunk.cpu()
            del v_chunk, n_chunk, rgb, gray, detail, u_chunk, protected

    return guide, union


def _pts(flat, W, H):
    """[x, y, c, ...] -> list of (x, y) pixels or None; DWPose writes 0..1 coordinates (pixels are handled too). Points
    outside the frame (guessed limbs of a close-up) are dropped."""
    if not flat:
        return []
    arr = [(flat[i], flat[i + 1], flat[i + 2]) for i in range(0, len(flat) - 2, 3)]
    norm = max((max(abs(x), abs(y)) for x, y, c in arr if c > 0), default=0) <= 1.5
    out = []
    for x, y, c in arr:
        if c <= 0 or (x <= 0 and y <= 0):
            out.append(None)
            continue
        px, py = (x * W, y * H) if norm else (x, y)
        out.append((px, py) if (-0.01 * W <= px <= 1.01 * W and -0.01 * H <= py <= 1.01 * H) else None)
    return out


def _limb_ok(a, b, cap):
    return a is not None and b is not None and ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5 <= cap


def _pick_person(people, mask, W, H, min_inside=0.5, min_diag=0.3, exclude=()):
    """The DWPose person of this subject: most of its body/face points inside the subject's OWN mask (not the grown gray
    region, which can swallow someone in the background) and a size that matches it. None when DWPose missed the subject
    in this frame (e.g. an upside-down dancer): then no skeleton is drawn rather than somebody else's."""
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    mdiag = float(np.hypot(xs.max() - xs.min(), ys.max() - ys.min())) + 1
    best, score = None, 0.0
    excl_ids = {id(p) for p in (exclude or ())}
    for p in people or []:
        if id(p) in excl_ids:
            continue
        pts = [q for q in _pts(p.get("pose_keypoints_2d"), W, H) + _pts(p.get("face_keypoints_2d"), W, H) if q]
        if len(pts) < 4:
            continue
        inside = sum(1 for x, y in pts if 0 <= int(y) < H and 0 <= int(x) < W and mask[int(y), int(x)]) / len(pts)
        px, py = [q[0] for q in pts], [q[1] for q in pts]
        pdiag = float(np.hypot(max(px) - min(px), max(py) - min(py)))
        if inside < min_inside or pdiag < min_diag * mdiag:
            continue
        sc = inside + min(pdiag / mdiag, 1.0)
        if sc > score:
            best, score = p, sc
    return best


def _draw_pose(person, color, W, H):
    """The skeleton (body + hands) and a face whose mouth opening and eyes are FILLED areas, so speech and blinks survive
    the video VAE; line widths scale with the person's size. Returns an [H, W, 3] uint8 RGB canvas and its drawn mask."""
    canvas = np.zeros((H, W, 3), np.uint8)
    col = color
    body = _pts(person.get("pose_keypoints_2d"), W, H)
    face = _pts(person.get("face_keypoints_2d"), W, H)
    allp = [q for q in body + face if q]
    if not allp:
        return canvas
    xs, ys = [q[0] for q in allp], [q[1] for q in allp]
    size = max(max(xs) - min(xs), max(ys) - min(ys), 16.0)
    lw = max(2, int(size * 0.025))
    has_face = len(face) >= 68 and sum(1 for q in face[:68] if q) > 40
    head = {0, 14, 15, 16, 17}                         # with a face, the face draws the head (body head points would cover it)
    cap = 0.6 * (W * W + H * H) ** 0.5                 # a limb longer than this is a wrong guess (close-ups)
    fbox, closeup = None, False
    if has_face:
        fq = [q for q in face[:68] if q]
        fx0, fx1 = min(q[0] for q in fq), max(q[0] for q in fq)
        fy0, fy1 = min(q[1] for q in fq), max(q[1] for q in fq)
        mx, my = (fx1 - fx0) * 0.1, (fy1 - fy0) * 0.1
        fbox = (fx0 - mx, fy0 - my, fx1 + mx, fy1 + my)
        closeup = (fy1 - fy0) > 0.3 * H                # the face fills the frame: arms and legs are guesses
    shoulders = {(1, 2), (1, 5)}
    for a, b in _BODY_LIMBS:
        if has_face and (a in head or b in head):
            continue
        if closeup and (a, b) not in shoulders:
            continue
        if a < len(body) and b < len(body) and _limb_ok(body[a], body[b], cap):
            if fbox is not None:                       # never across the face
                cx, cy = (body[a][0] + body[b][0]) / 2, (body[a][1] + body[b][1]) / 2
                if fbox[0] <= cx <= fbox[2] and fbox[1] <= cy <= fbox[3]:
                    continue
            cv2.line(canvas, tuple(map(int, body[a])), tuple(map(int, body[b])), col, lw, cv2.LINE_AA)
    for k, q in enumerate(body):
        if not q or (has_face and k in head) or (closeup and k not in (1, 2, 5)):
            continue
        if fbox is not None and fbox[0] <= q[0] <= fbox[2] and fbox[1] <= q[1] <= fbox[3]:
            continue
        cv2.circle(canvas, tuple(map(int, q)), lw, col, -1, cv2.LINE_AA)
    if has_face and len(body) > 1 and body[1]:          # neck to the chin
        chin = face[8] if face[8] else None
        if chin:
            cv2.line(canvas, tuple(map(int, body[1])), tuple(map(int, chin)), col, max(1, lw // 2), cv2.LINE_AA)
    for key in ("hand_left_keypoints_2d", "hand_right_keypoints_2d"):
        hand = _pts(person.get(key), W, H)
        hp = [q for q in hand if q]
        if len(hp) < 12:                                   # a hand is drawn only when most of it was found
            continue
        hs = max(max(q[0] for q in hp) - min(q[0] for q in hp), max(q[1] for q in hp) - min(q[1] for q in hp))
        if hs > 0.5 * size:                                # a "hand" as big as the person is noise
            continue
        for a, b in _HAND_LIMBS:
            if a < len(hand) and b < len(hand) and _limb_ok(hand[a], hand[b], 0.35 * size):
                cv2.line(canvas, tuple(map(int, hand[a])), tuple(map(int, hand[b])), col, max(1, lw // 2), cv2.LINE_AA)
    if has_face:
        fx = [q[0] for q in face[:68] if q]
        fy = [q[1] for q in face[:68] if q]
        fs = max(max(fx) - min(fx), max(fy) - min(fy), 8.0)
        fw = max(2, int(fs * 0.04))
        light = tuple(min(255, int(c * 0.55 + 255 * 0.45)) for c in col)
        def poly(idx):
            q = [face[i] for i in idx if face[i]]
            return np.array([[int(x), int(y)] for x, y in q], np.int32) if len(q) >= 3 else None
        for idx, closed in ((range(0, 17), False), (range(17, 22), False), (range(22, 27), False), (range(27, 31), False), (range(31, 36), False)):
            pl = poly(idx)
            if pl is not None:
                cv2.polylines(canvas, [pl], closed, col, fw, cv2.LINE_AA)
        for idx in (range(36, 42), range(42, 48)):          # eyes: filled, so a blink is an area closing
            pl = poly(idx)
            if pl is not None:
                cv2.fillPoly(canvas, [pl], light, cv2.LINE_AA)
                cv2.polylines(canvas, [pl], True, col, max(1, fw // 2), cv2.LINE_AA)
        outer, inner = poly(range(48, 60)), poly(range(60, 68))
        if outer is not None:
            cv2.fillPoly(canvas, [outer], col, cv2.LINE_AA)       # lips: solid color
        if inner is not None:
            cv2.fillPoly(canvas, [inner], (20, 20, 20), cv2.LINE_AA)   # mouth opening: dark area, its size = how open
        for q in face[68:70]:
            if q:
                cv2.circle(canvas, tuple(map(int, q)), max(1, fw // 2), (20, 20, 20), -1, cv2.LINE_AA)
    return canvas



def _compose_pose_guide(video, pose_keypoints, slot_masks, tracked_pose=None):
    n, h, w, _ = video.shape
    video_cpu = video.detach().cpu()
    guide = torch.empty((n, h, w, 3), dtype=torch.float32)
    for i in range(n):
        guide[i] = _as_float01(video_cpu[i])
    union = np.zeros((n, h, w), dtype=bool)
    used = [[] for _ in range(n)]
    matches = {}
    tight_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    relaxed_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))

    for slot, masks in sorted(slot_masks.items()):
        binary = (masks > 0.5).astype(np.uint8)
        radius = max(3, int(math.sqrt(float(binary.sum(axis=(1, 2)).mean()) + 1) * 0.08))
        gray_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        people = [None] * n
        present = []
        for i, mask in enumerate(binary):
            if not mask.any():
                continue
            present.append(i)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            region = np.zeros_like(mask)
            cv2.fillPoly(region, contours, 1)
            union[i] |= cv2.dilate(region, gray_kernel) > 0
            if tracked_pose is not None:
                people[i] = tracked_pose[slot][i]
                continue
            candidates = (pose_keypoints[i] or {}).get("people")
            tight = cv2.dilate(mask, tight_kernel) > 0
            person = _pick_person(candidates, tight, w, h, exclude=used[i])
            if person is None:
                relaxed = cv2.dilate(mask, relaxed_kernel) > 0
                person = _pick_person(candidates, relaxed, w, h, min_inside=0.25, min_diag=0.2, exclude=used[i])
            if person is not None:
                people[i] = person
                used[i].append(person)
        matches[slot] = (present, people)

    guide[torch.from_numpy(union)] = 0.5
    for slot, (present, people) in matches.items():
        for i in present:
            person = people[i]
            if person is None:
                person = next((people[j] for j in (i - 1, i + 1, i - 2, i + 2)
                               if 0 <= j < n and people[j] is not None), None)
            if person is not None:
                canvas = torch.from_numpy(_draw_pose(person, SUBJECT_RGB[slot], w, h))
                drawn = canvas.amax(dim=-1) > 0
                guide[i][drawn] = canvas[drawn].float() / 255
    return guide, torch.from_numpy(union.astype(np.float32))


def pick(video, sam_model, sam_clip, state, mode, detect, threshold, strip_frames,
         normals, pose, convention, slots, uid, detect_prompt="person", pose_checkpoint=None,
         inherited=None, overlap=None, reentry_bank=None, min_expected=1):
    """自研 SAM3 关键帧检测、逐帧追踪与红/蓝/绿引导视频合成（零 BFSNodes 依赖）。"""
    from comfy import model_management
    from comfy_extras.nodes_sam3 import SAM3_TrackToMask, SAM3_VideoTrack

    n, h, w, _ = video.shape
    valid = overlap.segments[overlap.index - 1]["end"] - overlap.segments[overlap.index - 1]["start"] if reentry_bank else n
    indices = _sample_keyframe_indices(valid, max(strip_frames, 24) if reentry_bank else strip_frames, state.get("frames"))
    target_text = (detect_prompt or "person").strip() or "person"
    sub = "bz_h3_multiswap/pick_" + sha256(f"{state.get('source_key')}:{target_text}:{threshold}:{strip_frames}".encode()).hexdigest()[:16]

    panel_frames = []
    # 保存每个关键帧的 {oid: mask_np}，供追踪阶段按用户绑定提取初始遮罩
    kf_masks = {}

    # 分镜续段已通过 ShotOverlap 继承全部目标且无手动关键帧绑定时，无需重跑 16 帧 SAM3_Detect
    user_frames_map = state.get("frames") or {}
    skip_detect = bool(
        not detect
        and inherited
        and not reentry_bank
        and not user_frames_map
        and slots
        and all(str(s) in inherited for s in slots)
    )

    if not skip_detect:
        # 收集每个关键帧上的点选补漏签名，作为 LRU 缓存键一部分
        added_by_idx = {}
        for idx in indices:
            user_frame = user_frames_map.get(str(idx), {})
            added = []
            for slot_val in user_frame.values():
                added.extend(slot_val.get("added") or [])
            if added:
                added_by_idx[idx] = added
        cache_key = (
            state.get("source_key"),
            target_text,
            float(threshold),
            int(strip_frames),
            int(min_expected or 1),
            tuple(indices),
            json.dumps(added_by_idx, sort_keys=True, ensure_ascii=False),
        )
        cached = _KF_DETECT_CACHE.get(cache_key)
        if cached is not None:
            _KF_DETECT_CACHE.move_to_end(cache_key)
            kf_masks, panel_frames = cached
        else:
            sam_cond = _encode_sam3_text(sam_clip, target_text)
            for idx in indices:
                frame_bhwc = _as_float01(video[idx:idx + 1])
                added = added_by_idx.get(idx) or []
                objs = _detect_frame_objects(
                    sam_model, sam_cond, frame_bhwc, threshold, added, h, w,
                    min_expected=min_expected,
                )
                kf_masks[idx] = {o["id"]: o["mask_np"] for o in objs}

                img_ref = _save_temp_jpg(video[idx], sub, f"kf_{idx:06d}.jpg")
                ui_objs = []
                for o in objs:
                    alpha = (o["mask_np"].astype(np.uint8) * 255)
                    rgba = np.zeros((h, w, 4), dtype=np.uint8)
                    rgba[..., :3] = 255
                    rgba[..., 3] = alpha
                    m_ref = _save_temp_png(rgba, sub, f"kf_{idx:06d}_{o['id']}.png")
                    ui_objs.append({"id": o["id"], "label": o["label"], "area": o["area"], "box": o["box"], "mask": m_ref})
                panel_frames.append({"frame": idx, "image": img_ref, "objects": ui_objs})
            _KF_DETECT_CACHE[cache_key] = (kf_masks, panel_frames)
            while len(_KF_DETECT_CACHE) > _KF_DETECT_CACHE_MAX:
                _KF_DETECT_CACHE.popitem(last=False)

    panel = {"indices": indices, "frames": panel_frames, "count": n, "timeline": [], "lost": []}

    recovered = {}
    if reentry_bank:
        recovered = reentry.find_people(video, kf_masks, reentry_bank, [str(slot) for slot in slots])
    if detect or (reentry_bank and not recovered):
        model_management.unload_model_and_clones(sam_model, unload_additional_models=False)
        model_management.unload_model_and_clones(sam_clip.patcher, unload_additional_models=False)
        empty_mask = torch.zeros((n, h, w), dtype=torch.float32)
        report = {"mode": "detect", "keyframes": len(indices), "active_subjects": [], "cuts": []}
        if reentry_bank:
            report["reentry"] = "review"
        return (empty_mask, video, video, json.dumps(report), video, video), panel, report

    slot_seeds = dict(inherited or recovered)
    for fk, bindings in sorted((state.get("frames") or {}).items(), key=lambda item: int(item[0])):
        fi = int(fk)
        candidates = kf_masks[fi]
        for s_key, item in bindings.items():
            selected = item.get("selected") or []
            if not selected:
                continue
            if any(oid not in candidates for oid in selected):
                raise ValueError(f"第 {fi + 1} 帧的绑定对象已失效，请重新识别或补选。")
            combined = candidates[selected[0]].copy()
            for oid in selected[1:]:
                combined |= candidates[oid]
            slot_seeds.setdefault(s_key, []).append((fi, combined))

    active_subjects = sorted(int(s) for s in slot_seeds if s != "lock")
    if active_subjects != slots:
        raise ValueError("追踪未找到全部绑定角色。请返回识别，检查关键帧绑定。")

    def track_multi(images, initial_masks):
        """单次 SAM3_VideoTrack 同时追踪多个目标（共享同一段视频编码特征，多人场景提速 ~N 倍）。"""
        init_tensor = torch.stack(
            [torch.from_numpy(np.ascontiguousarray(m)).float() for m in initial_masks],
            dim=0,
        )
        track_data = _unpack(SAM3_VideoTrack.execute(
            images=_as_float01(images), model=sam_model,
            initial_mask=init_tensor,
            detection_threshold=float(threshold),
            max_objects=len(initial_masks),
            detect_interval=1,
        ))[0]
        out_masks = []
        for obj_idx in range(len(initial_masks)):
            m = _unpack(SAM3_TrackToMask.execute(track_data=track_data, object_indices=str(obj_idx)))[0]
            out_masks.append(m.detach().cpu().float().numpy())
        return out_masks

    lock_seeds = slot_seeds.get("lock") if mode == "法线引导" else None

    # 收集全部待追踪目标（角色槽位 + 可选保护区），按共享的 (anchor, end) / (start, anchor) 区间合批追踪
    # 跨切镜/续段自动重识别命中的锚点允许反向追踪到第 0 帧，避免新镜头开头几帧侧脸未替换闪烁
    track_targets = [(s, slot_seeds[str(s)], False) for s in active_subjects]
    if lock_seeds:
        track_targets.append(("lock", lock_seeds, False))

    tracked_results = {key: np.empty((n, h, w), dtype=np.float32) for key, _, _ in track_targets}
    fwd_groups = {}  # (anchor, end) -> list[(key, mask)]
    rev_groups = {}  # (start, anchor) -> list[(key, mask)]

    for key, seeds, forward_only in track_targets:
        full = tracked_results[key]
        start = 0
        for i, (anchor, mask) in enumerate(seeds):
            # Each frame uses the nearest manual anchor for this slot.
            end = (anchor + seeds[i + 1][0]) // 2 + 1 if i + 1 < len(seeds) else n
            if start < anchor:
                if forward_only:
                    full[start:anchor] = 0
                else:
                    rev_groups.setdefault((start, anchor), []).append((key, mask))
            fwd_groups.setdefault((anchor, end), []).append((key, mask))
            start = end

    for (start, anchor), items in rev_groups.items():
        rev_imgs = torch.flip(video[start:anchor + 1], dims=[0])
        rev_masks = track_multi(rev_imgs, [m for _, m in items])
        for (key, _), rev_m in zip(items, rev_masks):
            tracked_results[key][start:anchor] = rev_m[:0:-1]

    for (anchor, end), items in fwd_groups.items():
        fwd_masks = track_multi(video[anchor:end], [m for _, m in items])
        for (key, _), fwd_m in zip(items, fwd_masks):
            tracked_results[key][anchor:end] = fwd_m

    slot_masks = {}
    lost_ranges = []
    for s in active_subjects:
        tracked = tracked_results[s]
        slot_masks[s] = tracked
        # 统计丢失区间（供前端提示）
        in_loss, start_l = False, 0
        for i in range(n):
            empty = tracked[i].max() < 0.25
            if empty and not in_loss:
                in_loss, start_l = True, i
            elif not empty and in_loss:
                lost_ranges.append({"subject": str(s), "start": start_l, "end": i - 1})
                in_loss = False
        if in_loss:
            lost_ranges.append({"subject": str(s), "start": start_l, "end": n - 1})

    lock_mask = tracked_results.get("lock") if lock_seeds else None
    if overlap:
        outgoing = {str(slot): mask for slot, mask in slot_masks.items()}
        if lock_mask is not None:
            outgoing["lock"] = lock_mask
        overlap.save(video, outgoing)
        overlap.preserve_prefix(video, 0)
        if not inherited and not reentry_bank and not lock_seeds:
            bank = {}
            for slot, seeds in slot_seeds.items():
                examples = []
                for anchor, mask in seeds[:3]:
                    crop = reentry.crop_person(video[anchor], mask)
                    if crop is not None:
                        examples.append(crop)
                    for nearby in [f for f in indices if anchor < f <= anchor + 24][:2]:
                        crop = reentry.crop_person(video[nearby], outgoing[slot][nearby] > 0.5)
                        if crop is not None:
                            examples.append(crop)
                if examples:
                    bank[slot] = np.stack(examples)
            others = []
            for frame, bindings in state["frames"].items():
                selected = {oid for item in bindings.values() for oid in item.get("selected", [])}
                for oid, mask in kf_masks[int(frame)].items():
                    if oid not in selected:
                        crop = reentry.crop_person(video[int(frame)], mask)
                        if crop is not None:
                            others.append(crop)
            if others:
                bank["others"] = np.stack(others[:8])
            overlap.save_bank(bank)
    panel["lost"] = lost_ranges
    model_management.unload_model_and_clones(sam_model, unload_additional_models=False)
    model_management.unload_model_and_clones(sam_clip.patcher, unload_additional_models=False)

    if mode == "法线引导":
        guide_video, union_mask = _compose_normal_guide(video, normals, slot_masks, lock_mask, convention)
    else:
        tracked_pose = None
        if pose_checkpoint:
            tracked_pose = pose_roi.infer_tracks(
                video, slot_masks, pose_checkpoint, model_management.get_torch_device(),
                model_management.throw_exception_if_processing_interrupted,
            )
        guide_video, union_mask = _compose_pose_guide(video, pose, slot_masks, tracked_pose)

    report = {
        "mode": mode,
        "engine": "native_sam3",
        "active_subjects": active_subjects,
        "lost": lost_ranges,
        "cuts": [],
    }
    if recovered:
        report["reentry"] = {slot: seeds[0][0] for slot, seeds in recovered.items()}
    if mode == "骨骼引导":
        report["pose_source"] = pose_checkpoint.name if pose_checkpoint else pose_roi.EXTERNAL_POSE
        if pose_checkpoint:
            report["pose_provider"] = "CUDAExecutionProvider"
    return (union_mask, guide_video, guide_video, json.dumps(report, ensure_ascii=False), guide_video, guide_video, slot_masks), panel, report


def _lock_audio_stream(latent, audio_vae, driver_audio):
    from comfy.nested_tensor import NestedTensor
    from comfy_extras.nodes_minimax_h3 import AUDIO_LATENT_FPS
    from comfy_extras.nodes_audio import VAEEncodeAudio

    video, audio = latent["samples"].unbind()
    sample_rate = driver_audio["sample_rate"]
    waveform = driver_audio["waveform"][:1]
    length = round(audio.shape[-1] * sample_rate / AUDIO_LATENT_FPS)
    waveform = torch.nn.functional.pad(waveform, (0, length - waveform.shape[-1]))
    encoded = _unpack(VAEEncodeAudio.execute(
        vae=audio_vae, audio={"waveform": waveform, "sample_rate": sample_rate},
    ))[0]["samples"]
    if encoded.shape[:-1] != audio.shape[:-1] or encoded.shape[-1] < audio.shape[-1]:
        raise ValueError("音频驱动编码与 H3 声音流不匹配，请检查音频 VAE。")
    encoded = encoded[..., :audio.shape[-1]].to(audio)
    return {
        **latent,
        "samples": NestedTensor((video, encoded)),
        "noise_mask": NestedTensor((
            video.new_ones((video.shape[0], 1, *video.shape[2:])),
            audio.new_zeros((audio.shape[0], 1, *audio.shape[2:])),
        )),
    }


def encode(clip, vae, guide, mode, refs, n, h, w, audio_vae=None, driver_audio=None, custom_prompt="",
           ref_image_size="match", slot_masks=None, active_subjects=None):
    """使用 ComfyUI 原生 MiniMaxH3ReferenceToVideo + MiniMaxH3AddGuide 构建条件（零 BFSNodes 依赖）。
    - 当 custom_prompt 非空时，允许不提供参考图，直接按提示词替换物品/角色；
    - 音频驱动写入采样声音流并锁噪；
    - ref_image_size 支持 'match'（默认快）与 'max'（高清参考图，防长视频/快动作服装串色）。
    """
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3AddGuide, MiniMaxH3ReferenceToVideo

    valid_refs = [r for r in refs if r is not None]
    custom = (custom_prompt or "").strip()
    if not valid_refs and not custom:
        raise ValueError("请提供参考图 1，或在「自定义提示词」中填写要替换的内容。")

    ref_dict = {f"image{i + 1}": img for i, img in enumerate(valid_refs)}
    if custom:
        prompt_text = custom
    elif mode == "单人直出":
        prompt_text = _BODY_SWAP_V11_PROMPT
    elif mode == "法线引导":
        prompt_text = _normals_caption(len(valid_refs))
    else:
        prompt_text = _pose_caption(len(valid_refs))

    ref_size = "max" if str(ref_image_size) == "max" else "match"
    try:
        # 优先在加载 15GB Qwen3-VL 之前先用 Video VAE 编码 guide 视频，
        # 使 guide + 3 张参考图的 VAE 编码连续在同一次显存驻留内完成，避免
        # 「VAE -> 15GB Qwen 踢出 VAE -> 重载 VAE 编 guide」的来回换出
        pre_guide_latent = None
        if vae is not None and hasattr(vae, "encode") and guide is not None:
            try:
                import node_helpers
                from comfy_extras.nodes_minimax_h3 import _resize as _h3_resize

                g_frames = _as_float01(guide)
                g_count = int(g_frames.shape[0])
                if g_count < 5:
                    g_count = 1
                else:
                    while g_count % 17 != 5:
                        g_count -= 1
                g_resized = _h3_resize(g_frames[:g_count], int(w), int(h), "center")
                pre_guide_latent = vae.encode(g_resized)
                del g_frames, g_resized
            except Exception:
                pre_guide_latent = None

        r2v = _unpack(
            MiniMaxH3ReferenceToVideo.execute(
                clip=clip,
                prompt=prompt_text,
                width=int(w),
                height=int(h),
                length=int(n),
                ref_image_size=ref_size,
                vae=vae,
                ref_images=ref_dict,
            )
        )
        positive, latent = r2v[0], r2v[1]

        if pre_guide_latent is not None:
            import node_helpers
            keyframes = list(positive[0][1].get("minimax_keyframes", []))
            keyframes.append({"resolved_frame_index": 0, "latent": pre_guide_latent})
            pos_out = node_helpers.conditioning_set_values(positive, {"minimax_keyframes": keyframes})
        else:
            guided = _unpack(
                MiniMaxH3AddGuide.execute(
                    positive=positive,
                    latent=latent,
                    frame_idx=0,
                    vae=vae,
                    image=_as_float01(guide),
                )
            )
            pos_out = guided[0]

        if driver_audio is not None:
            latent = _lock_audio_stream(latent, audio_vae, driver_audio)
    finally:
        # 编码完立即释放 15GB Qwen3-VL 文本编码器与 Video/Audio VAE，防止后续加载 H3 时
        # 触发 DynamicVRAM Pin error 与 3GB+ 权重 offload 拖慢采样
        try:
            from comfy import model_management
            for obj in (clip, vae, audio_vae):
                patcher = getattr(obj, "patcher", None)
                if patcher is not None:
                    model_management.unload_model_and_clones(patcher, unload_additional_models=False)
            model_management.soft_empty_cache()
        except Exception:
            pass
    # 方案 A（零新增节点/参数）：有参考图且有 SAM3 分角色遮罩时，自动挂载区域参考注意力绑定
    # （仅在 SLA 首段定型 dense 步或未开 SLA 时生效，后段稀疏步保持 SLA 加速）
    if slot_masks and valid_refs and active_subjects:
        pos_out = ref_binding.attach_to_conditioning(pos_out, slot_masks, active_subjects, latent)
    return pos_out, latent, prompt_text
