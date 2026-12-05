# -*- coding: utf-8 -*-
"""🪞 人脸修复台渲染内核 V3.2：稳定规划 → 亚像素仿射裁剪 → 三阶段显存调度 → GPU 批量逆贴回。

核心升级（融合 FaceRefine v3.2 成熟机制 + 保留 SAM3.1 像素级遮罩优势）：
  1) 亚像素浮点仿射裁剪与逆仿射贴回：动态框先做高斯平滑保留浮点坐标，
     用 F.affine_grid + F.grid_sample 一步完成裁剪与逆贴回，消灭整数取整抖动；
  2) 原片物理像素口径羽化 + 温和限幅加权色彩匹配：远近景过渡宽度一致，消除贴皮感；
  3) 三阶段批处理显存调度：先全段 VAE 加速编码落盘 → 统一 H3 DiT 采样 + AIMDO 清理 →
     统一 VAE 解码与 GPU 批量贴回，多人修脸时 VAE 与 DiT 仅切换 1 次；
  4) 近景清晰大脸平滑淡出：单帧人脸高度接近清晰阈值时平滑衰减贴回权重，防特写变脸。
"""

import math
import os
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..core.banzhang_subject_redraw_core import plan_and_crop
from ..core.banzhang_mask_to_latent import mask_to_latent

from . import detection, inpaint, preview, vae_accel

# 逐步预览档位：抽 24 格长边 480，4 步合计 <1 秒
PREVIEW_STEP_FRAMES = 24
PREVIEW_STEP_RES = 480

# 小脸在采样画布里的短边参考阈值
MIN_CROP_FACE_SIDE = 128.0

# 超过此原片像素高度的清晰近景脸，在贴回时逐步淡出融合权重（默认 240px）
DEFAULT_CLEAR_FACE_PX = 240.0

# H3 单次采样最大合法像素帧数（17k+5 网格上限）与跨窗接力上下文重叠帧数（17*1+5=22）
H3_MAX_FRAMES = 362
HANDOFF_CONTEXT_FRAMES = 22


def _h3_video_latent_frames(pixel_frames):
    """H3 17k+5 网格下像素帧数对应的视频潜空间帧数。"""
    n = max(5, int(pixel_frames))
    return 2 if n <= 5 else ((n - 5) // 17) * 5 + 2


def _plan_progressive_windows(s, e, max_frames=None, context_frames=None):
    """将单镜头有效段 [s, e) 规划为 <= max_frames 的渐进接力窗口列表。

    <= max_frames 时返回单窗口（零拆分、零额外开销）；
    > max_frames 时按 context_frames 重叠切窗，供阶段 2 做尾部潜空间无缝接力。
    """
    if max_frames is None:
        max_frames = H3_MAX_FRAMES
    if context_frames is None:
        context_frames = HANDOFF_CONTEXT_FRAMES
    s, e = int(s), int(e)
    total = e - s
    if total <= max_frames:
        return [{
            "ws": s, "we": e, "new_s": s, "new_e": e,
            "ctx": 0, "win_idx": 0, "win_total": 1,
        }]
    ctx = max(5, min(int(context_frames), max_frames // 2))
    raw = []
    cur_new_s = s
    while cur_new_s < e:
        if not raw:
            ws = s
            we = min(e, ws + max_frames)
            raw.append({"ws": ws, "we": we, "new_s": ws, "new_e": we, "ctx": 0})
            cur_new_s = we
        else:
            ws = max(s, cur_new_s - ctx)
            we = min(e, ws + max_frames)
            raw.append({"ws": ws, "we": we, "new_s": cur_new_s, "new_e": we, "ctx": cur_new_s - ws})
            cur_new_s = we
    win_total = len(raw)
    for idx, w in enumerate(raw):
        w["win_idx"] = idx
        w["win_total"] = win_total
    return raw


def _save_debug(img, name):
    """把 [H,W,3] 0-1 张量存成 PNG：仅在设置 BZ_FACEFIX_DEBUG=1 时落盘。"""
    if not os.environ.get("BZ_FACEFIX_DEBUG"):
        return
    try:
        import cv2
        out_dir = os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "_selftest_out", "facefix_debug")
        os.makedirs(out_dir, exist_ok=True)
        arr = (img.detach().clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
        cv2.imwrite(os.path.join(out_dir, name),
                    cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    except Exception:
        pass


def _gaussian_1d(vals, window):
    """反思边界一维高斯平滑，用于消除规划框的高频量化抖动。"""
    vals = np.asarray(vals, dtype=np.float64)
    n = len(vals)
    if window <= 1 or n < 3:
        return vals
    w = min(int(window), n)
    if w % 2 == 0:
        w = max(3, w - 1)
    if w < 3:
        return vals
    pad = w // 2
    x = np.arange(-pad, pad + 1, dtype=np.float64)
    sigma = max(w / 6.0, 0.5)
    kernel = np.exp(-(x * x) / (2.0 * sigma * sigma))
    kernel /= kernel.sum()
    padded = np.pad(vals, pad, mode="reflect")
    return np.convolve(padded, kernel, mode="valid")[:n]


def _smooth_boxes_float(boxes, img_w, img_h, pos_win=9, size_win=15):
    """把 MaskVid 规划出的整数框转为亚像素浮点平滑轨迹。

    静止大框（所有帧完全一致）原样保留，避免无意义的插值；
    动态平移/变焦框做高斯平滑，彻底消除整数取整带来的 1px 往复抖动。
    """
    n = len(boxes)
    if n < 3:
        return [dict(b[0]) for b in boxes]
    raw = [b[0] for b in boxes]
    xs = np.array([float(b["x"]) for b in raw], dtype=np.float64)
    ys = np.array([float(b["y"]) for b in raw], dtype=np.float64)
    ws = np.array([float(b["width"]) for b in raw], dtype=np.float64)
    hs = np.array([float(b["height"]) for b in raw], dtype=np.float64)
    if (xs.max() - xs.min() < 1e-3 and ys.max() - ys.min() < 1e-3
            and ws.max() - ws.min() < 1e-3 and hs.max() - hs.min() < 1e-3):
        return [dict(b) for b in raw]

    cx = _gaussian_1d(xs + ws * 0.5, pos_win)
    cy = _gaussian_1d(ys + hs * 0.5, pos_win)
    sw = _gaussian_1d(ws, size_win)
    sh = _gaussian_1d(hs, size_win)

    out = []
    for i in range(n):
        bw = float(np.clip(sw[i], 8.0, float(img_w)))
        bh = float(np.clip(sh[i], 8.0, float(img_h)))
        x = float(np.clip(cx[i] - bw * 0.5, 0.0, max(0.0, float(img_w) - bw)))
        y = float(np.clip(cy[i] - bh * 0.5, 0.0, max(0.0, float(img_h) - bh)))
        out.append({"x": x, "y": y, "width": bw, "height": bh})
    return out


def _affine_crop_sequence(images, masks, float_boxes, out_h, out_w, chunk=16):
    """GPU/CPU 批量亚像素仿射裁剪（align_corners=False），一次双线性采样完成裁剪+缩放。"""
    n, img_h, img_w = int(images.shape[0]), int(images.shape[1]), int(images.shape[2])
    try:
        import comfy.model_management as mm
        dev = mm.get_torch_device()
    except Exception:
        dev = images.device

    cropped_imgs = torch.empty((n, int(out_h), int(out_w), 3), dtype=torch.float32)
    cropped_msks = torch.empty((n, int(out_h), int(out_w)), dtype=torch.float32)

    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        m = e - s
        theta = torch.empty((m, 2, 3), dtype=torch.float32, device=dev)
        for j, i in enumerate(range(s, e)):
            b = float_boxes[i]
            x, y, bw, bh = float(b["x"]), float(b["y"]), float(b["width"]), float(b["height"])
            theta[j, 0, 0] = bw / float(img_w)
            theta[j, 0, 1] = 0.0
            theta[j, 0, 2] = (2.0 * x + bw) / float(img_w) - 1.0
            theta[j, 1, 0] = 0.0
            theta[j, 1, 1] = bh / float(img_h)
            theta[j, 1, 2] = (2.0 * y + bh) / float(img_h) - 1.0

        grid = F.affine_grid(theta, (m, 3, int(out_h), int(out_w)), align_corners=False)
        src_img = images[s:e, ..., :3].to(dev, dtype=torch.float32).movedim(-1, 1)
        c_img = F.grid_sample(src_img, grid, mode="bilinear",
                              padding_mode="border", align_corners=False)
        cropped_imgs[s:e] = c_img.movedim(1, -1).clamp(0.0, 1.0).cpu()

        src_msk = masks[s:e].to(dev, dtype=torch.float32).unsqueeze(1)
        c_msk = F.grid_sample(src_msk, grid, mode="nearest",
                              padding_mode="zeros", align_corners=False)
        cropped_msks[s:e] = c_msk[:, 0].cpu()
    return cropped_imgs, cropped_msks


def _gaussian_blur_mask_2d(mask_4d, radius):
    """可分离二维高斯模糊（[B,1,H,W]），用于生成自然平滑的贴回羽化过渡。"""
    if radius <= 0:
        return mask_4d
    k = 2 * int(radius) + 1
    shortest = min(int(mask_4d.shape[-2]), int(mask_4d.shape[-1]))
    if shortest <= k:
        k = max(3, int(shortest // 2) | 1)
    sigma = max(k / 6.0, 0.5)
    x = torch.arange(k, device=mask_4d.device, dtype=torch.float32) - (k // 2)
    g = torch.exp(-(x * x) / (2.0 * sigma * sigma))
    g = (g / g.sum()).to(mask_4d.dtype)
    pad = k // 2
    m = F.conv2d(F.pad(mask_4d, (pad, pad, 0, 0), mode="replicate"), g.view(1, 1, 1, k))
    m = F.conv2d(F.pad(m, (0, 0, pad, pad), mode="replicate"), g.view(1, 1, k, 1))
    return m


def _box_edge_feather_mask(ch, cw, f_can, device):
    """画布空间四边余弦羽化遮罩 [1,1,ch,cw]，贴回时消除裁剪矩形框边。"""
    m = torch.ones((ch, cw), device=device, dtype=torch.float32)
    f = int(max(0, min(f_can, min(ch, cw) // 2 - 1)))
    if f <= 0:
        return m.view(1, 1, ch, cw)
    ramp = 0.5 - 0.5 * torch.cos(
        torch.linspace(0.0, math.pi, f + 2, device=device, dtype=torch.float32)[1:-1]
    )
    m[:f, :] *= ramp.view(-1, 1)
    m[ch - f:, :] *= ramp.flip(0).view(-1, 1)
    m[:, :f] *= ramp.view(1, -1)
    m[:, cw - f:] *= ramp.flip(0).view(1, -1)
    return m.view(1, 1, ch, cw)


def _affine_uncrop_blend(original_images, sampled_crops, crop_masks, float_boxes,
                         feather_src_px, colour_match=0.85, frame_weights=None):
    """GPU 批量亚像素局部 ROI 逆仿射贴回 + 原片物理像素羽化 + 温和限幅加权色彩匹配。

    1) 羽化半径按原片物理像素折算到画布空间（f_can = round(feather * ch / crop_h)），
       远景小脸与近景大脸在最终成片上的过渡带物理宽度完全一致；
    2) 仅在 SAM3 分割脸区外扩后的软遮罩内贴回（乘以框边羽化兜底），最大程度保留原片背景；
    3) 掩码加权均值/标准差色彩匹配加温和限幅（增益 [0.85, 1.18]、平移 ±0.08），消除贴皮感又不偏色；
    4) 仅对每帧裁剪框包围盒 ROI 做 grid_sample，显存极省且速度快。
    """
    n = min(int(original_images.shape[0]), int(sampled_crops.shape[0]), len(float_boxes))
    out = original_images[:n, ..., :3].clone()
    img_h, img_w = int(out.shape[1]), int(out.shape[2])
    ch, cw = int(sampled_crops.shape[1]), int(sampled_crops.shape[2])

    try:
        import comfy.model_management as mm
        dev = mm.get_torch_device()
    except Exception:
        dev = out.device

    xs = torch.linspace(-1.0, 1.0, img_w, device=dev, dtype=torch.float32) * ((img_w - 1.0) / float(img_w))
    ys = torch.linspace(-1.0, 1.0, img_h, device=dev, dtype=torch.float32) * ((img_h - 1.0) / float(img_h))

    base_feather = max(0, int(feather_src_px))
    cm = float(np.clip(colour_match, 0.0, 1.0))

    for i in range(n):
        fw = 1.0 if frame_weights is None else float(frame_weights[i])
        if fw <= 1e-4:
            continue
        b = float_boxes[i]
        x, y, bw, bh = float(b["x"]), float(b["y"]), float(b["width"]), float(b["height"])
        if bw < 1.0 or bh < 1.0:
            continue

        # ROI 局部逆仿射坐标范围（多留 1px 容差）
        x0 = max(0, int(math.floor(x - bw / max(1.0, float(cw)) - 1.0)))
        x1 = min(img_w, int(math.ceil(x + bw + bw / max(1.0, float(cw)) + 1.0)))
        y0 = max(0, int(math.floor(y - bh / max(1.0, float(ch)) - 1.0)))
        y1 = min(img_h, int(math.ceil(y + bh + bh / max(1.0, float(ch)) + 1.0)))
        if x0 >= x1 or y0 >= y1:
            continue

        # 羽化与外扩按原片物理像素折算到画布像素，避免远景小脸边缘变硬
        scale_y = float(ch) / max(bh, 1.0)
        f_can = int(round(base_feather * scale_y)) if base_feather > 0 else 0
        f_can = max(0, min(f_can, min(ch, cw) // 3))
        dil_can = max(2, min(int(round(6.0 * scale_y)), min(ch, cw) // 6))

        # 用 SAM3 像素级脸区遮罩外扩 + 高斯模糊，再与裁剪框四边软遮罩相乘兜底
        mk = crop_masks[i:i + 1].to(dev, dtype=torch.float32).unsqueeze(1)
        if mk.shape[-2:] != (ch, cw):
            mk = F.interpolate(mk, size=(ch, cw), mode="bilinear", align_corners=False)
        k_dil = 2 * dil_can + 1
        mk = F.max_pool2d(mk, k_dil, stride=1, padding=dil_can)
        if f_can > 0:
            mk = _gaussian_blur_mask_2d(mk, f_can).clamp(0.0, 1.0)
            edge_m = _box_edge_feather_mask(ch, cw, max(4, f_can), dev)
            mk = (mk * edge_m).clamp(0.0, 1.0)
        else:
            mk = mk.clamp(0.0, 1.0)

        gx = xs[x0:x1] * (float(img_w) / bw) + ((float(img_w) - 2.0 * x) / bw - 1.0)
        gy = ys[y0:y1] * (float(img_h) / bh) + ((float(img_h) - 2.0 * y) / bh - 1.0)
        yy, xx = torch.meshgrid(gy, gx, indexing="ij")
        grid = torch.stack((xx, yy), dim=-1).unsqueeze(0)

        crop_t = sampled_crops[i:i + 1, ..., :3].to(dev, dtype=torch.float32).movedim(-1, 1)
        patch = F.grid_sample(crop_t, grid, mode="bilinear",
                              padding_mode="zeros", align_corners=False).movedim(1, -1)
        m = F.grid_sample(mk, grid, mode="bilinear",
                          padding_mode="zeros", align_corners=False).clamp(0.0, 1.0).movedim(1, -1)

        base = out[i:i + 1, y0:y1, x0:x1, :3].to(dev, dtype=torch.float32)

        # 掩码加权均值/标准差色彩匹配（带温和限幅，防止过曝或通道偏色）
        if cm > 0.0:
            wsum = m.sum(dim=(1, 2), keepdim=True)
            if float(wsum.item()) > 16.0:
                wsum_c = wsum.clamp_min(1e-6)
                bmu = (base * m).sum(dim=(1, 2), keepdim=True) / wsum_c
                pmu = (patch * m).sum(dim=(1, 2), keepdim=True) / wsum_c
                bsd = (((base - bmu) ** 2 * m).sum(dim=(1, 2), keepdim=True) / wsum_c).sqrt().clamp_min(1e-4)
                psd = (((patch - pmu) ** 2 * m).sum(dim=(1, 2), keepdim=True) / wsum_c).sqrt().clamp_min(1e-4)
                gain = (bsd / psd).clamp(0.85, 1.18)
                shift = (bmu - pmu).clamp(-0.08, 0.08)
                adj = (patch - pmu) * gain + pmu + shift
                patch = (patch + (adj - patch) * cm).clamp(0.0, 1.0)

        eff_m = (m * fw).clamp(0.0, 1.0)
        blended = ((1.0 - eff_m) * base + eff_m * patch).clamp(0.0, 1.0)
        out[i, y0:y1, x0:x1, :3] = blended[0].to(device=out.device, dtype=out.dtype)
    return out


def _detect_scene_cuts(images):
    """复用 detection.detect_scene_cuts，确保检测与渲染使用完全一致的剪辑点。"""
    return detection.detect_scene_cuts(images)


def _extract_active_segments(mask_thw, shots, max_gap=6):
    """在每个单镜头内，仅提取掩码非空的连续有效帧段 [(seg_s, seg_e, fade_in, fade_out), ...]。"""
    has_fg = (mask_thw > 0.1).any(dim=(1, 2)).cpu().numpy()
    segs = []
    for s, e in shots:
        valid = [t for t in range(s, e) if has_fg[t]]
        if not valid:
            continue
        shot_segs = []
        cur_s = valid[0]
        cur_e = valid[0] + 1
        for t in valid[1:]:
            if t - (cur_e - 1) <= max_gap:
                cur_e = t + 1
            else:
                shot_segs.append([cur_s, cur_e])
                cur_s = t
                cur_e = t + 1
        shot_segs.append([cur_s, cur_e])
        if shot_segs[0][0] - s <= 2:
            shot_segs[0][0] = s
        if e - shot_segs[-1][1] <= 2:
            shot_segs[-1][1] = e
        for ss, se in shot_segs:
            segs.append((ss, se, ss > s, se < e))
    return segs


def _fill_short_mask_gaps(seg_mask):
    """单镜头连续段内，若个别帧短暂漏检导致掩码全空，用最近有效帧补齐。"""
    n = int(seg_mask.shape[0])
    has_fg = (seg_mask > 0.1).any(dim=(1, 2)).cpu().numpy()
    if has_fg.all() or not has_fg.any():
        return seg_mask
    out = seg_mask.clone()
    valid_idx = np.nonzero(has_fg)[0]
    for i in range(n):
        if not has_fg[i]:
            nearest = int(valid_idx[np.argmin(np.abs(valid_idx - i))])
            out[i] = seg_mask[nearest]
    return out


def _send_layout(node_id, target_faces, float_boxes, T, seg_sec):
    """把原片脸框映射到采样裁剪画布；前端逐脸播放每步解码的动画。"""
    if not node_id:
        return
    layout = []
    n_boxes = len(float_boxes)
    for face in target_faces:
        regions = []
        for t, b in enumerate(face.get("boxes", [])[:min(T, n_boxes)]):
            if b is None:
                regions.append(None)
                continue
            crop = float_boxes[t]
            cw = max(1.0, float(crop["width"]))
            ch = max(1.0, float(crop["height"]))
            regions.append([(b[0] - crop["x"]) / cw,
                            (b[1] - crop["y"]) / ch,
                            (b[2] - crop["x"]) / cw,
                            (b[3] - crop["y"]) / ch])
        layout.append({"index": int(face["index"]), "regions": regions})
    preview._send(node_id, {"kind": "layout", "faces": layout,
                            "duration": float(seg_sec or T / 24.0)})


def _slice_faces(faces, s, e):
    out = []
    for f in faces:
        nf = dict(f)
        boxes = f.get("boxes") or []
        nf["boxes"] = boxes[s:e]
        out.append(nf)
    return out


def _mask_face_stats(seg_mask):
    """测量当前单镜头片段内人脸边界框的统计指标，同时记录逐帧高度。"""
    m = (seg_mask > 0.1).cpu().numpy()
    n = int(m.shape[0])
    bws, bhs, x0s, y0s, x1s, y1s = [], [], [], [], [], []
    per_frame_h = np.zeros(n, dtype=np.float64)
    for t in range(n):
        ys, xs = np.nonzero(m[t])
        if len(xs) == 0:
            continue
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        x0s.append(x0); x1s.append(x1)
        y0s.append(y0); y1s.append(y1)
        bw = max(1.0, float(x1 - x0 + 1))
        bh = max(1.0, float(y1 - y0 + 1))
        bws.append(bw)
        bhs.append(bh)
        per_frame_h[t] = bh
    if not bws:
        return {"count": 0, "face_side": 64.0, "med_w": 64.0, "med_h": 64.0,
                "bw_lo": 64.0, "bw_hi": 64.0, "bh_lo": 64.0, "bh_hi": 64.0,
                "union_w": 64.0, "union_h": 64.0, "per_frame_h": per_frame_h}
    med_w, med_h = float(np.median(bws)), float(np.median(bhs))
    return {
        "count": len(bws),
        "face_side": min(med_w, med_h),
        "med_w": med_w,
        "med_h": med_h,
        "bw_lo": float(np.percentile(bws, 5)),
        "bw_hi": float(np.percentile(bws, 95)),
        "bh_lo": float(np.percentile(bhs, 5)),
        "bh_hi": float(np.percentile(bhs, 95)),
        "union_w": float(max(x1s) - min(x0s) + 1),
        "union_h": float(max(y1s) - min(y0s) + 1),
        "per_frame_h": per_frame_h,
    }


def _choose_auto_crop_mode(stats, min_ctx_side=0):
    if stats["count"] < 2:
        return "combined"
    bw_lo, bw_hi = stats["bw_lo"], stats["bw_hi"]
    bh_lo, bh_hi = stats["bh_lo"], stats["bh_hi"]
    size_ratio = max(bw_hi / max(1.0, bw_lo), bh_hi / max(1.0, bh_lo))
    abs_delta = max(bw_hi - bw_lo, bh_hi - bh_lo)
    if size_ratio >= 1.35 and abs_delta >= 24.0:
        return "zoomed"
    ref_w = max(bw_hi, float(min_ctx_side))
    ref_h = max(bh_hi, float(min_ctx_side))
    union_ratio = max(stats["union_w"] / max(1.0, ref_w),
                      stats["union_h"] / max(1.0, ref_h))
    if union_ratio <= 1.35:
        return "combined"
    return "tracked"


def _compute_frame_weights(n, per_frame_h, fade_in, fade_out, clear_face_px):
    """构造逐帧融合权重：
    - 镜头中途追踪断开端做 3 帧平滑淡入/淡出；
    - 随镜头推近人脸超过清晰近景阈值时，平滑衰减融合权重防止把清晰特写修变脸。
    """
    w = np.ones(n, dtype=np.float32)
    fade = min(3, n // 3)
    if fade >= 2:
        ramp = np.linspace(0.25, 1.0, fade, dtype=np.float32)
        if fade_in:
            w[:fade] *= ramp
        if fade_out:
            w[-fade:] *= ramp[::-1]
    if clear_face_px and float(clear_face_px) > 0.0 and len(per_frame_h) == n:
        hi = float(clear_face_px)
        lo = hi * 0.80
        # 仅在有效帧上平滑，避免 0 值干扰
        fh = _gaussian_1d(per_frame_h, 9)
        size_fade = np.clip((hi - fh) / max(1.0, hi - lo), 0.15, 1.0).astype(np.float32)
        # 若整段人脸都很大（用户手动强行勾选修复），保留最低 0.15~1.0 不直接归零
        w *= size_fade
    return w


def _encode_crop_to_latent(crop_frames, crop_masks, vae):
    """将裁剪序列编码为 H3 视频潜空间 + 同步几何的 latent 重绘掩码（返回 CPU tensor）。"""
    seq = crop_frames
    n_src = int(seq.shape[0])
    try:
        from comfy_extras.nodes_minimax_h3 import align_frame_count, temporal_shape
        fc = int(align_frame_count(max(5, n_src)))
        if fc > n_src:
            seq = torch.cat([seq, seq[-1:].expand(fc - n_src, -1, -1, -1)], dim=0)
        _fc, _exp_t, a_len = temporal_shape(fc)
    except ImportError:
        _exp_t = None
        a_len = max(1, int(round(n_src * 40.0 / 25.0)))

    n_seq = int(seq.shape[0])
    latent = vae.encode(seq[..., :3])
    if latent.ndim == 4:
        latent = latent.unsqueeze(0).movedim(1, 2)
    latent = latent.detach().to(device="cpu", dtype=torch.float32)
    if _exp_t is not None and int(latent.shape[2]) != int(_exp_t):
        lt = int(latent.shape[2])
        if lt > _exp_t:
            latent = latent[..., :_exp_t, :, :]
        else:
            pad = latent[..., :1, :, :].expand(-1, -1, _exp_t - lt, -1, -1)
            latent = torch.cat([latent, pad], dim=2)

    dm = crop_masks
    if int(dm.shape[0]) < n_seq:
        dm = torch.cat([dm, dm[-1:].expand(n_seq - int(dm.shape[0]), -1, -1)], dim=0)
    dm_lat = mask_to_latent(dm, vae)
    T_lat = int(latent.shape[2])
    lh, lw = int(latent.shape[-2]), int(latent.shape[-1])
    if (int(dm_lat.shape[-2]), int(dm_lat.shape[-1])) != (lh, lw):
        dm_lat = F.interpolate(dm_lat[:, None], size=(lh, lw),
                               mode="nearest-exact")[:, 0]
    L = int(dm_lat.shape[0])
    if L > T_lat:
        dm_lat = dm_lat[:T_lat]
    elif L < T_lat:
        pad = dm_lat[-1:].expand(T_lat - L, -1, -1)
        dm_lat = torch.cat([dm_lat, pad], dim=0)
    return latent, dm_lat.detach().to(device="cpu", dtype=torch.float32), int(a_len)


def _sample_encoded_latent(video_latent_cpu, dm_lat_cpu, a_len, model, positive,
                           steps, denoise, seed=0):
    """阶段 2 单作业 H3 局部重绘采样，返回采样后的视频潜空间（CPU float32）。"""
    import comfy.model_management as mg
    import comfy.nested_tensor as nt

    device = mg.get_torch_device()
    latent = video_latent_cpu.to(device=device, dtype=torch.float32)
    dummy_audio = torch.zeros(1, 32, 2, int(a_len), device=device, dtype=torch.float32)
    latent_av = nt.NestedTensor((latent, dummy_audio))

    dm_video = dm_lat_cpu[None, None].to(device=device, dtype=torch.float32)
    dm_audio = torch.zeros_like(dummy_audio)
    dm_nested = nt.NestedTensor((dm_video, dm_audio))

    res = inpaint.sample_inpaint(
        model, positive, {"samples": latent_av}, dm_nested,
        steps=steps, denoise=denoise, seed=int(seed or 0))
    res_samples = res["samples"]
    if getattr(res_samples, "is_nested", False):
        res_video = list(res_samples.unbind())[0]
    else:
        res_video = res_samples
    return res_video.detach().to(device="cpu", dtype=torch.float32)


def _decode_sampled_latent(video_latent_cpu, vae, expected_t, ch, cw):
    """阶段 3 单作业 VAE 解码与尺寸/帧数护栏。"""
    import comfy.model_management as mg
    pixels = vae.decode(video_latent_cpu.to(mg.get_torch_device()))
    if pixels.ndim == 5:
        if pixels.shape[-1] not in (1, 3):
            pixels = pixels.movedim(1, -1)
        pixels = pixels[0]
    pixels = pixels.clamp(0.0, 1.0).float()
    if pixels.ndim == 4 and (int(pixels.shape[1]), int(pixels.shape[2])) != (int(ch), int(cw)):
        pixels = F.interpolate(
            pixels.permute(0, 3, 1, 2), size=(int(ch), int(cw)),
            mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
    n_out = int(pixels.shape[0])
    if n_out < int(expected_t):
        raise ValueError("解码仅 %d 帧，少于输入 %d 帧，拒绝错帧贴回" % (n_out, int(expected_t)))
    return pixels[:int(expected_t)].detach().cpu()


def _collect_jobs(images, faces, full_mask, shots, redraw_scope):
    """整理待修复的 (人 × 单镜头连续有效段) 作业列表。"""
    H, W = int(images.shape[1]), int(images.shape[2])
    use_per_face = (
        str(redraw_scope or "per_face") == "per_face"
        and len(faces) > 1
        and all(f.get("mask_low") is not None for f in faces)
    )
    targets = []
    if use_per_face:
        for idx, face in enumerate(faces):
            fmask_low = face["mask_low"]
            fmask = F.interpolate(
                fmask_low.float()[:, None], size=(H, W),
                mode="bilinear", align_corners=False)[:, 0]
            targets.append(("人#%d/%d·" % (idx + 1, len(faces)), [face], fmask))
    else:
        targets.append(("", faces, full_mask))

    jobs = []
    for tag_prefix, t_faces, t_mask in targets:
        segs = _extract_active_segments(t_mask, shots)
        for k, (s, e, fade_in, fade_out) in enumerate(segs):
            seg_tag = "%s段%d/%d[%d-%d]" % (tag_prefix, k + 1, len(segs), s, e - 1)
            jobs.append({
                "tag": seg_tag,
                "s": int(s),
                "e": int(e),
                "fade_in": bool(fade_in),
                "fade_out": bool(fade_out),
                "faces": _slice_faces(t_faces, s, e),
                "mask": t_mask[s:e],
            })
    return jobs, use_per_face


def execute(images, faces, model, positive, vae,
            crop_mode="zoomed", crop_scale=1.4, megapixels=0.5,
            steps=4, denoise=0.3, feather=8, log=None,
            node_id=None, seg_sec=0.0, crop_padding=None, crop_long_edge=None,
            frame_masks=None, redraw_scope="per_face", shots=None,
            clear_face_px=DEFAULT_CLEAR_FACE_PX):
    """三阶段批处理主入口：
    阶段 1：全作业规划 + 亚像素仿射裁剪 + VAE 加速编码落盘；
    阶段 2：统一 H3 DiT 采样 + AIMDO 显存清理（VAE/DiT 只切换 1 次）；
    阶段 3：统一 VAE 解码 + GPU 亚像素逆仿射贴回。
    """
    import comfy.model_management as mm
    interrupt = mm.throw_exception_if_processing_interrupted

    T, H, W = int(images.shape[0]), int(images.shape[1]), int(images.shape[2])
    fps = float(T) / float(seg_sec) if seg_sec and seg_sec > 0 else 24.0
    info = {"log": log if log is not None else []}
    log = info["log"]

    preview.stage(node_id, "检测切镜并规划裁剪框")
    if frame_masks is None or tuple(frame_masks.shape) != (T, H, W):
        raise ValueError("缺少与原片逐帧对齐的 SAM3 分割遮罩")
    mask = frame_masks.to(device="cpu", dtype=torch.float32)

    shots = shots if shots else _detect_scene_cuts(images)
    if len(shots) > 1:
        log.append("检测到 %d 个镜头切段：%s（按单镜头隔离精修）"
                   % (len(shots), " / ".join("%d-%d" % (s, e - 1) for s, e in shots)))
    if crop_padding is not None and crop_padding >= 0:
        log.append("裁剪外扩 %d px/边" % crop_padding)

    jobs, use_per_face = _collect_jobs(images, faces, mask, shots, redraw_scope)
    if use_per_face:
        log.append("按「逐人单独修」拆分为 %d 个三阶段作业（共 %d 人）" % (len(jobs), len(faces)))
    if not jobs:
        info["plan_report"] = ""
        return images, info

    all_reports = []
    out = images.clone()

    with tempfile.TemporaryDirectory(prefix="bz_facefix_") as work_dir:
        # ═══════════════════════════════════════════════════════════════
        # 阶段 1：集中规划 + 亚像素裁剪 + VAE 无损加速编码落盘
        # ═══════════════════════════════════════════════════════════════
        encoder = vae_accel.EncoderSession(
            vae, batch=2, trim=True, reuse=True, interrupt=interrupt)
        prepared = []
        t_p1 = time.perf_counter()
        try:
            for j_idx, job in enumerate(jobs):
                interrupt()
                tag = job["tag"]
                s, e = job["s"], job["e"]
                sub_img = images[s:e]
                seg_mask = _fill_short_mask_gaps(job["mask"])
                stats = _mask_face_stats(seg_mask)
                face_side = stats["face_side"]
                prefix = (tag + " ") if tag else ""

                min_ctx = min(min(H, W), max(128, min(H, W) // 3))
                eff_padding = crop_padding
                auto_pad = 0
                if (crop_padding is None or int(crop_padding) < 0) and face_side < min_ctx:
                    auto_pad = max(0, int((min_ctx - face_side) // 2))
                    if auto_pad > 0:
                        eff_padding = auto_pad
                        log.append("%s远景小脸 %.0fpx → 自动上下文外扩 %dpx（锚定视野 ≥%dpx）"
                                   % (prefix, face_side, auto_pad, min_ctx))

                eff_denoise = float(denoise)
                if face_side < 48.0:
                    dn_scale = 0.72 + 0.28 * max(0.0, (face_side - 16.0) / 32.0)
                    eff_denoise = round(min(eff_denoise, max(0.18, eff_denoise * dn_scale)), 3)
                    if eff_denoise < float(denoise) - 1e-3:
                        log.append("%s远景小脸防抖保护：降噪 %.2f → %.2f"
                                   % (prefix, float(denoise), eff_denoise))

                eff_mode = _choose_auto_crop_mode(stats, min_ctx if auto_pad > 0 else 0) \
                    if str(crop_mode or "auto") == "auto" else str(crop_mode)
                if str(crop_mode or "auto") == "auto":
                    mode_zh = {"combined": "静止大框", "tracked": "恒尺寸跟随",
                               "zoomed": "变焦跟随"}.get(eff_mode, eff_mode)
                    log.append("%s智能模式 → %s" % (prefix, mode_zh))

                preview.stage(node_id, "阶段1/3 编码 %d/%d（%s）" % (j_idx + 1, len(jobs), tag))
                crop_frames_plan, _, boxes, plan_report = plan_and_crop(
                    sub_img, seg_mask, eff_mode, crop_scale, 0.0, 32,
                    megapixels, "auto", crop_padding=eff_padding, long_edge=crop_long_edge)
                ch, cw = int(crop_frames_plan.shape[1]), int(crop_frames_plan.shape[2])
                del crop_frames_plan

                # 动态框亚像素高斯平滑（整段联合平滑，保证跨 362 帧窗口接缝处框轨迹连续无跳变）
                float_boxes = _smooth_boxes_float(boxes, W, H)
                f_weights = _compute_frame_weights(
                    e - s, stats["per_frame_h"], job["fade_in"], job["fade_out"], clear_face_px)

                windows = _plan_progressive_windows(s, e)
                chain_id = "job_%d" % j_idx
                if len(windows) > 1:
                    log.append("%s超长镜头 %d 帧 → 自动拆为 %d 个渐进接力窗口（重叠 %d 帧）"
                               % (prefix, e - s, len(windows), HANDOFF_CONTEXT_FRAMES))

                for win in windows:
                    interrupt()
                    ws, we = win["ws"], win["we"]
                    ls, le = ws - s, we - s
                    win_tag = tag if win["win_total"] == 1 else "%s·窗%d/%d" % (
                        tag, win["win_idx"] + 1, win["win_total"])
                    w_boxes = float_boxes[ls:le]
                    w_crops, w_cmasks = _affine_crop_sequence(
                        images[ws:we], seg_mask[ls:le], w_boxes, ch, cw)

                    with encoder.patch():
                        v_lat, dm_lat, a_len = _encode_crop_to_latent(w_crops, w_cmasks, vae)
                    if win["win_idx"] == 0:
                        _save_debug(w_crops[0], "crop_in_first_%d.png" % j_idx)
                    del w_crops

                    lat_path = os.path.join(work_dir, "lat_%04d_%02d.pt" % (j_idx, win["win_idx"]))
                    torch.save({"video": v_lat, "dm": dm_lat, "a_len": a_len}, lat_path)
                    del v_lat, dm_lat

                    prepared.append({
                        "job": job,
                        "tag": win_tag,
                        "chain_id": chain_id,
                        "ws": ws,
                        "we": we,
                        "new_s": win["new_s"],
                        "new_e": win["new_e"],
                        "ctx": win["ctx"],
                        "has_next": (win["win_idx"] + 1) < win["win_total"],
                        "lat_path": lat_path,
                        "float_boxes": w_boxes,
                        "crop_masks": w_cmasks,
                        "ch": ch,
                        "cw": cw,
                        "eff_denoise": eff_denoise,
                        "frame_weights": f_weights[ls:le],
                    })
                all_reports.append("[%s] %s" % (tag, plan_report))
        finally:
            vae_stat = encoder.summary()
            encoder.finish()
        if vae_stat:
            log.append(vae_stat)
        log.append("阶段 1/3（规划+亚像素裁剪+VAE 编码 %d 窗）耗时 %.2f 秒"
                   % (len(prepared), time.perf_counter() - t_p1))

        # ═══════════════════════════════════════════════════════════════
        # 阶段 2：统一 H3 DiT 采样 + 渐进潜空间接力 + AIMDO 显存清理
        # ═══════════════════════════════════════════════════════════════
        t_p2 = time.perf_counter()
        sample_model = model
        if node_id:
            try:
                from ..nodes.banzhang_mmh3_preview import apply_h3_preview_override
                sample_model = apply_h3_preview_override(
                    model, str(node_id),
                    max_resolution=PREVIEW_STEP_RES, jpeg_quality=60,
                    suppress_default_preview=False,
                    preview_frames=PREVIEW_STEP_FRAMES, lite_animation=True,
                    segment_seconds=seg_sec)
                log.append("逐步动画预览已装（H3 TAE %d 格/步，长边 %d）"
                           % (PREVIEW_STEP_FRAMES, PREVIEW_STEP_RES))
            except Exception as exc:
                log.append("逐步动画预览未挂上（不影响出片）：%s" % str(exc)[:80])

        handoff_tail = {}
        keep_lat = _h3_video_latent_frames(HANDOFF_CONTEXT_FRAMES)
        for p_idx, item in enumerate(prepared):
            interrupt()
            job = item["job"]
            tag = item["tag"]
            ws, we = item["ws"], item["we"]
            ls, le = ws - job["s"], we - job["s"]
            sub_sec = float(we - ws) / float(fps or 24.0)
            _send_layout(node_id, _slice_faces(job["faces"], ls, le), item["float_boxes"], we - ws, sub_sec)
            preview.stage(node_id, "阶段2/3 采样 %d/%d（%s）" % (p_idx + 1, len(prepared), tag))

            blob = torch.load(item["lat_path"], map_location="cpu", weights_only=True)
            v_lat, dm_lat, a_len = blob["video"], blob["dm"], blob["a_len"]
            del blob

            ctx = int(item["ctx"])
            chain_id = item["chain_id"]
            if ctx > 0 and chain_id in handoff_tail:
                prev_tail = handoff_tail[chain_id]
                carry = min(_h3_video_latent_frames(ctx), int(prev_tail.shape[2]), int(v_lat.shape[2]))
                if carry > 0:
                    v_lat = v_lat.clone()
                    v_lat[:, :, :carry, :, :] = prev_tail[:, :, -carry:, :, :].to(v_lat.dtype)
                    dm_lat = dm_lat.clone()
                    dm_lat[:carry, :, :] = 0.0
                    log.append("%s 渐进接力：注入前窗尾部 %d 潜空间帧并锁死重绘掩码" % (tag, carry))

            sampled_v = _sample_encoded_latent(
                v_lat, dm_lat, a_len,
                sample_model, positive, steps, item["eff_denoise"], seed=0)
            del v_lat, dm_lat

            if item["has_next"]:
                handoff_tail[chain_id] = sampled_v[:, :, -keep_lat:, :, :].detach().cpu().clone()
            else:
                handoff_tail.pop(chain_id, None)

            torch.save(sampled_v, item["lat_path"])
            del sampled_v
            vae_accel.cleanup_aimdo()

        handoff_tail.clear()
        log.append("阶段 2/3（统一 H3 采样 %d 窗）耗时 %.2f 秒"
                   % (len(prepared), time.perf_counter() - t_p2))

        # ═══════════════════════════════════════════════════════════════
        # 阶段 3：统一 VAE 解码 + GPU 亚像素局部 ROI 逆仿射贴回（仅写新帧）
        # ═══════════════════════════════════════════════════════════════
        t_p3 = time.perf_counter()
        for p_idx, item in enumerate(prepared):
            interrupt()
            tag = item["tag"]
            ws, we = item["ws"], item["we"]
            new_s, new_e = item["new_s"], item["new_e"]
            offset = new_s - ws
            preview.stage(node_id, "阶段3/3 解码贴回 %d/%d（%s）" % (p_idx + 1, len(prepared), tag))

            sampled_v = torch.load(item["lat_path"], map_location="cpu", weights_only=True)
            try:
                os.remove(item["lat_path"])
            except OSError:
                pass
            decoded = _decode_sampled_latent(sampled_v, vae, we - ws, item["ch"], item["cw"])
            del sampled_v
            if offset == 0:
                _save_debug(decoded[0], "crop_out_first_%d.png" % p_idx)

            fixed_seg = _affine_uncrop_blend(
                out[new_s:new_e], decoded[offset:], item["crop_masks"][offset:],
                item["float_boxes"][offset:],
                feather_src_px=feather, colour_match=0.85,
                frame_weights=item["frame_weights"][offset:])
            out[new_s:new_e] = fixed_seg.to(out)
            del decoded
            log.append("%s 亚像素逆贴回 %dx%d 完成（帧 %d-%d，羽化 %dpx）"
                       % (tag, item["cw"], item["ch"], new_s, new_e - 1, int(feather)))

        log.append("阶段 3/3（统一 VAE 解码+亚像素贴回 %d 窗）耗时 %.2f 秒"
                   % (len(prepared), time.perf_counter() - t_p3))

    info["plan_report"] = "\n".join(all_reports)
    return out, info
