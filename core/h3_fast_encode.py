"""H3 参考编码与动态抽帧共用加速库（零外部依赖，100% 开源兼容）。

提供两项通用加速能力，供「H3 导演台」与「🎭 H3 多角色替换」共用：
1. TAEH3 极速参考编码：自动发现 models/vae_approx 或 models/vae 中带编码器的
   taeh3.safetensors（24ch, patch_size=2），通过 ComfyUI 原生 comfy.sd.VAE 构建，
   缺失或仅含解码器时平滑回退原 Video VAE，绝不中断生成。
2. 参考视频动态关键帧压缩：基于降采样帧间 L1 运动差分（混入 20% 均匀保底权重），
   静止段少留帧、快动作段多留帧，强制保留首尾帧并严格对齐 H3 的 17n+5 帧格。
   注意：仅用于不要求逐帧时间对齐的「参考视频」，绝不可用于逐帧引导视频（guide）。
"""

import os
import torch
import torch.nn.functional as F


_TAEH3_CACHE = {}   # key: (path, mtime) -> comfy.sd.VAE
_TAEH3_WARNED = set()

# 动态关键帧压缩档位 → 保留比例（仅作用于参考视频，严格对齐 17n+5）
REF_DYN_COMPRESS_RATIOS = {
    "off": 1.0,
    "关闭": 1.0,
    "light": 0.70,
    "轻度(省30%)": 0.70,
    "balanced": 0.55,
    "均衡(省45%)": 0.55,
    "strong": 0.40,
    "激进(省60%)": 0.40,
}


def align_h3_frames(n, min_frames=5):
    """向下对齐到 MiniMax H3 合法帧格 17k+5（至少 min_frames）。"""
    n = int(n)
    if n < min_frames:
        return n
    k = max(0, (n - 5) // 17)
    aligned = 17 * k + 5
    return max(min_frames, aligned)


def compress_ref_video_frames(frames, mode="off", min_frames=5):
    """按帧间运动差分动态压缩参考视频帧数，返回 (新帧张量, 原始帧数, 压缩后帧数)。

    - frames: [N, H, W, C] float 张量（0..1），支持 CPU 或 GPU。
    - mode: off / light / balanced / strong（或对应中文标签）。
    - 静止段少采样、动作段密采样，强制保留首帧 0 与末帧 N-1，输出帧数严格满足 17k+5。
    """
    if frames is None or not isinstance(frames, torch.Tensor) or frames.ndim != 4:
        return frames, 0, 0
    n = int(frames.shape[0])
    ratio = REF_DYN_COMPRESS_RATIOS.get(str(mode or "off").strip(), 1.0)
    if ratio >= 0.999 or n <= min_frames:
        return frames, n, n

    target = align_h3_frames(max(min_frames, int(round(n * ratio))), min_frames=min_frames)
    if target >= n or target < min_frames:
        return frames, n, n

    with torch.no_grad():
        # 降采样到 64×64 计算帧间 L1 运动能量，耗时 < 2ms 且不占显存
        small = frames.detach().float().permute(0, 3, 1, 2)  # [N, C, H, W]
        small = F.interpolate(small, size=(64, 64), mode="area")
        diff = (small[1:] - small[:-1]).abs().mean(dim=(1, 2, 3))  # [N-1]
        mean_d = float(diff.mean().item())
        if mean_d > 1e-6:
            norm_d = diff / mean_d
        else:
            norm_d = torch.ones_like(diff)
        # 80% 运动能量 + 20% 均匀时间保底，防止全静止或极慢镜头把所有帧挤在同一处
        weights = 0.8 * norm_d + 0.2
        cdf = torch.zeros(n, dtype=torch.float64, device=weights.device)
        cdf[1:] = torch.cumsum(weights.double(), dim=0)
        total = float(cdf[-1].item())
        if total <= 0.0:
            idx = torch.linspace(0, n - 1, target).round().long()
        else:
            cdf = cdf / total
            qs = torch.linspace(0.0, 1.0, target, dtype=torch.float64, device=weights.device)
            raw_idx = torch.searchsorted(cdf, qs).clamp(0, n - 1).tolist()
            raw_idx[0] = 0
            raw_idx[-1] = n - 1
            # 保证严格递增无重复：向前推挤冲突点，再从末尾回拉越界点
            for i in range(1, target):
                if raw_idx[i] <= raw_idx[i - 1]:
                    raw_idx[i] = raw_idx[i - 1] + 1
            if raw_idx[-1] >= n:
                raw_idx[-1] = n - 1
                for i in range(target - 2, -1, -1):
                    if raw_idx[i] >= raw_idx[i + 1]:
                        raw_idx[i] = raw_idx[i + 1] - 1
            idx = torch.tensor(raw_idx, dtype=torch.long, device=frames.device)

    return frames.index_select(0, idx), n, target


def _find_taeh3_encoder_path():
    """在 models/vae_approx 和 models/vae 中按张量结构查找带编码器的 H3 TAE 文件。

    不强制锁死文件名（方便用户重命名为中文/带 H3 前缀的名字）：
    先按文件名相关度排序，再用 safe_open 仅读头部元数据确认 24ch + patch_size=2 + 含 encoder。
    """
    try:
        import folder_paths
    except Exception:
        return None
    candidates = []
    for folder in ("vae_approx", "vae"):
        try:
            names = folder_paths.get_filename_list(folder) or []
        except Exception:
            names = []
        for nm in names:
            low = nm.lower()
            if not low.endswith(".safetensors"):
                continue
            path = folder_paths.get_full_path(folder, nm)
            if not path or not os.path.isfile(path):
                continue
            # 跳过明显不是小型 TAE 的大文件（完整 Video VAE 约 2.6GB~5GB，TAEH3 仅 ~23MB）
            try:
                if os.path.getsize(path) > 200 * 1024 * 1024:
                    continue
            except OSError:
                continue
            if "taeh3" in low and "decoder" not in low:
                prio = 0
            elif "h3" in low:
                prio = 1
            else:
                prio = 2
            candidates.append((prio, path))
    candidates.sort(key=lambda x: (x[0], x[1]))
    for _, path in candidates:
        try:
            from safetensors import safe_open
            with safe_open(path, framework="pt", device="cpu") as f:
                keys = set(f.keys())
                if "encoder.0.weight" in keys and "decoder.22.bias" in keys and "decoder.1.weight" in keys:
                    if (f.get_tensor("decoder.22.bias").shape[0] == 12
                            and f.get_tensor("decoder.1.weight").shape[1] == 24):
                        return path
        except Exception:
            continue
    return None


def get_taeh3_vae(log=None):
    """获取缓存的 TAEH3 原生 ComfyUI VAE 实例（24ch, 含编码器）；不可用返回 None。"""
    path = _find_taeh3_encoder_path()
    if not path:
        if "missing" not in _TAEH3_WARNED:
            _TAEH3_WARNED.add("missing")
            msg = ("未找到带编码器的 taeh3.safetensors（models/vae_approx/），已自动回退使用原 Video VAE；"
                   "如需 TAEH3 极速编码请下载 madebyollin/taehv 的 taeh3.safetensors 放入 models/vae_approx/。")
            if log:
                log("【TAEH3 加速】" + msg)
            else:
                print("[H3 快速编码] " + msg)
        return None

    try:
        mtime = os.path.getmtime(path)
    except OSError:
        mtime = 0.0
    key = (path, mtime)
    hit = _TAEH3_CACHE.get(key)
    if hit is not None:
        return hit

    try:
        import comfy.sd
        import comfy.utils
        sd = comfy.utils.load_torch_file(path, safe_load=True)
        vae_obj = comfy.sd.VAE(sd=sd)
        _TAEH3_CACHE.clear()
        _TAEH3_CACHE[key] = vae_obj
        msg = "已加载 TAEH3 极速参考编码器：%s" % os.path.basename(path)
        if log:
            log("【TAEH3 加速】" + msg)
        else:
            print("[H3 快速编码] " + msg)
        return vae_obj
    except Exception as e:
        msg = "TAEH3 加载失败，已自动回退原 Video VAE（%s: %s）" % (type(e).__name__, e)
        if log:
            log("【TAEH3 加速】" + msg)
        else:
            print("[H3 快速编码] " + msg)
        return None


def pick_ref_vae(fallback_vae, encode_mode, is_video=False, log=None):
    """按加速档位为当前参考图或参考视频选择编码器。

    encode_mode 支持：
      - off / 原VAE(默认)：始终用 fallback_vae
      - video / 仅视频与引导(推荐) / TAEH3引导加速：仅视频/引导走 TAEH3，参考图走原 VAE
      - all / 全部参考 / TAEH3全加速：参考图与参考视频全部走 TAEH3
    """
    m = str(encode_mode or "off").strip().lower()
    use_tae = (
        m in ("all", "全部参考", "taeh3全加速")
        or (is_video and m in ("video", "仅视频与引导(推荐)", "taeh3引导加速"))
    )
    if not use_tae:
        return fallback_vae, False
    tae = get_taeh3_vae(log=log)
    if tae is None:
        return fallback_vae, False
    return tae, True
