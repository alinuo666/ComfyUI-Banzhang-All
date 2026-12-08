"""MiniMax-H3 区域参考注意力绑定（零新增节点 / 零新增参数）。

原理（参考 ComfyUI-BFSNodes H3_REFERENCE_BINDING 的 Flash Partition + LSE 合并）：
- 在 H3 PackedLayout 中，参考图 <Picture 1/2/3> 依次位于独立的 "ref_img" 段，
  目标视频位于最后的 "video" 段（按 [T_lat, H_lat//2, W_lat//2] 展平）。
- 对角色 k 的视频区域 query（来自 SAM3 追踪遮罩下采样），将其对第 k 张参考图
  "ref_img" 段的 softmax 权重精确放大 gain 倍（默认 1.25，即 logit += ln(gain)）：
      O_new = (1 - w) * O_all + w * O_ref_k
      w = sigmoid(LSE_ref_k + ln(gain - 1) - LSE_all)
- 由采样器把正向条件里的绑定数据交给模型的普通推理包装器：
  * SLA 稀疏步走 sol_attn_chunked，完全不触发本补丁（保持 85% 加速）；
  * SLA 首段定型步（dense 步）或未开 SLA 时自动生效，压制长视频/快动作下的红法线渗漏。
"""

from __future__ import annotations

import logging
import math

import torch
import torch.nn.functional as F

log = logging.getLogger("BanZhangH3RefBinding")

DEFAULT_REF_GAIN = 1.50
DEFAULT_CROSS_SUPPRESS = 0.85  # 多角色时压制非本角色参考图 85% 注意力权重，阻断跨角色串色/串道具
CONDITION_KEY = "banzhang_h3_regional_reference"
_LSE_BACKEND = None  # 运行期懒探测并缓存：'cudnn' | 'flash' | 'efficient' | 'none'


def _detect_lse_backend(device: torch.device, dtype: torch.dtype) -> str:
    global _LSE_BACKEND
    if _LSE_BACKEND is not None:
        return _LSE_BACKEND
    if device.type != "cuda" or dtype not in (torch.float16, torch.bfloat16):
        return "none"
    q = torch.zeros((1, 1, 16, 64), device=device, dtype=dtype)
    # 实测 RTX 3090 (sm_86) 上 efficient (83ms) 显著快于 cudnn (135ms)，且内存峰值低
    for name in ("efficient", "cudnn", "flash"):
        try:
            _call_lse_backend(name, q, q, q)
            _LSE_BACKEND = name
            log.info("[H3区域参考绑定] 启用 %s LSE 注意力后端", name)
            return name
        except Exception:
            continue
    _LSE_BACKEND = "none"
    log.warning("[H3区域参考绑定] 当前 PyTorch/CUDA 未找到可用的 LSE 注意力内核，自动降级为标准注意力")
    return "none"


def _call_lse_backend(backend_name: str, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    """调用支持返回 log-sum-exp (自然对数) 的 CUDA SDPA 内核。

    返回:
        out: [B, H, S, D]
        lse: [B, H, S] (float32)
    """
    if backend_name == "cudnn":
        res = torch.ops.aten._scaled_dot_product_cudnn_attention(q, k, v, None, True)
        out, lse = res[0], res[1]
        if lse.ndim == 4:
            lse = lse.squeeze(-1)
        return out, lse.float()
    if backend_name == "flash":
        res = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v)
        out, lse = res[0], res[1]
        if lse.ndim == 4:
            lse = lse.squeeze(-1)
        return out, lse.float()
    if backend_name == "efficient":
        res = torch.ops.aten._scaled_dot_product_efficient_attention(q, k, v, None, True)
        out, lse = res[0], res[1]
        if lse.ndim == 4:
            lse = lse.squeeze(-1)
        # efficient attention 会把 lse 的序列维向上对齐到 32 的倍数，必须裁回真实 S_q
        if lse.shape[-1] != q.shape[2]:
            lse = lse[..., :q.shape[2]]
        return out, lse.float()
    raise RuntimeError(f"Unsupported LSE backend: {backend_name}")


def build_binding_spec(slot_masks: dict, active_subjects: list[int], latent: dict,
                       gain: float = DEFAULT_REF_GAIN, *, device: torch.device) -> dict | None:
    """将像素级 SAM3 遮罩下采样到 H3 视频 latent 的 2x2 patch 网格。

    active_subjects 按升序对应 encode() 传入 MiniMaxH3ReferenceToVideo 的
    image1 / image2 / image3（即 PackedLayout 中的第 0 / 1 / 2 个 ref_img 段）。
    """
    if not slot_masks or not active_subjects or gain <= 1.0:
        return None
    samples = latent.get("samples") if isinstance(latent, dict) else None
    if samples is None:
        return None
    try:
        video_lat = samples.unbind()[0] if getattr(samples, "is_nested", False) else samples
    except Exception:
        return None
    if video_lat.ndim != 5:
        return None

    _, _, t_lat, h_lat, w_lat = video_lat.shape
    ph, pw = h_lat // 2, w_lat // 2
    if t_lat <= 0 or ph <= 0 or pw <= 0:
        return None
    video_len = int(t_lat * ph * pw)

    entries = []
    for ref_idx, slot in enumerate(sorted(active_subjects)):
        mask_np = slot_masks.get(slot)
        if mask_np is None:
            continue
        m = torch.as_tensor(mask_np).to(device=device)
        if m.ndim != 3:
            continue
        # [1, 1, N_px, H_px, W_px] -> [1, 1, T_lat, H_lat//2, W_lat//2]
        m_5d = (m > 0.5).float().unsqueeze(0).unsqueeze(0)
        ds = F.interpolate(m_5d, size=(t_lat, ph, pw), mode="trilinear", align_corners=False)
        flat = ds.reshape(-1) > 0.35
        idx = torch.nonzero(flat, as_tuple=False).squeeze(-1)
        if idx.numel() > 0:
            entries.append((ref_idx, idx))

    if not entries:
        return None
    return {
        "entries": entries,
        "video_len": video_len,
        "gain": float(gain),
    }


def _apply_regional_heads(qh: torch.Tensor, kh: torch.Tensor, vh: torch.Tensor,
                          ref_segs: list[tuple[int, int]],
                          q_indices: list[tuple[int, torch.Tensor]],
                          log_alpha: float, backend_name: str,
                          cross_suppress: float = DEFAULT_CROSS_SUPPRESS) -> torch.Tensor:
    """对一组注意力头 [B, h_chunk, S, D] 原地执行 Flash Partition + LSE 双向区域参考隔离。

    在角色 k 的像素区域内：
    1. 将对本角色参考图 <Picture k> 的注意力权重放大 gain 倍（压制法线底色渗漏）；
    2. 多角色场景下（len(ref_segs) > 1），用精确 LSE 扣减压制其他角色参考图 85% 权重（阻断互串）。
    """
    out, lse = _call_lse_backend(backend_name, qh, kh, vh)
    multi = len(q_indices) > 1
    do_suppress = cross_suppress > 0.0 and len(ref_segs) > 1
    for ref_idx, q_idx in q_indices:
        a, b = ref_segs[ref_idx]
        q_sub = qh.index_select(2, q_idx).contiguous()
        cur_out = out.index_select(2, q_idx)
        cur_lse = lse.index_select(2, q_idx)

        # 1) 增强本角色参考图注意力
        k_ref = kh[:, :, a:b, :].contiguous()
        v_ref = vh[:, :, a:b, :].contiguous()
        out_k, lse_k = _call_lse_backend(backend_name, q_sub, k_ref, v_ref)
        del k_ref, v_ref

        log_inc = lse_k + log_alpha
        w = torch.sigmoid(log_inc - cur_lse).unsqueeze(-1).to(cur_out.dtype)
        cur_out = cur_out * (1.0 - w) + out_k * w
        cur_lse = torch.logaddexp(cur_lse, log_inc)
        del out_k, lse_k, log_inc, w

        # 2) 多角色双向隔离：精确扣减非本角色参考图分支的 softmax 贡献
        if do_suppress:
            for other_idx, (oa, ob) in enumerate(ref_segs):
                if other_idx == ref_idx or ob <= oa:
                    continue
                k_oth = kh[:, :, oa:ob, :].contiguous()
                v_oth = vh[:, :, oa:ob, :].contiguous()
                out_o, lse_o = _call_lse_backend(backend_name, q_sub, k_oth, v_oth)
                del k_oth, v_oth

                # p = beta * Z_other / Z_cur；float32 扣减避免半精度消减误差
                p = (float(cross_suppress) * torch.exp((lse_o - cur_lse).clamp(max=0.0))).clamp_(0.0, 0.95)
                inv = 1.0 - p
                cur_out = ((cur_out.float() - p.unsqueeze(-1) * out_o.float()) / inv.unsqueeze(-1)).to(cur_out.dtype)
                cur_lse = cur_lse + torch.log(inv)
                del out_o, lse_o, p, inv

        out.index_copy_(2, q_idx, cur_out)
        if multi:
            lse.index_copy_(2, q_idx, cur_lse)
        del q_sub, cur_out, cur_lse
    del lse
    return out


def apply_regional_ref_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                                 ref_segs: list[tuple[int, int]],
                                 q_indices: list[tuple[int, torch.Tensor]],
                                 gain: float, backend_name: str,
                                 head_chunk: int = 8) -> torch.Tensor:
    """用按头分块 + Flash Partition + LSE 精确合并对指定角色区域施加参考图注意力增益。

    按注意力头分块（默认 8 头/组，56 头峰值显存直降 ~85%）且原地更新输出，
    彻底避免 24GB 显卡在长序列 dense 步打穿显存掉入 Windows 共享内存卡死。

    q, k, v: [B, H, S, D] (CUDA fp16/bf16)
    返回: [B, H, S, D]
    """
    B, H, S, D = q.shape
    log_alpha = math.log(float(gain) - 1.0)

    if not q_indices:
        out, _ = _call_lse_backend(backend_name, q, k, v)
        return out

    # 短序列一次性算完，长序列（S >= 8192）按 head_chunk 分头计算，极大压低峰值显存
    step = H if (S < 8192 or head_chunk <= 0 or head_chunk >= H) else int(head_chunk)
    if step >= H:
        return _apply_regional_heads(q, k, v, ref_segs, q_indices, log_alpha, backend_name)

    out_full = torch.empty_like(q)
    for h0 in range(0, H, step):
        h1 = min(H, h0 + step)
        qh = q[:, h0:h1, :, :].contiguous()
        kh = k[:, h0:h1, :, :].contiguous()
        vh = v[:, h0:h1, :, :].contiguous()
        out_full[:, h0:h1, :, :] = _apply_regional_heads(
            qh, kh, vh, ref_segs, q_indices, log_alpha, backend_name
        )
        del qh, kh, vh
    return out_full


def _pick_head_chunk(device: torch.device, H: int, S: int) -> int:
    """按显卡总显存自适应分头大小：8~16G 显卡更激进分头（4头/组），24G+ 用 8 头/组。"""
    if S < 8192:
        return H
    try:
        _, total = torch.cuda.mem_get_info(device)
        total_gb = total / float(1 << 30)
    except Exception:
        total_gb = 16.0
    if total_gb <= 18.0:
        return min(4, H)
    return min(8, H)


def _has_enough_vram(q: torch.Tensor, head_chunk: int) -> bool:
    """前置显存安全闸（参考 sla/patch.py）：8G/16G 小显存若余量不足，主动让路避免掉进共享内存卡死。"""
    try:
        free, _ = torch.cuda.mem_get_info(q.device)
        cached = max(0, torch.cuda.memory_reserved(q.device) - torch.cuda.memory_allocated(q.device))
        avail = free + cached
        B, H, S, D = q.shape
        out_bytes = B * H * S * D * q.element_size()
        # 1 份完整输出 + 1 组 head_chunk 的 QKV/LSE 工作区 + 256MB 安全缓冲
        chunk_bytes = B * min(H, max(1, head_chunk)) * S * D * q.element_size() * 4
        need = int(out_bytes + chunk_bytes + (256 << 20))
        return avail >= need
    except Exception:
        return True


def _make_attention_override(binding_spec: dict):
    entries = binding_spec["entries"]
    video_len = int(binding_spec["video_len"])
    gain = float(binding_spec["gain"])
    index_cache = {}

    def override(func, *args, **kwargs):
        # 仅拦截 MiniMax-H3 主干的无 mask 全序列 dense 注意力；其余一律无损透传
        if len(args) < 4:
            return func(*args, **kwargs)
        q, k, v, heads = args[0], args[1], args[2], args[3]
        if kwargs.get("mask") is not None:
            return func(*args, **kwargs)
        if not kwargs.get("skip_reshape", False):
            return func(*args, **kwargs)
        if not isinstance(q, torch.Tensor) or q.ndim != 4:
            return func(*args, **kwargs)
        if q.device.type != "cuda" or q.dtype not in (torch.float16, torch.bfloat16):
            return func(*args, **kwargs)

        to = kwargs.get("transformer_options") or {}
        layout = to.get("minimax_h3_layout")
        if layout is None:
            return func(*args, **kwargs)

        B, H, S, D = q.shape
        if k.shape[2] != S or v.shape[2] != S or getattr(layout, "seq_len", None) != S:
            return func(*args, **kwargs)

        ref_segs = []
        video_seg = None
        for seg in getattr(layout, "segments", ()) or ():
            if len(seg) != 3:
                continue
            a, b, kind = int(seg[0]), int(seg[1]), seg[2]
            if kind == "ref_img":
                ref_segs.append((a, b))
            elif kind == "video" and video_seg is None:
                video_seg = (a, b)

        if not ref_segs or video_seg is None:
            return func(*args, **kwargs)
        v_start, v_stop = video_seg
        if (v_stop - v_start) != video_len:
            return func(*args, **kwargs)

        backend_name = _detect_lse_backend(q.device, q.dtype)
        if backend_name == "none":
            return func(*args, **kwargs)

        head_chunk = _pick_head_chunk(q.device, H, S)
        if not _has_enough_vram(q, head_chunk):
            return func(*args, **kwargs)

        try:
            index_key = (q.device, v_start, tuple(ref_segs))
            q_indices = index_cache.get(index_key)
            if q_indices is None:
                q_indices = [
                    (ref_idx, local_idx.to(device=q.device) + v_start)
                    for ref_idx, local_idx in entries
                    if ref_idx < len(ref_segs) and ref_segs[ref_idx][1] > ref_segs[ref_idx][0]
                ]
                index_cache[index_key] = q_indices
            out = apply_regional_ref_attention(
                q, k, v, ref_segs, q_indices, gain, backend_name,
                head_chunk=head_chunk,
            )
            if kwargs.get("skip_output_reshape", False):
                return out
            return out.transpose(1, 2).reshape(B, S, H * D)
        except Exception as e:
            if isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e).lower():
                torch.cuda.empty_cache()
            log.warning("[H3区域参考绑定] 执行异常，已回退标准注意力: %s", e)
            return func(*args, **kwargs)

    return override


def attach_to_conditioning(positive, slot_masks: dict, active_subjects: list[int],
                           latent: dict, gain: float = DEFAULT_REF_GAIN):
    """只保存小型 GPU 索引，条件 Hook 会让 ComfyUI 重载主模型并关闭动态显存。"""
    from comfy import model_management

    device = model_management.get_torch_device()
    if device.type != "cuda":
        return positive
    spec = build_binding_spec(slot_masks, active_subjects, latent, gain=gain, device=device)
    if spec is None:
        return positive
    return [[embedding, {**options, CONDITION_KEY: spec}] for embedding, options in positive]


def _apply_model(executor, x, t, c_concat, c_crossattn, control, transformer_options, **kwargs):
    regional = kwargs.pop(CONDITION_KEY, None)
    if regional is not None:
        transformer_options = transformer_options.copy()
        previous = transformer_options.get("optimized_attention_override")

        def override(func, *args, **options):
            def fallback(*args, **options):
                if previous is not None:
                    return previous(func, *args, **options)
                return func(*args, **options)

            return regional(fallback, *args, **options)

        transformer_options["optimized_attention_override"] = override
    return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)


def prepare_sampling(model, positive):
    """仅在本次采样的模型副本上安装区域绑定，普通条件和其他模型按原路径执行。"""
    from comfy.conds import CONDConstant
    from comfy.patcher_extension import WrappersMP

    prepared = []
    overrides = {}
    devices = set()
    for embedding, options in positive:
        spec = options.get(CONDITION_KEY)
        if spec is not None:
            regional = overrides.get(id(spec))
            if regional is None:
                regional = _make_attention_override(spec)
                overrides[id(spec)] = regional
                devices.update(str(index.device) for _, index in spec["entries"])
            conditions = {**options.get("model_conds", {}), CONDITION_KEY: CONDConstant(regional)}
            options = {**options, "model_conds": conditions}
        prepared.append([embedding, options])

    patched = model.clone()
    patched.add_wrapper_with_key(WrappersMP.APPLY_MODEL, CONDITION_KEY, _apply_model)
    log.info("[H3区域参考绑定] 动态显存：%s；角色索引：%s",
             "启用" if patched.is_dynamic() else "关闭",
             ", ".join(sorted(devices)))
    return patched, prepared
