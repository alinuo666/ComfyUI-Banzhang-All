# -*- coding: utf-8 -*-
"""MiniMax H3 学习式 latent 提升器 —— SelfLift 的 direct lift 通路。

为什么需要它：SelfLift 从低分辨率过渡到满分辨率时，"直接提升"（direct lift）
的默认实现是最近邻插值。原版 comfyui-SelfLift 在 H3 上把这条通路换成
LBH-123-AI 的 Minimax_h3_latent_Upscaler —— 一个在 H3 latent 空间里训练的 3D
Resizer，保真度远高于最近邻（原项目 README 的诊断结论：最近邻路线存在
"widespread artifacts"，H3 的实用默认就是"学习式放大 + rho=0"）。

本模块把插件里已有的 3D 和 LBH 2D 网络及加载逻辑包装成 SelfLift 需要的
``(z, (H, W)) -> z`` 闭包，不重复实现任何网络结构。

关于归一化：放大模型是在 (latent - mean) / std 空间里训练的，进出各一次即可，
与原节点的 _run_model_seg 完全同口径。
"""

from weakref import WeakValueDictionary

import torch

import comfy.model_management

_NONE = "none"
# 只记住 SelfLift 加入的 2D 缓存项，末段释放时保留终极放大已有的缓存。
_OWNED_2D_PATCHERS = WeakValueDictionary()


def _module():
    # 延迟导入：这个模块定义了整套 3D 网络，不必在 SelfLift 节点注册时就拉起来
    from ..nodes import banzhang_h3_latent_upscaler_3d as up
    return up


def list_models():
    """下拉框取值：latent_upscale_models 目录里的模型名；没有时只剩占位文案。"""
    try:
        names = [n for n in _module().scan_models() if not n.startswith("（")]
    except Exception:
        names = []
    return names if names else ["（未找到放大模型，请放入 latent_upscale_models 目录）"]


def default_model():
    """默认选中第一个文件名含 h3 的模型，与原版 _upscaler_input 口径一致。"""
    names = list_models()
    for name in names:
        if "h3" in name.lower():
            return name
    return names[0] if names else _NONE


def _is_lbh_2d(up, name):
    if not name.lower().endswith(".safetensors"):
        return False
    path = up.folder_paths.get_full_path(up._LATENT_UPSCALE_FOLDER, name)
    if path is None:
        return False
    from safetensors import safe_open

    with safe_open(path, framework="pt") as weights:
        keys = weights.keys()
        prefix = "upscaler." if any(key.startswith("upscaler.") for key in keys) else ""
        key = prefix + "resizer.conv_in.weight"
        return key in keys and len(weights.get_slice(key).get_shape()) == 4


def _lift_2d(name, z, out_hw, unload):
    from ..core.h3_lbh_upscale_2d import upscale_video_2d
    from ..nodes import banzhang_mmh3_upscale as up

    mm = comfy.model_management
    mm.throw_exception_if_processing_interrupted()
    cache_key = f"{name}::{z.device.type}"
    existed = cache_key in up.MODEL_CACHE
    patcher = up.load_model(name, z.device)
    if not existed:
        _OWNED_2D_PATCHERS[cache_key] = patcher

    device = patcher.load_device if z.is_cuda else z.device
    model = patcher.model
    dtype = model._bz_compute_dtype
    try:
        mm.load_models_gpu([patcher], force_full_load=not patcher.is_dynamic())
        mean, std = up._make_norm_tensors(device, dtype)
        chunk = 32
        if z.is_cuda:
            height, width = out_hw
            bytes_per_frame = z.shape[0] * model.channels * height * width * dtype.itemsize * 6
            available_frames = int(mm.get_free_memory(device) * 0.65) // bytes_per_frame
            chunk = max(1, min(chunk, available_frames - 2 * model.context))
        print(f"[班长SelfLift] LBH 2D | 目标网格 {out_hw[1]}×{out_hw[0]} | 每块 {chunk} 个潜空间帧")
        with torch.inference_mode():
            return upscale_video_2d(model, z.float(), out_hw, mean, std, chunk, z.device)
    finally:
        if unload and z.is_cuda:
            up._release_patcher(patcher)
            mm.soft_empty_cache()


def make_lifter(name, unload=True):
    """返回 ``(z, (H, W)) -> z`` 的提升闭包；未选模型时返回 None。

    ``z`` 是 [B, C, T, h, w] 的低分辨率视频 latent（H3 的 scale_factor 为 1.0，
    VAE 空间与模型空间重合）。返回 float32 的 [B, C, T, H, W]。
    3D 沿用权重原生精度，LBH 2D 沿用终极放大的计算精度策略。
    """
    if not name or name == _NONE or name.startswith("（"):
        return None

    def lift(z, out_hw):
        up = _module()
        if _is_lbh_2d(up, name):
            return _lift_2d(name, z, out_hw, unload)
        H, W = out_hw
        dev = z.device
        cuda = dev.type == "cuda"
        # precision=None → load_model 直接用模型文件权重的原生 dtype
        model = up.load_model(name, dev, None)
        try:
            dtype = next(model.parameters()).dtype
            norm_mean, norm_std = up._make_norm_tensors(dev, dtype)
            t = z.shape[2]
            with torch.inference_mode():
                s = (z.to(device=dev, dtype=dtype) - norm_mean) / norm_std
                out = model(s, scale=H / z.shape[-2],
                            target_size=(t, H, W), enable_chunking=True)
                out = out * norm_std + norm_mean
            return out.to(device=dev, dtype=torch.float32)
        finally:
            if unload and cuda:
                # 满分辨率阶段要重录显存图，放大模型留着只会挤预算
                model.to("cpu")
                comfy.model_management.soft_empty_cache()

    # 交给调用方：是否需要"用完即焚"（最后一次提升后彻底丢弃，见 release）
    lift.unload = bool(unload)
    return lift


def release():
    """释放旧 3D 缓存和 SelfLift 加入的 2D 缓存项。

    与 lift 里的 unload 不同：unload 只是把模型从显卡搬回内存并缓存住，供下一级
    提升复用（省读盘）；release 是把缓存整个清掉——单级只有一次提升、多级到最后
    一次提升之后，都不再需要这个模型，留着白占内存。
    """
    try:
        up = _module()
    except Exception:
        return
    up.clear_model_cache()

    if _OWNED_2D_PATCHERS:
        from ..nodes import banzhang_mmh3_upscale as upscale

        for key, patcher in list(_OWNED_2D_PATCHERS.items()):
            if upscale.MODEL_CACHE.get(key) is patcher:
                upscale.MODEL_CACHE.pop(key)
                upscale._release_patcher(patcher)
        _OWNED_2D_PATCHERS.clear()
