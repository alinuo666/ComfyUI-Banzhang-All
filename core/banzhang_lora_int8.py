# -*- coding: utf-8 -*-
"""int8 逐行 / NF4 逐组量化 LoRA 的反量化（自家加载器专用）。

班长融合 LoRA 支持两类紧凑量化格式：
1. int8 逐行版：因子存成 int8，逐行缩放存于 `.lora_A.scale` / `.lora_B.scale`
   （或 down/up 命名）。反量化：w = q.float() * scale[:, None]。
2. NF4 逐组版（4-bit NormalFloat，两个 4-bit 打包进 1 个 uint8）：
   缩放存于 `.lora_A.nf4_scale` / `.lora_B.nf4_scale`（后缀带 `_t` 表示以转置
   布局 `(r, out_dim // 2)` 存储，解包后自动 `.t().contiguous()` 还原）。
   分组大小由 `cols // scale.shape[1]` 自动推导，兼容 32/64/128 等任意分组。

ComfyUI 原生 LoRA 补丁路径只认浮点因子、且 alpha 是标量，塞不下逐行/逐组缩放，
所以这类文件必须在进原生路径前反量化回 fp16。本模块做这件事，对普通 fp16/bf16
LoRA 原样返回，不影响既有文件。
"""
import torch

_INT8_SCALE_SUFFIXES = (".lora_A.scale", ".lora_B.scale", ".lora_down.scale", ".lora_up.scale")
_NF4_SCALE_SUFFIXES = (
    ".lora_A.nf4_scale", ".lora_B.nf4_scale", ".lora_down.nf4_scale", ".lora_up.nf4_scale",
    ".lora_A.nf4_scale_t", ".lora_B.nf4_scale_t", ".lora_down.nf4_scale_t", ".lora_up.nf4_scale_t",
)
_ALL_SCALE_SUFFIXES = _INT8_SCALE_SUFFIXES + _NF4_SCALE_SUFFIXES

_INT8_FACTOR_PAIRS = (
    (".lora_A.weight", ".lora_A.scale"),
    (".lora_B.weight", ".lora_B.scale"),
    (".lora_down.weight", ".lora_down.scale"),
    (".lora_up.weight", ".lora_up.scale"),
)
_NF4_FACTOR_PAIRS = (
    (".lora_A.weight", ".lora_A.nf4_scale", False),
    (".lora_B.weight", ".lora_B.nf4_scale", False),
    (".lora_down.weight", ".lora_down.nf4_scale", False),
    (".lora_up.weight", ".lora_up.nf4_scale", False),
    (".lora_A.weight", ".lora_A.nf4_scale_t", True),
    (".lora_B.weight", ".lora_B.nf4_scale_t", True),
    (".lora_down.weight", ".lora_down.nf4_scale_t", True),
    (".lora_up.weight", ".lora_up.nf4_scale_t", True),
)

_NF4_LUT = torch.tensor([
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
], dtype=torch.float32)


def is_int8_perrow(sd):
    """state_dict 是否为自家量化 LoRA 格式（int8 逐行或 NF4 逐组）。"""
    return any(k.endswith(_ALL_SCALE_SUFFIXES) for k in sd)


def _dequant_nf4_tensor(packed, scale, transposed):
    """将 uint8 打包的 NF4 权重反量化为 fp16 矩阵。"""
    rows, half_cols = packed.shape
    cols = half_cols * 2
    ng = scale.shape[1]
    group_size = cols // ng
    lut = _NF4_LUT.to(device=packed.device)
    low = (packed & 0x0F).to(torch.long)
    high = (packed >> 4).to(torch.long)
    idx = torch.stack((low, high), dim=-1).reshape(rows, ng, group_size)
    w = (lut[idx] * scale.float().unsqueeze(2)).reshape(rows, cols)
    if transposed:
        w = w.t().contiguous()
    return w.to(torch.float16)


def dequant_int8_lora(sd):
    """把 int8 逐行 / NF4 逐组 LoRA 反量化成 fp16 因子的普通 state_dict。

    非量化格式原样返回（同一对象）。返回的新 dict 不含 `.scale` / `.nf4_scale*` 键，
    alpha 保持原值。
    """
    if not is_int8_perrow(sd):
        return sd
    out = {}
    for k, v in sd.items():
        if k.endswith(_ALL_SCALE_SUFFIXES):
            continue
        matched = False
        if v.dtype == torch.int8:
            for factor_suf, scale_suf in _INT8_FACTOR_PAIRS:
                if k.endswith(factor_suf):
                    scale = sd.get(k[:-len(factor_suf)] + scale_suf)
                    if scale is not None:
                        out[k] = (v.float() * scale.float().unsqueeze(1)).to(torch.float16)
                        matched = True
                    break
        elif v.dtype == torch.uint8:
            for factor_suf, scale_suf, transposed in _NF4_FACTOR_PAIRS:
                if k.endswith(factor_suf):
                    scale = sd.get(k[:-len(factor_suf)] + scale_suf)
                    if scale is not None:
                        out[k] = _dequant_nf4_tensor(v, scale, transposed)
                        matched = True
                        break
        if not matched:
            out[k] = v
    return out