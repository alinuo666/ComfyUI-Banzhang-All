"""Tela LoRA 兼容过滤：引擎只接受特定线性层的补丁，其余目标（如 adaln_proj）会硬报错。

对齐上游 issue #189 的 warn-and-skip 行为（v0.5.18 二进制尚未包含）：
暂存 LoRA 前扫描张量键，剔除引擎不认的目标，支持部分原样保留。
接受名单与 tela v0.5.18 源码逐一核对：
- native/src/models/h3/dit.cpp linears()：blocks.0..49 与 token_refiner.blocks.0..1
  各 4 个线性层（attn.qkv_proj / attn.out_proj / mlp.fc1 / mlp.fc2）＋ condition_proj。
- native/src/models/h3/lora_policy.cpp h3_lora_alias()：context_embedder、
  transformer_blocks.N.*、token_refiner.refiner_blocks.N.* 的别名映射。
- native/src/lora/stack.cpp：kohya 键按「lora_unet_ ＋ 点换下划线」正向构造。

引擎也不认自家量化 LoRA（NF4 逐组 / int8 逐行，v0.5.18 无 nf4 支持）：
复用 core/banzhang_lora_int8.dequant_int8_lora —— 原生加载器加载这类文件时
走的同一段反量化，转成 fp16 因子再喂引擎，无新增损失。
"""

import json
import struct
from pathlib import Path

from .banzhang_lora_int8 import dequant_int8_lora, is_int8_perrow

# 与 lora.h strip_prefixes 同序：每个前缀最多剥一次
_PREFIXES = ("base_model.", "model.", "diffusion_model.", "transformer.")
# 与 stack.cpp 的 LoRA 后缀集合一致
_SUFFIXES = (".lora_A.weight", ".lora_B.weight", ".lora_down.weight",
             ".lora_up.weight", ".lokr_w1", ".lokr_w2", ".alpha")
_BLOCK_TAILS = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
_ALIAS_TAILS = ("attn.to_qkv", "attn.to_q", "attn.to_k", "attn.to_v",
                "attn.to_out.0", "ff.net.0.proj", "ff.net.2")
_BLOCKS = 50          # config.h block_count
_REFINER_BLOCKS = 2   # config.h refiner_block_count


def _accepted_stems():
    stems = {"condition_proj", "context_embedder"}
    for i in range(_BLOCKS):
        for tail in _BLOCK_TAILS:
            stems.add(f"blocks.{i}.{tail}")
        for tail in _ALIAS_TAILS:
            stems.add(f"transformer_blocks.{i}.{tail}")
    for i in range(_REFINER_BLOCKS):
        for tail in _BLOCK_TAILS:
            stems.add(f"token_refiner.blocks.{i}.{tail}")
        for tail in _ALIAS_TAILS:
            stems.add(f"token_refiner.refiner_blocks.{i}.{tail}")
    return stems


_ACCEPTED = _accepted_stems()
# kohya 键只能正向构造：下划线换回点会把 token_refiner 拆坏
_KOHYA = {"lora_unet_" + stem.replace(".", "_") for stem in _ACCEPTED}


def _strip(name):
    for prefix in _PREFIXES:
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name


def _stem(name):
    for suffix in _SUFFIXES:
        if name.endswith(suffix):
            return _strip(name[:-len(suffix)])
    return None


def _header(path):
    with open(path, "rb") as fh:
        size = struct.unpack("<Q", fh.read(8))[0]
        return json.loads(fh.read(size))


def stage_compatible_lora(source, target):
    """返回 (路径, 剔除目标数, 示例, 是否反量化)。

    全支持且非量化格式原样返回 (source, 0, [], False)；否则写副本：
    剔除不支持目标，量化格式再反量化成 fp16 因子。
    """
    source = Path(source)
    header = _header(source)
    skipped = set()
    for name in header:
        if name == "__metadata__":
            continue
        stem = _stem(name)
        # 非 LoRA 张量（overlay / dwd_ / basis）留给引擎自己的 KeyPolicy，不碰
        if stem is not None and stem not in _ACCEPTED and stem not in _KOHYA:
            skipped.add(stem)
    quantized = is_int8_perrow(header)
    if not skipped and not quantized:
        return source, 0, [], False

    from safetensors.torch import load_file, save_file
    tensors = load_file(str(source))
    kept = {name: tensor for name, tensor in tensors.items() if _stem(name) not in skipped}
    if not any(_stem(name) is not None for name in kept):
        raise ValueError(f"LoRA「{source.name}」的所有目标 Tela 都不支持，无法使用。")
    if quantized:
        kept = dequant_int8_lora(kept)
    meta = header.get("__metadata__")
    save_file(kept, str(target), metadata=meta if isinstance(meta, dict) else None)
    return Path(target), len(skipped), sorted(skipped)[:3], quantized