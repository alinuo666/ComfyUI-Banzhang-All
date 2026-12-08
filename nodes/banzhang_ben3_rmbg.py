# -*- coding: utf-8 -*-
"""✂️ 班长 · BEN3 一键抠图（纯本地 · 1~3 图一站式傻瓜节点）。

基于 MIT 协议的 BEN3 (MHFNet + DINOv3) 抠图引擎：
- 纯本地离线加载 ComfyUI/models/background_removal/ 下的权重文件；
- 单节点同时支持 1~3 张参考图（未连接槽位自动跳过），一次加载连抠 3 张；
- 一键换纯白 / 官方暗灰(#222222，H3角色替换防串色推荐) / 纯黑 / 透明背景；
- 推理完成一次性释放显存，绝不与后续 SAM3 / Qwen3-VL / H3 争抢显存。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import torch

try:
    import folder_paths
except ImportError:
    folder_paths = None

try:
    import comfy.model_management as model_management
    import comfy.utils as comfy_utils
except ImportError:
    model_management = None
    comfy_utils = None


_EMPTY_PLACEHOLDER = "（请先将 ben3 模型放入 models/background_removal/）"

_BG_OPTIONS: Dict[str, Tuple[str, str]] = {
    "纯白 (#FFFFFF)": ("white", "#FFFFFF"),
    "官方暗灰 (#222222·H3防串色推荐)": ("custom", "#222222"),
    "纯黑 (#000000)": ("black", "#000000"),
    "透明 (RGBA)": ("transparent", "#000000"),
}

_SIZE_OPTIONS = ["1024", "768", "512", "1280"]

# 按 (路径, 精度, 推理尺寸, 文件修改时间) 缓存，避免重复读盘
_RUNNER_CACHE: Dict[Tuple[str, str, int, int], object] = {}


def _get_rmbg_dir() -> Path:
    if folder_paths is not None:
        if "background_removal" not in folder_paths.folder_names_and_paths:
            target = Path(folder_paths.models_dir) / "background_removal"
            target.mkdir(parents=True, exist_ok=True)
            folder_paths.folder_names_and_paths["background_removal"] = (
                [str(target)],
                folder_paths.supported_pt_extensions,
            )
        paths = folder_paths.get_folder_paths("background_removal")
        if paths:
            p = Path(paths[0])
            p.mkdir(parents=True, exist_ok=True)
            return p
        p = Path(folder_paths.models_dir) / "background_removal"
        p.mkdir(parents=True, exist_ok=True)
        return p
    p = Path.cwd() / "models" / "background_removal"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _list_local_ben3_models() -> List[str]:
    rmbg_dir = _get_rmbg_dir()
    files: List[str] = []
    if folder_paths is not None:
        try:
            files = list(folder_paths.get_filename_list("background_removal"))
        except Exception:
            files = []
    if not files and rmbg_dir.is_dir():
        exts = {".safetensors", ".pth", ".pt", ".ckpt"}
        files = [
            str(p.relative_to(rmbg_dir))
            for p in rmbg_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in exts
        ]
    # 优先把文件名含 ben3 的排在前面
    files.sort(key=lambda name: (0 if "ben3" in Path(name).name.lower() else 1, name.lower()))
    return files if files else [_EMPTY_PLACEHOLDER]


def _resolve_local_model_path(model_choice: str) -> Path:
    rmbg_dir = _get_rmbg_dir()
    if not model_choice or model_choice == _EMPTY_PLACEHOLDER:
        raise FileNotFoundError(
            f"未检测到本地 BEN3 模型。请将 ben3_fp16.safetensors（或 ben3.safetensors）放入：{rmbg_dir}"
        )
    if folder_paths is not None:
        resolved = folder_paths.get_full_path("background_removal", model_choice)
        if resolved is not None and Path(resolved).is_file():
            return Path(resolved)
    direct = rmbg_dir / model_choice
    if direct.is_file():
        return direct
    raise FileNotFoundError(
        f"未找到本地模型「{model_choice}」，请确认文件位于：{rmbg_dir}"
    )


class BanZhang_BEN3_RMBG:
    CATEGORY = "👨‍🏫班长/图像处理"
    DESCRIPTION = (
        "纯本地 BEN3 高精度一键抠图（1~3 图一站式）：全图只需放 1 个节点，同时接入 1~3 张参考图，"
        "一键换纯白 / 官方暗灰(#222222，H3角色替换防串色推荐) / 纯黑 / 透明底，抠完一次性释放显存。"
    )
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "MASK", "MASK", "MASK")
    RETURN_NAMES = ("🖼️ 抠图1", "🖼️ 抠图2", "🖼️ 抠图3", "🎭 遮罩1", "🎭 遮罩2", "🎭 遮罩3")

    @classmethod
    def INPUT_TYPES(cls):
        models = _list_local_ben3_models()
        return {
            "required": {
                "🖼️ 图像1": ("IMAGE", {"tooltip": "必填：第 1 张待抠图像（或视频帧批次）。"}),
                "📦 本地模型": (models, {
                    "default": models[0],
                    "tooltip": "仅加载 ComfyUI/models/background_removal/ 下的本地 BEN3 权重文件（离线运行）。",
                }),
                "🎨 背景颜色": (list(_BG_OPTIONS.keys()), {
                    "default": "纯白 (#FFFFFF)",
                    "tooltip": "纯白：通用干净白底；官方暗灰(#222222)：Alissonerdx H3 角色替换官方底色，防止浅色衣服与白底融边。",
                }),
            },
            "optional": {
                "🖼️ 图像2": ("IMAGE", {"tooltip": "可选：第 2 张待抠图像（不连则跳过不算）。"}),
                "🖼️ 图像3": ("IMAGE", {"tooltip": "可选：第 3 张待抠图像（不连则跳过不算）。"}),
                "📐 推理尺寸": (_SIZE_OPTIONS, {
                    "default": "1024",
                    "tooltip": "BEN3 内部推理分辨率，默认 1024 兼顾发丝精度与速度。",
                }),
                "🧹 抠完自动释放显存": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "开启后抠完所有已连图像立刻把 BEN3 卸载回内存，绝不占用后续 H3 / SAM3 显存。",
                }),
            },
        }

    def run(self, **kwargs):
        from ..core.banzhang_ben3_runtime import BEN3Runner

        inputs = [kwargs.get("🖼️ 图像1"), kwargs.get("🖼️ 图像2"), kwargs.get("🖼️ 图像3")]
        model_choice: str = kwargs["📦 本地模型"]
        bg_label: str = kwargs["🎨 背景颜色"]
        size_val: int = int(kwargs.get("📐 推理尺寸", "1024"))
        auto_unload: bool = bool(kwargs.get("🧹 抠完自动释放显存", True))

        ckpt_path = _resolve_local_model_path(model_choice)
        mtime_ns = ckpt_path.stat().st_mtime_ns
        dev = (
            model_management.get_torch_device()
            if model_management is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        precision = "auto"
        cache_key = (str(ckpt_path.resolve()), precision, size_val, mtime_ns)

        runner = _RUNNER_CACHE.get(cache_key)
        if runner is None:
            _RUNNER_CACHE.clear()
            runner = BEN3Runner(
                checkpoint_path=ckpt_path,
                precision=precision,
                image_size=size_val,
                device=dev,
            )
            _RUNNER_CACHE[cache_key] = runner
        else:
            runner.to(dev)

        bg_mode, bg_hex = _BG_OPTIONS.get(bg_label, ("white", "#FFFFFF"))
        total_frames = sum(int(img.shape[0]) for img in inputs if img is not None)
        pbar = comfy_utils.ProgressBar(total_frames) if (comfy_utils is not None and total_frames > 1) else None
        done_frames = 0

        out_imgs = [None, None, None]
        out_masks = [None, None, None]
        try:
            for idx, img in enumerate(inputs):
                if img is None:
                    continue
                base_done = done_frames

                def _on_chunk(start, _tot, _base=base_done):
                    if model_management is not None:
                        model_management.throw_exception_if_processing_interrupted()
                    if pbar is not None:
                        pbar.update_absolute(_base + start, total_frames)

                res_img, res_mask = runner.remove_background(
                    images_bhwc=img,
                    batch_size=4,
                    background=bg_mode,
                    custom_color_hex=bg_hex,
                    on_chunk_start=_on_chunk,
                )
                out_imgs[idx] = res_img
                out_masks[idx] = res_mask
                done_frames += int(img.shape[0])
                if pbar is not None:
                    pbar.update_absolute(done_frames, total_frames)
        finally:
            if auto_unload and dev.type == "cuda":
                try:
                    runner.to(torch.device("cpu"))
                    if model_management is not None:
                        model_management.soft_empty_cache()
                    elif torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass

        return (out_imgs[0], out_imgs[1], out_imgs[2], out_masks[0], out_masks[1], out_masks[2])


NODE_CLASS_MAPPINGS = {
    "BanZhang_BEN3_RMBG": BanZhang_BEN3_RMBG,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "BanZhang_BEN3_RMBG": "✂️ 班长 · BEN3 一键抠图",
}
