# -*- coding: utf-8 -*-
"""📐 班长 · MoGe 分块法线（傻瓜版）：流式分块跑 MoGe 并直接渲染法线图，内存从 25GB+ 压到 1.9GB。"""

from __future__ import annotations

import torch
import comfy.utils
import comfy.model_management as model_management


# 内置法线计算与渲染工具，避免依赖 comfy_extras.nodes_moge 的私有函数
# （官方原版无 _render_normal，旧版 ComfyUI 无该模块，顶层导入会导致节点直接注册失败）
def _normals_from_points(points: torch.Tensor) -> torch.Tensor:
    """从 (B, H, W, 3) 相机空间点云估算表面法线（MoGe v1 无独立法线头时的回退）。"""
    finite = torch.isfinite(points).all(dim=-1)
    pts = torch.where(finite.unsqueeze(-1), points, torch.zeros_like(points))
    dx = pts[..., :, 2:, :] - pts[..., :, :-2, :]
    dy = pts[..., 2:, :, :] - pts[..., :-2, :, :]
    dx = torch.nn.functional.pad(dx.permute(0, 3, 1, 2), (1, 1, 0, 0)).permute(0, 2, 3, 1)
    dy = torch.nn.functional.pad(dy.permute(0, 3, 1, 2), (0, 0, 1, 1)).permute(0, 2, 3, 1)
    # OpenCV 坐标系 Y 轴向下，使用 dy × dx 保证法线朝向与 MoGe v2 预测法线一致
    n = torch.cross(dy, dx, dim=-1)
    n = torch.nn.functional.normalize(n, dim=-1)
    return torch.where(finite.unsqueeze(-1), n, torch.zeros_like(n))


def _render_normal(normal: torch.Tensor, opengl: bool) -> torch.Tensor:
    """将 OpenCV 相机空间法线映射到 [0, 1] 法线图（DirectX 仅翻转 Z，OpenGL 翻转 Y/Z）。"""
    signs = normal.new_tensor([1.0, -1.0 if opengl else 1.0, -1.0])
    return (normal * signs * 0.5 + 0.5).clamp(0.0, 1.0)

_DETAIL_PRESETS = {
    "快速(省时)": 2,
    "均衡(推荐)": 4,
    "精细(较慢)": 7,
}

_REFINE_STEPS_PRESETS = {
    "快速(省时)": 1,
    "均衡(推荐)": 2,
    "精细(较慢)": 3,
}

_BATCH_PRESETS = {
    "极致省内存(1帧/批)": 1,
    "均衡推荐(4帧/批)": 4,
    "极速(8帧/批)": 8,
}


class BanZhang_MoGeChunkedNormal:
    CATEGORY = "👨‍🏫班长/MiniMax H3"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("📐 法线图",)
    DESCRIPTION = (
        "傻瓜式分块法线生成节点：接上 MoGe 模型与视频画面即可直接输出法线图，"
        "每批算完立即释放中间内存，彻底告别 25GB+ 内存暴涨。"
        "默认开启省内存帧流（占普通画面 1/4 内存），直连 H3 多角色替换节点。"
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "📐 法线模型": ("MOGE_MODEL", {"tooltip": "接官方 LoadMoGeModel 输出。"}),
                "🖼️ 视频画面": ("IMAGE", {"tooltip": "接「班长视频加载器」的「🖼️ 画面」输出口。"}),
                "🎚️ 精细度": (list(_DETAIL_PRESETS.keys()), {
                    "default": "均衡(推荐)",
                    "tooltip": "法线细节精细度：角色替换选「均衡(推荐)」即可，速度与质量最平衡。",
                }),
                "⚡ 省内存档位": (list(_BATCH_PRESETS.keys()), {
                    "default": "均衡推荐(4帧/批)",
                    "tooltip": "每批同时推理的帧数；显存紧张选「极致省内存(1帧/批)」，显存大可选「极速(8帧/批)」。",
                }),
            },
            "optional": {
                "💾 省内存帧流": (["开(推荐·省75%内存)", "关(标准画面)"], {
                    "default": "开(推荐·省75%内存)",
                    "tooltip": "开启后以轻量 uint8 帧流输出法线图（仅占 1/4 内存），直连 H3 多角色替换；若接其它不支持的第三方节点请选「关」。",
                }),
            },
        }

    def run(self, **kwargs):
        moge_model = kwargs["📐 法线模型"]
        image: torch.Tensor = kwargs["🖼️ 视频画面"]
        detail_label = kwargs.get("🎚️ 精细度", "均衡(推荐)")
        batch_label = kwargs.get("⚡ 省内存档位", "均衡推荐(4帧/批)")
        stream_label = kwargs.get("💾 省内存帧流", "开(推荐·省75%内存)")

        resolution_level = _DETAIL_PRESETS.get(detail_label, 4)
        refine_steps = _REFINE_STEPS_PRESETS.get(detail_label, 2)
        batch_size = _BATCH_PRESETS.get(batch_label, 4)
        uint8_output = str(stream_label).startswith("开")
        use_fast_normals = bool(
            getattr(moge_model, "has_normals", False)
            and callable(getattr(moge_model, "infer_normals", None))
        )

        total, height, width = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
        out_dtype = torch.uint8 if uint8_output else torch.float32
        result = torch.empty((total, height, width, 3), dtype=out_dtype, device="cpu")
        pbar = comfy.utils.ProgressBar(total)

        try:
            for start in range(0, total, batch_size):
                model_management.throw_exception_if_processing_interrupted()
                end = min(total, start + batch_size)
                chunk = image[start:end, ..., :3]
                if chunk.dtype == torch.uint8:
                    chunk_f = chunk.to(dtype=torch.float32).mul_(1.0 / 255.0)
                else:
                    chunk_f = chunk.float()
                bchw = chunk_f.movedim(-1, -3).contiguous()
                del chunk_f

                if use_fast_normals:
                    # MoGe v2/v3 带法线头：直走 forward_normals，跳过点云/焦距恢复/投影优化
                    normal = moge_model.infer_normals(
                        bchw,
                        resolution_level=int(resolution_level),
                    )
                    del bchw
                    rendered = _render_normal(normal, False).detach().cpu()
                    del normal
                else:
                    pred = moge_model.infer(
                        bchw,
                        resolution_level=int(resolution_level),
                        fov_x=None,
                        force_projection=True,
                        apply_mask=False,
                        refine_steps=int(refine_steps),
                    )
                    del bchw

                    normal = pred.get("normal")
                    if normal is None:
                        normal = _normals_from_points(pred["points"])
                    rendered = _render_normal(normal, False).detach().cpu()
                    del pred, normal

                if uint8_output:
                    result[start:end] = rendered.mul_(255.0).round_().clamp_(0, 255).to(torch.uint8)
                else:
                    result[start:end] = rendered
                del rendered
                pbar.update_absolute(end)
        finally:
            # 推理完成（或中断）后主动释放 MoGe 显存，避免与后续 SAM3 / Qwen3-VL / H3 争抢显存
            patcher = getattr(moge_model, "patcher", None)
            if patcher is not None:
                try:
                    model_management.unload_model_and_clones(patcher, unload_additional_models=False)
                except Exception:
                    pass

        return (result,)


NODE_CLASS_MAPPINGS = {
    "BanZhang_MoGeChunkedNormal": BanZhang_MoGeChunkedNormal,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "BanZhang_MoGeChunkedNormal": "📐 班长 · MoGe 分块法线",
}
