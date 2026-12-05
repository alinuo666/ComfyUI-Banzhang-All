# -*- coding: utf-8 -*-
"""
🍎 工作流全景总控台 (BanZhang_WorkflowMonitor)
================================================================================
零连线画布监控节点：
  · 拖进画布任意位置即可监控整个 ComfyUI 工作流的全局运行态；
  · 提供实时硬件读数接口（GET /banzhang/wf_monitor/sysinfo）与小白友好错误医生
    诊断接口（POST /banzhang/wf_monitor/diagnose），遵守同路径单 method 规范；
  · 前端自动识别画布分组与执行进度，提供耗时 Top 榜、历史运行对比与一键节点定位。
"""

from __future__ import annotations

import asyncio
import re
import sys
import time

import psutil

try:
    from ..core.banzhang_sysinfo import get_gpu_info
except Exception:
    get_gpu_info = None

_NVML_MOD = None
_NVML_HANDLE = None
_NVML_LAST_TRY = 0.0


def _get_nvml_handle():
    """惰性获取当前 CUDA 设备对应的 NVML 句柄，异常后间隔 15s 自动重连。"""
    global _NVML_MOD, _NVML_HANDLE, _NVML_LAST_TRY
    if _NVML_HANDLE is not None:
        return _NVML_MOD, _NVML_HANDLE
    now = time.time()
    if now - _NVML_LAST_TRY < 15.0:
        return None, None
    _NVML_LAST_TRY = now
    try:
        import pynvml as _nvml
        _nvml.nvmlInit()
        idx = 0
        try:
            import torch
            if torch.cuda.is_available():
                idx = int(torch.cuda.current_device())
        except Exception:
            idx = 0
        _NVML_MOD = _nvml
        _NVML_HANDLE = _nvml.nvmlDeviceGetHandleByIndex(idx)
        return _NVML_MOD, _NVML_HANDLE
    except Exception:
        _NVML_MOD = None
        _NVML_HANDLE = None
        return None, None


# ==============================================================================
# 硬件快照（线程池按需采样，零后台常驻线程，不阻塞事件循环）
# ==============================================================================

def _read_sysinfo() -> dict:
    """采集当前显存 / 内存 / GPU 利用率与温度快照。"""
    global _NVML_HANDLE
    gb = 1024.0 ** 3
    vram_total = 0.0
    vram_used = 0.0
    gpu_util = 0
    gpu_temp = 0
    gpu_name = ""

    nvml, handle = _get_nvml_handle()
    if nvml is not None and handle is not None:
        try:
            mem = nvml.nvmlDeviceGetMemoryInfo(handle)
            vram_used = mem.used / gb
            vram_total = mem.total / gb
        except Exception:
            _NVML_HANDLE = None
        try:
            gpu_util = int(nvml.nvmlDeviceGetUtilizationRates(handle).gpu)
        except Exception:
            pass
        try:
            gpu_temp = int(nvml.nvmlDeviceGetTemperature(handle, nvml.NVML_TEMPERATURE_GPU))
        except Exception:
            pass
        try:
            raw_name = nvml.nvmlDeviceGetName(handle)
            gpu_name = raw_name.decode("utf-8", errors="ignore") if isinstance(raw_name, bytes) else str(raw_name)
        except Exception:
            pass

    if vram_total <= 0 and get_gpu_info is not None:
        try:
            tot_b, used_b, _ = get_gpu_info()
            vram_total = tot_b / gb
            vram_used = used_b / gb
        except Exception:
            pass

    if vram_total <= 0:
        try:
            import torch
            if torch.cuda.is_available():
                dev_idx = int(torch.cuda.current_device())
                free_b, tot_b = torch.cuda.mem_get_info(dev_idx)
                vram_total = tot_b / gb
                vram_used = (tot_b - free_b) / gb
                if not gpu_name:
                    gpu_name = torch.cuda.get_device_name(dev_idx)
        except Exception:
            pass

    vm = psutil.virtual_memory()
    return {
        "t": time.time(),
        "vram_used_gb": round(vram_used, 2),
        "vram_total_gb": round(vram_total, 2),
        "ram_used_gb": round(vm.used / gb, 2),
        "ram_total_gb": round(vm.total / gb, 2),
        "gpu_util": gpu_util,
        "gpu_temp": gpu_temp,
        "gpu_name": gpu_name,
    }


def _find_loaded_module(suffix: str):
    """从 sys.modules 按后缀查找已加载模块，避免包名含连字符引发相对导入失败。"""
    for k, m in list(sys.modules.items()):
        if k.endswith(suffix) and m is not None:
            return m
    return None


def _read_director_status(proj_name: str) -> dict:
    """只读采集导演台后台存储健康度与最近写入流水（不建库、不写盘）。"""
    out = {
        "t": time.time(),
        "name": proj_name,
        "available": False,
        "backend": "",
        "db_ok": False,
        "event_count": 0,
        "recent_events": [],
    }
    if not proj_name:
        return out
    store = _find_loaded_module("csglide_store")
    if store is None:
        return out
    try:
        chain_dir_fn = getattr(store, "chain_dir", None)
        health_fn = getattr(store, "health", None)
        if not callable(chain_dir_fn) or not callable(health_fn):
            return out
        d = chain_dir_fn(proj_name)
        h = health_fn(d)
        if isinstance(h, dict):
            out["available"] = True
            out["backend"] = str(h.get("backend") or "")
            out["db_ok"] = bool(h.get("ok") or h.get("backend") == "db")
            out["event_count"] = int(h.get("events") or 0)
        list_ev = getattr(store, "list_events", None)
        if callable(list_ev) and out["backend"] == "db":
            evs = list_ev(d, limit=8) or []
            brief = []
            for ev in evs:
                if not isinstance(ev, dict):
                    continue
                brief.append({
                    "seq": ev.get("seq"),
                    "ts": ev.get("ts"),
                    "action": str(ev.get("action") or ""),
                    "cid": str(ev.get("cid") or ""),
                    "actor": str(ev.get("actor") or ""),
                })
            out["recent_events"] = brief
    except Exception:
        pass
    return out


# ==============================================================================
# 小白友好错误医生规则引擎
# ==============================================================================

_DIAG_RULES = [
    {
        "id": "oom",
        "patterns": [
            r"out of memory",
            r"cuda error:\s*out of memory",
            r"cublas_status_alloc_failed",
            r"allocation on device",
            r"显存不足",
        ],
        "category": "显存不足",
        "severity": "error",
        "title": "显卡显存不够用了（OOM）",
        "cause": "当前节点处理的数据量超出了显卡剩余可用显存，常见于长视频整段解码、高分辨率采样或多模型同时驻留显存。",
        "fixes": [
            "若是 VAE 解码阶段报错：打开「🎬 H3 VAE 快速解码」的「时间分块」和「帧流模式」。",
            "若是采样/二采阶段报错：在「💾 H3 显存优化」调高省显存档位，或给二采连上「空间分块参数」。",
            "关闭后台占用显存的软件（浏览器硬解、游戏、录屏），或在采样后加「🧹 系统净化」。",
        ],
    },
    {
        "id": "route_empty",
        "patterns": [
            r"互斥选路器.*没有连线",
            r"互斥选路器.*没有产出",
            r"互斥分路器.*没有连线",
            r"互斥分路器.*没有产出",
        ],
        "category": "路由配置",
        "severity": "error",
        "title": "路由开关选中的那一路没有数据",
        "cause": "「互斥选路器 / 分路器」当前选中的通道没有连线，或者它上游的节点被静音（Mute）/ 旁路（Bypass）了。",
        "fixes": [
            "点开报错的路由节点，把选中的数字按钮切到实际启用且有连线的那一路。",
            "如果确实想跑当前这一路，请取消其上游分组或节点的静音（Mute）状态。",
        ],
    },
    {
        "id": "missing_file",
        "patterns": [
            r"value not in list",
            r"filenotfounderror",
            r"no such file or directory",
            r"model.*not found",
            r"找不到.*文件",
            r"does not exist",
        ],
        "category": "文件缺失",
        "severity": "error",
        "title": "找不到所需的模型或素材文件",
        "cause": "工作流里指定的模型权重（UNET / LoRA / VAE / CLIP）或参考素材在本机对应目录里不存在，或文件名/子目录路径不一致。",
        "fixes": [
            "点击上方「定位节点」跳到报错节点，重新点开下拉框选择你本机已下载的模型。",
            "检查模型是否放进了正确的 ComfyUI/models 子目录（如 diffusion_models / loras / vae / text_encoders）。",
        ],
    },
    {
        "id": "missing_node",
        "patterns": [
            r"missing_node_type",
            r"cannot execute because a node is missing",
            r"unknown node",
        ],
        "category": "插件缺失",
        "severity": "error",
        "title": "缺少工作流所需的自定义节点",
        "cause": "工作流中用到了本机尚未安装，或启动时导入失败的自定义节点。",
        "fixes": [
            "检查 ComfyUI 启动黑框日志，看是否有红色 Import Failed 报错。",
            "在 ComfyUI Manager 中安装缺失插件，或更新班长全家桶到最新版本后重启。",
        ],
    },
    {
        "id": "h3_vae_mismatch",
        "patterns": [
            r"只认\s*minimax\s*h3\s*视频\s*vae",
            r"17k\+5",
            r"应为\s*h3\s*视频潜空间",
        ],
        "category": "H3 规格不匹配",
        "severity": "error",
        "title": "H3 视频 VAE 或帧数网格不匹配",
        "cause": "视频解码节点接错了音频/其他模型的 VAE，或者输入的潜空间帧数不符合 MiniMax-H3 的 17k+5 时间网格规范。",
        "fixes": [
            "检查「H3 VAE 快速解码」的 vae 口，确保连的是 H3 视频 VAE，而不是音频 VAE。",
            "检查导演台帧数设置，使用面板预设的标准帧数档位。",
        ],
    },
    {
        "id": "shape_mismatch",
        "patterns": [
            r"size of tensor",
            r"shape .* is invalid",
            r"mat1 and mat2 shapes cannot be multiplied",
            r"expected .* channels",
            r"dimension.*out of range",
        ],
        "category": "端口/模型不匹配",
        "severity": "error",
        "title": "张量尺寸或模型架构不匹配",
        "cause": "上下游节点的模型版本、LoRA、条件编码（CLIP）或潜空间维度不配套（例如把 SD/Wan 的 LoRA 或潜空间喂给了 H3）。",
        "fixes": [
            "检查 LoRA 列表，关闭不属于当前主模型架构（如非 MiniMax-H3）的 LoRA。",
            "检查主模型、CLIP、VAE 是否属于同一系列。",
        ],
    },
    {
        "id": "attn_kernel",
        "patterns": [
            r"triton",
            r"sol_attn",
            r"comfy_kitchen",
            r"sage.*attn",
            r"flash_attn",
            r"no kernel image is available",
        ],
        "category": "加速内核",
        "severity": "warning",
        "title": "注意力加速内核与当前环境不兼容",
        "cause": "当前显卡驱动、CUDA 或 Triton / comfy-kitchen 版本不支持所选的加速内核。",
        "fixes": [
            "把「💾 H3 显存优化」里的 SLA 加速先切回「🚫 关闭」，或把注意力后端切回「pytorch attention」。",
            "如显卡支持，更新显卡驱动与 ComfyUI 核心后再开启加速。",
        ],
    },
    {
        "id": "dtype_err",
        "patterns": [
            r"expected scalar type",
            r"bfloat16",
            r"float8",
            r"half.*not implemented",
        ],
        "category": "精度不兼容",
        "severity": "error",
        "title": "数值精度（FP8 / BF16 / FP16）不被当前算子支持",
        "cause": "所选的量化/半精度格式与当前显卡架构或某个节点的算子不兼容。",
        "fixes": [
            "在对应模型加载器或后处理节点中，把精度切回「bf16（推荐）」或「默认 / 单精度」。",
        ],
    },
    {
        "id": "video_encode",
        "patterns": [
            r"ffmpeg",
            r"nvenc",
            r"h264",
            r"未接入.*图像.*视频文件",
            r"permission denied",
        ],
        "category": "视频导出",
        "severity": "error",
        "title": "视频编码或写盘失败",
        "cause": "视频合并节点没有拿到画面输入，或者目标目录无写入权限、硬件编码器（NVENC）不可用。",
        "fixes": [
            "检查视频合并节点的画面口是否已连线且上游未被静音。",
            "检查保存目录是否存在/被占用，或切换输出格式为「MP4 (H264/通用)」。",
        ],
    },
    {
        "id": "network_api",
        "patterns": [
            r"connectionerror",
            r"readtimeout",
            r"timed out",
            r"status code (401|403|429|500|502|503)",
            r"api key",
            r"unauthorized",
        ],
        "category": "网络/接口",
        "severity": "error",
        "title": "外部网络或 API 接口调用失败",
        "cause": "网络连接超时、代理未通，或所配置的 API Key 无效 / 额度不足。",
        "fixes": [
            "检查本机网络与代理设置，确认能访问目标服务。",
            "核对对应节点的 API Key 与账户余额后重试。",
        ],
    },
    {
        "id": "preflight_err",
        "patterns": [
            r"工程名.*为空",
            r"工程名.*不一致",
            r"同一采重复出片",
            r"无法认段",
        ],
        "category": "工程配置",
        "severity": "error",
        "title": "导演台工程配置未对齐",
        "cause": "导演台、文案台或视频合并节点的工程名、分段身份或解码归属存在冲突，提交前门禁拦下了本次运行。",
        "fixes": [
            "确认导演台与文案台选中的是同一个工程名与分段。",
            "检查是否存在两个视频合并节点接在同一个 VAE 解码节点后面。",
        ],
    },
]


def diagnose_error(payload: dict) -> dict:
    """把 ComfyUI 原始异常信息翻译为面向小白的结构化中文诊断报告。"""
    exc_type = str(payload.get("exception_type") or "").strip()
    exc_msg = str(payload.get("exception_message") or "").strip()
    node_type = str(payload.get("node_type") or "").strip()
    node_title = str(payload.get("node_title") or "").strip()
    node_id = str(payload.get("node_id") or "").strip()
    tb = payload.get("traceback") or []
    if isinstance(tb, list):
        tb_text = "\n".join(str(x) for x in tb[-8:])
    else:
        tb_text = str(tb)

    haystack = " ".join([exc_type, exc_msg, tb_text]).lower()

    for rule in _DIAG_RULES:
        for pat in rule["patterns"]:
            if re.search(pat, haystack, re.I):
                return {
                    "rule_id": rule["id"],
                    "category": rule["category"],
                    "severity": rule["severity"],
                    "title": rule["title"],
                    "cause": rule["cause"],
                    "fixes": list(rule["fixes"]),
                    "node_id": node_id,
                    "node_type": node_type,
                    "node_title": node_title or node_type,
                    "raw_summary": (exc_type + ": " + exc_msg).strip(": "),
                }

    # 通用兜底：提取最直观的一行错误说明
    short_msg = exc_msg.splitlines()[0].strip() if exc_msg else (exc_type or "未知运行错误")
    if len(short_msg) > 160:
        short_msg = short_msg[:157] + "..."
    return {
        "rule_id": "generic",
        "category": "运行异常",
        "severity": "error",
        "title": "节点执行时遇到未预期错误",
        "cause": "报错摘要：" + short_msg,
        "fixes": [
            "点击「定位节点」检查该节点的输入连线与参数设置是否正确。",
            "点「复制排错报告」发到交流群或给助手，可快速定位原因。",
        ],
        "node_id": node_id,
        "node_type": node_type,
        "node_title": node_title or node_type,
        "raw_summary": (exc_type + ": " + short_msg).strip(": "),
    }


# ==============================================================================
# HTTP 接口（严格遵守同路径单 method 规范）
# ==============================================================================

try:
    from aiohttp import web
    from server import PromptServer

    if PromptServer.instance is not None:
        @PromptServer.instance.routes.get("/banzhang/wf_monitor/sysinfo")
        async def _wf_monitor_sysinfo(request):
            try:
                loop = asyncio.get_running_loop()
                data = await loop.run_in_executor(None, _read_sysinfo)
                return web.json_response(data)
            except Exception as e:
                return web.json_response({"error": str(e)}, status=500)

        @PromptServer.instance.routes.get("/banzhang/wf_monitor/director_status")
        async def _wf_monitor_director_status(request):
            try:
                proj_name = str(request.query.get("name") or "").strip()
                loop = asyncio.get_running_loop()
                data = await loop.run_in_executor(None, _read_director_status, proj_name)
                return web.json_response(data)
            except Exception as e:
                return web.json_response({"error": str(e)}, status=500)

        @PromptServer.instance.routes.post("/banzhang/wf_monitor/diagnose")
        async def _wf_monitor_diagnose(request):
            try:
                body = await request.json()
                if not isinstance(body, dict):
                    body = {}
            except Exception:
                body = {}
            return web.json_response(diagnose_error(body))
except Exception:
    # 离线单测或无 PromptServer 环境下静默跳过路由注册
    pass


# ==============================================================================
# 节点定义
# ==============================================================================

class BanZhang_WorkflowMonitor:
    """🍎 工作流全景总控台：零连线全局运行监控、小白错误医生、耗时 Top 榜与历史对比。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {
                # 隐藏状态承载：保存最近历史运行记录与面板偏好（前端双写 properties 优先恢复）
                "monitor_state": ("STRING", {"default": "{}"}),
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "noop"
    CATEGORY = "👨‍🏫班长/显存与系统"
    DESCRIPTION = (
        "🍎 工作流全景总控台：无需任何连线，拖到画布任意位置即可实时监控整个工作流的"
        "阶段进度、显存/内存状态、耗时 Top 榜、历史运行对比，并在出错时用中文给出原因分析与一键定位。"
    )

    def noop(self, monitor_state="{}"):
        return ()


NODE_CLASS_MAPPINGS = {
    "BanZhang_WorkflowMonitor": BanZhang_WorkflowMonitor,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BanZhang_WorkflowMonitor": "🍎 工作流全景总控台",
}
