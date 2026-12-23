# -*- coding: utf-8 -*-
"""
👨‍🏫 班长全家桶 - 统一系统信息读取（显存 / 内存）

用途：给「显存预留卫士」「全能系统净化」「顶栏监控」提供同一套读数，
避免三处各写一份、改一处漏两处的情况。

约定：所有返回值一律用「字节」，需要 GB 的地方自己除以 1024**3。
"""

import subprocess
import sys
import threading

# ---------------------------------------------------------------- pynvml
pynvml = None
PYNVML_INSTALLED = False
_nvml_handle = None
try:
    import pynvml as _pynvml
    _pynvml.nvmlInit()
    pynvml = _pynvml
    PYNVML_INSTALLED = True
    print("✅ [班长全家桶] pynvml 驱动库加载成功")
except Exception as e:
    print(f"⚠️ [班长全家桶] pynvml 不可用，改用备用方案读取显存（{e}）")

# ---------------------------------------------------------------- psutil
try:
    import psutil
    PSUTIL_INSTALLED = True
except ImportError:
    psutil = None
    PSUTIL_INSTALLED = False


# ---------------------------------------------------------------- Windows PDH
# Windows WDDM 下，显存跑满并溢出到共享内存时，NVML 的 mem.used 经常比
# 任务管理器「专用 GPU 内存」低报 1~3 GB。这里通过 PDH 英文计数器读取与
# 任务管理器同源的 Dedicated Usage（初始化后每次采样约 0.01ms）。
_pdh_lock = threading.Lock()
_pdh_inited = False
_pdh_ok = False
_pdh_dll = None
_pdh_query = None
_pdh_counter = None
_pdh_item_cls = None


def _get_win_dedicated_vram(limit_bytes=0):
    """读取 Windows 任务管理器同源的专用 GPU 内存已用字节数；不可用时返回 0。"""
    if sys.platform != "win32":
        return 0
    global _pdh_inited, _pdh_ok, _pdh_dll, _pdh_query, _pdh_counter, _pdh_item_cls
    with _pdh_lock:
        if not _pdh_inited:
            _pdh_inited = True
            try:
                import ctypes
                from ctypes import wintypes

                class _PDH_VAL(ctypes.Structure):
                    _fields_ = [("CStatus", wintypes.DWORD), ("longValue", ctypes.c_longlong)]

                class _PDH_ITEM(ctypes.Structure):
                    _fields_ = [("szName", wintypes.LPWSTR), ("FmtValue", _PDH_VAL)]

                pdh = ctypes.windll.pdh
                h_query = wintypes.HANDLE()
                h_counter = wintypes.HANDLE()
                if pdh.PdhOpenQueryW(None, 0, ctypes.byref(h_query)) == 0:
                    path = r"\GPU Adapter Memory(*)\Dedicated Usage"
                    if pdh.PdhAddEnglishCounterW(h_query, path, 0, ctypes.byref(h_counter)) == 0:
                        _pdh_dll = pdh
                        _pdh_query = h_query
                        _pdh_counter = h_counter
                        _pdh_item_cls = _PDH_ITEM
                        _pdh_ok = True
                    else:
                        pdh.PdhCloseQuery(h_query)
            except Exception:
                _pdh_ok = False

        if not _pdh_ok:
            return 0

        try:
            import ctypes
            from ctypes import wintypes

            if _pdh_dll.PdhCollectQueryData(_pdh_query) != 0:
                return 0
            buf_size = wintypes.DWORD(0)
            item_count = wintypes.DWORD(0)
            PDH_FMT_LARGE = 0x00000400
            _pdh_dll.PdhGetFormattedCounterArrayW(
                _pdh_counter, PDH_FMT_LARGE, ctypes.byref(buf_size), ctypes.byref(item_count), None
            )
            if buf_size.value <= 0 or item_count.value <= 0:
                return 0
            buf = (ctypes.c_byte * buf_size.value)()
            if _pdh_dll.PdhGetFormattedCounterArrayW(
                _pdh_counter, PDH_FMT_LARGE, ctypes.byref(buf_size), ctypes.byref(item_count), buf
            ) != 0:
                return 0
            items = ctypes.cast(buf, ctypes.POINTER(_pdh_item_cls))
            best = 0
            for i in range(item_count.value):
                val = int(items[i].FmtValue.longValue)
                if val <= 0:
                    continue
                if limit_bytes > 0 and val > limit_bytes:
                    val = int(limit_bytes)
                if val > best:
                    best = val
            return best
        except Exception:
            return 0


def _get_nvml_handle():
    global _nvml_handle
    if _nvml_handle is not None:
        return _nvml_handle
    idx = 0
    try:
        import torch
        if torch.cuda.is_available():
            idx = int(torch.cuda.current_device())
    except Exception:
        idx = 0
    try:
        _nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
    except Exception:
        _nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    return _nvml_handle


def get_gpu_info():
    """显存读数：(总字节, 已用字节, 来源)。全部失败时返回 (0, 0, '失败')。"""

    # 方案 A：NVIDIA 驱动 + Windows 任务管理器专用显存取较大值（消除 WDDM 满载低报）
    if PYNVML_INSTALLED:
        try:
            handle = _get_nvml_handle()
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            used = int(mem.used)
            total = int(mem.total)
            pdh_used = _get_win_dedicated_vram(total)
            if pdh_used > used:
                used = min(total, pdh_used)
                return total, used, "NVML+PDH"
            return total, used, "NVML"
        except Exception:
            pass

    # 方案 B：nvidia-smi 命令行
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=memory.total,memory.used', '--format=csv,nounits,noheader'],
            creationflags=0x08000000  # 不弹黑窗
        )
        parts = out.decode('utf-8').strip().split(',')
        total = float(parts[0]) * 1024 * 1024
        used = float(parts[1]) * 1024 * 1024
        pdh_used = _get_win_dedicated_vram(int(total))
        if pdh_used > used:
            used = min(total, float(pdh_used))
        return total, used, "CMD"
    except Exception:
        pass

    # 方案 C：PyTorch（直接读驱动余量，禁止 synchronize 避免满载卡死监控线程）
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            used = int(total - free)
            pdh_used = _get_win_dedicated_vram(int(total))
            if pdh_used > used:
                used = min(int(total), pdh_used)
            return int(total), used, "Torch"
    except Exception:
        pass

    return 0, 0, "失败"


def get_ram_info():
    """内存读数：(总字节, 已用字节)。失败时返回 (0, 0)。"""
    if PSUTIL_INSTALLED:
        try:
            mem = psutil.virtual_memory()
            return mem.total, mem.used
        except Exception:
            pass
    return 0, 0


# ---------------------------------------------------------------- aimdo (DynamicVRAM)
#  启用 DynamicVRAM 后，模型权重会常驻在 aimdo 自己的 VBAR 池里。这部分显存
#  **不经过 PyTorch 的 caching allocator**，于是：
#    - torch.cuda.empty_cache() 对它无效（空池是空的，无从可清）；
#    - NVML 读到的 used 混着它，却拆不出「多少是 VBAR 占的」。
#  下面这组函数把 VBAR 驻留量与 torch 池分别读出来，才能判断「清完还剩多少」。
def aimdo_enabled():
    """DynamicVRAM (aimdo) 是否处于启用状态。"""
    try:
        import comfy.memory_management
        return bool(getattr(comfy.memory_management, "aimdo_enabled", False))
    except Exception:
        return False


def get_aimdo_vram_bytes():
    """aimdo 自报的显存申请量（字节）；未启用 / 读不到时返回 0。

    口径说明：这是 aimdo 的申请量，与 NVML 的物理占用不是同一个数，
    只能用于「有没有降下来」的趋势判断，不能直接相减。
    """
    if not aimdo_enabled():
        return 0
    try:
        import comfy_aimdo.control as aimdo_control
        used = aimdo_control.get_total_vram_usage()
        return int(used) if used else 0
    except Exception:
        return 0


def get_torch_vram_bytes():
    """PyTorch caching allocator 的 (allocated, reserved) 字节数。

    reserved 明显大于 allocated 的部分就是 empty_cache() 能回收的；
    若两者已接近而物理占用仍高，说明占用不在 torch 手里（在 aimdo 或别的库）。
    """
    try:
        import torch
        if not torch.cuda.is_available():
            return 0, 0
        return int(torch.cuda.memory_allocated()), int(torch.cuda.memory_reserved())
    except Exception:
        return 0, 0


def get_vram_breakdown():
    """一次性取全各项显存读数（字节），供净化节点做「清完还剩什么」的归因。

    返回 dict:
      total / used   —— 物理口径（NVML 优先，含其他程序占用）
      torch_alloc / torch_reserved —— PyTorch 池口径
      aimdo          —— DynamicVRAM 池口径（未启用时为 0）
    """
    total, used, source = get_gpu_info()
    torch_alloc, torch_reserved = get_torch_vram_bytes()
    return {
        "total": int(total),
        "used": int(used),
        "source": source,
        "torch_alloc": torch_alloc,
        "torch_reserved": torch_reserved,
        "aimdo": get_aimdo_vram_bytes(),
    }
