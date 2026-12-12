"""H3 权重流式预取：原生预取通道诊断 + 前向实测 + 预算建议。

本机 ComfyUI 核心（aimdo/DynamicVRAM）已内置块粒度权重预取：
comfy/model_prefetch.py 的 pinned 暂存 + 多拷贝流 + CUDA Graph，
H3 的 _run_blocks 已接线（comfy/ldm/minimax/model.py），开关是
transformer_options["prefetch_dynamic_vbars"]，由 BaseModel 按
patcher.is_dynamic() 自动注入。因此本库**不搬任何权重、不改任何数学**，
只做三件事：

1. 通道诊断：预取链路每一环是否通电（dynamic patcher / 拷贝流 /
   pinned / 非阻塞搬运 / aimdo），哪一环断了给中文修复建议。
2. 前向实测：包一层 diffusion_model.forward 记每步墙钟与显存峰值，
   只读计时，输出与原 forward 完全一致。
3. 预算建议：模型体积 vs 空闲/总显存判断会不会走流式；激活占用不靠
   手填分辨率粗估，直接用实测峰值，贴近总显存时给 --vram-headroom 建议。

净室实现：机制参考公开资料（kijai WanVideoWrapper 块交换、vLLM-Omni
DLO 双缓冲、TensorRT weight streaming 预算思路），未复制 Tela（BSL）代码。
"""

import time

import torch

import comfy.model_management as mm
from comfy.cli_args import args


def channel_state(patcher=None):
    """逐环检查原生预取通道，返回 (状态行列表, 建议行列表, 是否全通)。"""
    lines, advice = [], []
    dynamic = bool(patcher is not None and hasattr(patcher, "is_dynamic") and patcher.is_dynamic())
    streams = int(getattr(mm, "NUM_STREAMS", 0) or 0)
    aimdo = bool(getattr(comfy_memory_management(), "aimdo_enabled", False))
    pinned_ok = not getattr(args, "disable_pinned_memory", False)
    device = mm.get_torch_device()
    cuda = mm.is_device_cuda(device)
    nonblock = mm.device_supports_non_blocking(device)
    dyn_vram_off = getattr(args, "disable_dynamic_vram", False)
    residency_flags = [name for name in ("highvram", "gpu_only", "novram", "cpu")
                       if getattr(args, name, False)]

    lines.append(f"· aimdo/DynamicVRAM：{'已启用' if aimdo else '未启用'}")
    lines.append(f"· 模型补丁器：{'dynamic（权重按需驻留＋自动驱逐）' if dynamic else '静态（传统估算加载）'}")
    lines.append(f"· 异步拷贝流：{streams} 条" if streams else "· 异步拷贝流：0 条（预取队列不会建立）")
    lines.append(f"· pinned 锁页内存：{'可用' if pinned_ok else '已被 --disable-pinned-memory 关闭'}")
    lines.append(f"· 设备：{'CUDA' if cuda else '非 CUDA'}，非阻塞搬运{'支持' if nonblock else '不支持'}")

    if not aimdo:
        advice.append("aimdo 未启用：确认 comfy_aimdo 已安装且启动日志有「DynamicVRAM support detected and enabled」。")
    if dyn_vram_off or residency_flags:
        why = "--disable-dynamic-vram" if dyn_vram_off else "、".join("--" + f.replace("_", "-") for f in residency_flags)
        advice.append(f"启动参数 {why} 会让补丁器退回静态、预取关闭；小显存建议去掉这些参数。")
    if patcher is not None and not dynamic:
        advice.append("当前 MODEL 是静态补丁器：上游某节点用 clone(disable_dynamic=True) 降级了它，预取不会生效。")
    if streams == 0:
        advice.append("异步卸载被关：去掉 --disable-async-offload，或显式加 --async-offload 2。")
    if not pinned_ok:
        advice.append("pinned 内存被关：去掉 --disable-pinned-memory，否则搬运走可分页内存、速度打折。")
    if not cuda or not nonblock:
        advice.append("当前设备不支持非阻塞搬运，预取通道无法生效（CPU/部分加速卡属正常）。")
    ok = aimdo and dynamic and streams > 0 and pinned_ok and cuda and nonblock
    return lines, advice, ok


def comfy_memory_management():
    import comfy.memory_management
    return comfy.memory_management


def budget_lines(patcher):
    """模型体积 vs 空闲/总显存，返回建议行。分辨率帧数不用手填：跑一轮后看实测峰值。"""
    lines = []
    try:
        size = patcher.model_size()
        device = mm.get_torch_device()
        free = mm.get_free_memory(device)
        size_gb, free_gb = size / (1024 ** 3), free / (1024 ** 3)
        lines.append(f"· 模型权重约 {size_gb:.2f} GiB，当前空闲显存约 {free_gb:.2f} GiB")
        try:
            total_gb = mm.get_total_memory(device) / (1024 ** 3)
            lines.append(f"· 显卡总显存约 {total_gb:.1f} GiB")
        except Exception:
            pass
        if size > free:
            lines.append("· 判断：权重装不满 → 会走流式驻留，预取通道负责把搬运藏进计算")
        else:
            lines.append("· 判断：权重可全驻留 → 预取无事可做属正常，收益体现在不挤占激活显存")
        lines.append("· 激活占用不用估：跑一轮后下方「前向实测」直接给真实峰值")
    except Exception as exc:
        lines.append(f"· 显存读数失败：{exc}")
    return lines


class _ForwardStats:
    __slots__ = ("steps", "total", "fastest", "slowest", "peak_gb", "started", "device")

    def __init__(self):
        self.steps = 0
        self.total = 0.0
        self.fastest = None
        self.slowest = 0.0
        self.peak_gb = 0.0
        self.started = time.monotonic()
        self.device = None

    def record(self, seconds, device):
        self.steps += 1
        self.total += seconds
        self.fastest = seconds if self.fastest is None else min(self.fastest, seconds)
        self.slowest = max(self.slowest, seconds)
        try:
            if mm.is_device_cuda(device):
                self.device = device
                peak = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                self.peak_gb = max(self.peak_gb, peak)
        except Exception:
            pass

    def lines(self):
        if not self.steps:
            return ["· 实测：尚未跑过采样（本节点串在采样器前，跑一次后这里显示上轮数据）"]
        avg = self.total / self.steps
        out = [f"· 实测（上一轮）：{self.steps} 步前向，平均 {avg:.2f} 秒/步，"
               f"最快 {self.fastest:.2f} / 最慢 {self.slowest:.2f} 秒"]
        if self.peak_gb:
            out.append(f"· 实测显存峰值（torch 分配口径）：{self.peak_gb:.2f} GiB")
            try:
                total_gb = mm.get_total_memory(self.device) / (1024 ** 3)
                if self.peak_gb > total_gb * 0.92:
                    out.append("· 峰值已贴近总显存：把「🛡️⚡ 显存守卫」节点的「预留容量_GB」调到 1.5（运行时生效，不用重启）")
            except Exception:
                pass
        out.append("· 对照方法：同参数把本节点切「对照：静态加载」再跑一轮，比较平均步时即预取通道收益")
        return out


def measure_wrap(patcher, stats):
    """给 diffusion_model.forward 包只读计时层。返回是否挂上。

    计时在宿主侧，不进 CUDA Graph 捕获区；transformer_options 原样透传，
    输出与原 forward 逐位一致。
    """
    try:
        dm = patcher.get_model_object("diffusion_model")
    except Exception:
        return False
    if getattr(dm, "blocks", None) is None:
        return False
    # 已有补丁占这个键时链在它外面，不覆盖别人
    original = patcher.object_patches.get("diffusion_model.forward") or dm.forward

    def timed_forward(*a, **kw):
        device = None
        for value in list(a) + list(kw.values()):
            if torch.is_tensor(value):
                device = value.device
                break
            if isinstance(value, (list, tuple)) and value and torch.is_tensor(value[0]):
                device = value[0].device
                break
        start = time.monotonic()
        try:
            out = original(*a, **kw)
            # 不同步的话墙钟只量到 kernel 发射，步时会假性偏小
            if device is not None and mm.is_device_cuda(device):
                torch.cuda.synchronize(device)
            return out
        finally:
            stats.record(time.monotonic() - start, device)

    patcher.add_object_patch("diffusion_model.forward", timed_forward)
    return True


# ---- 供「💾 H3 显存优化」的预取诊断档位调用 ----

MODE_ESCORT = "护航＋实测"
MODE_CONTROL = "对照：静态加载"
MODE_TRACE = "护航＋搬运分解"

# 每个节点实例一份计时账本：节点在采样器之前执行，报表显示的是上一轮实测
_LEDGER = {}


def attach_report(patcher, mode, uid):
    """组装诊断报表并给最终输出模型挂计时层，返回报表行列表。

    对照模式的静态降级由调用方在 clone 时完成，这里只负责报表与计时。
    """
    uid = str(uid)
    prev = _LEDGER.get(uid)

    report = ["⚡ 预取诊断 · " + mode, "", "【预取通道诊断】"]
    lines, advice, ok = channel_state(patcher)
    report.extend(lines)
    if mode == MODE_CONTROL:
        # 静态是对照模式的本意，不算故障，别报「上游降级」建议
        advice = [a for a in advice if "disable_dynamic" not in a]
        report.append("· 结论：对照模式，预取已按预期关闭（静态驻留）")
    else:
        report.append("· 结论：" + ("链路全通，权重搬运由核心预取通道自动藏进计算" if ok
                                    else "有环节未通电，见下方修复建议"))

    report.append("")
    report.append("【显存预算】")
    report.extend(budget_lines(patcher))

    report.append("")
    report.append("【前向实测】")
    if prev is not None:
        report.extend(prev.lines())
    else:
        report.append("· 实测：尚未跑过采样（本节点串在采样器前，跑一次后这里显示上轮数据）")

    if advice:
        report.append("")
        report.append("【修复建议】")
        report.extend("· " + a for a in advice)

    stats = _ForwardStats()
    _LEDGER[uid] = stats
    wrapped = measure_wrap(patcher, stats)

    report.append("")
    if mode == MODE_CONTROL:
        report.append("· 对照：输出已降级为静态补丁器，预取关闭（小显存可能爆显存，属预期）")
    if wrapped:
        report.append("· 已挂只读计时层，输出与原模型逐位一致")
    else:
        report.append("· 注意：模型不像 H3 结构（取不到 blocks），计时层未挂，输出不受影响")
    if mode == MODE_TRACE:
        report.append("· 前两次前向的 CUDA 区间、权重拷贝流与计算流等待见后台「班长 H3 预取」。")
    # 同步进控制台：用户习惯看日志，节点面板上的报表日志里也要能看到
    for line in report:
        print("[H3 预取诊断] " + line)
    return report
