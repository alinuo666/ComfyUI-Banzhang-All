"""工作流内的绑定数据与输入一致性检查，不持有 GPU 模型。"""
import hashlib
import json
import re

import torch


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def normalize_float_image(value, label):
    image_batch(value, label)
    if not value.is_floating_point():
        return value
    lo, hi = torch.aminmax(value.detach())
    if not torch.isfinite(lo).item() or not torch.isfinite(hi).item() or lo.item() < 0:
        raise ValueError(f"{label}包含非有限像素或负数，无法作为图像使用。")
    if hi.item() > 255:
        raise ValueError(f"{label}像素最大值 {hi.item():g} 超出 0–255，请检查上游预处理。")
    if hi.item() > 1:
        return value.div(255)
    return value


def tensor_digest(tensor):
    if tensor is None:
        return None
    h = hashlib.sha256(str((tuple(tensor.shape), tensor.dtype)).encode())
    is_u8 = tensor.dtype == torch.uint8
    # 逐帧哈希，避免为整段视频额外创建一份字节副本。
    for frame in tensor.detach():
        frame = frame.contiguous().cpu()
        if not is_u8:
            lo, hi = torch.aminmax(frame)
            if not torch.isfinite(lo).item() or not torch.isfinite(hi).item() or lo.item() < 0 or hi.item() > 1:
                raise ValueError("图像像素必须是 [0,1] 范围内的有限浮点数，请检查上游预处理。")
        a = frame.view(torch.uint8).numpy()
        h.update(memoryview(a))
    return h.hexdigest()


def image_batch(value, label, single=False):
    if not isinstance(value, torch.Tensor) or value.ndim != 4 or value.shape[-1] != 3:
        raise ValueError(f"{label}必须为 [帧数, 高, 宽, 3] 的 RGB IMAGE。")
    if min(value.shape) < 1 or (single and len(value) != 1):
        raise ValueError(f"{label}必须{'为单张图像' if single else '包含有效画面'}。")
    if not (value.is_floating_point() or value.dtype == torch.uint8):
        raise ValueError(f"{label}必须是 ComfyUI 的浮点 IMAGE 或 uint8 帧流。")
    return value


def validate_video(video, fps):
    image_batch(video, "原始视频帧")
    n, h, w, _ = video.shape
    if abs(float(fps) - 24) > 0.001:
        raise ValueError("H3 原版视频条件采用 24 FPS，请在上游统一为 24 FPS。")
    if n < 5 or n % 17 != 5:
        raise ValueError(f"当前 {n} 帧不符合 H3 的 17n+5 帧规则（如 39、73、107、124 帧）；请先在上游对齐。")
    if h % 32 or w % 32:
        raise ValueError(f"当前尺寸 {w}×{h} 不是 32 的倍数，请先在上游对齐，不在此节点偷偷改变画布。")
    return int(n), int(h), int(w)


def graph_branch(prompt, uid, key):
    """记录 SAM 模型加载分支的配置，而不是依赖每次变化的对象地址。"""
    if not isinstance(prompt, dict):
        return None
    root = (prompt.get(str(uid)) or {}).get("inputs", {}).get(key)
    def walk(value, seen):
        if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and value[0] in prompt:
            node_id = value[0]
            if node_id in seen:
                return ["循环", value[1]]
            node = prompt[node_id]
            return [node.get("class_type"), value[1], {k: walk(v, seen | {node_id}) for k, v in node.get("inputs", {}).items()}]
        return value
    return walk(root, set())


def parse_selection(raw, source_key, n, reset=False):
    try:
        state = json.loads(raw or "{}")
    except (ValueError, TypeError) as exc:
        raise ValueError("人物绑定数据损坏，请清空绑定并重新识别。") from exc
    if not isinstance(state, dict):
        raise ValueError("人物绑定数据格式错误。")
    if state.get("source_key") != source_key:
        if reset:
            return {"source_key": source_key, "frames": {}, "approval": ""}
        raise ValueError("视频或检测设置已变化，请先重新识别人物，避免旧绑定错换。")
    frames = state.get("frames", {})
    if not isinstance(frames, dict) or len(frames) > n:
        raise ValueError("人物绑定帧数据无效。")
    for index, slots in frames.items():
        if not str(index).isdigit() or not 0 <= int(index) < n or not isinstance(slots, dict):
            raise ValueError("绑定的帧号超出当前视频范围。")
        chosen = set()
        for slot, item in slots.items():
            if slot not in ("1", "2", "3", "lock") or not isinstance(item, dict):
                raise ValueError("仅支持红、蓝、绿与保护区域四个绑定槽。")
            ids = item.get("selected", [])
            if not isinstance(ids, list) or any(not isinstance(x, str) or not re.fullmatch(r"[a-zA-Z][\w.-]{0,63}", x) for x in ids):
                raise ValueError("人物对象 ID 无效。")
            if len(ids) != len(set(ids)) or chosen.intersection(ids):
                raise ValueError(f"第 {index} 帧同一个对象被重复绑定，请先修正。")
            chosen.update(ids)
    return {"source_key": source_key, "frames": frames, "approval": str(state.get("approval", ""))}


def active_slots(state):
    return sorted({int(slot) for frame in state["frames"].values() for slot, item in frame.items()
                   if slot in ("1", "2", "3") and item.get("selected")})


def validate_refs(slots, refs, mode, has_lock):
    if not slots or slots != list(range(1, len(slots) + 1)):
        raise ValueError("请从红色 1 开始连续绑定角色，不可跳过中间槽位。")
    if [i + 1 for i, value in enumerate(refs) if value is not None] != slots:
        raise ValueError("已绑定颜色与已连接参考图必须一一对应，且从参考图1连续连接。")
    if mode == "骨骼引导" and has_lock:
        raise ValueError("当前保护区域仅用于法线引导；请清除保护绑定或改用法线模式。")
    return slots
