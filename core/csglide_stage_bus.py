"""阶段总线决策：根据前端组解析写入的 stage_flow，判定两个自动总线口该读哪一阶段。

只做决策不读文件：返回阶段序号（s1/s2/s3/s4...），由导演台节点调用现有读档函数执行。
支持任意 N 采串联与并列（含 video→video 串联如三采→四采，以及 latent→latent 串联）。
"""


def normalized(stage_flow):
    """归一化前端状态：保留 kind/enabled 与可选的 archive_stage/from 拓扑，拓扑序由前端保证。"""
    if not isinstance(stage_flow, dict):
        return []
    raw = stage_flow.get("stages")
    if not isinstance(raw, list):
        return []
    out = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        kind = item.get("kind")
        if kind not in ("latent", "video"):
            continue
        out.append({
            "id": str(item.get("id") or ""),
            "kind": kind,
            "enabled": bool(item.get("enabled")),
            "slot": str(item.get("slot") or "").strip().lower(),
            "from": [str(x) for x in (item.get("from") or [])],
        })
    return out


def _assign_slots(flow):
    """为每个阶段确定存档槽位 s1/s2/s3/s4...：
    - 若前端已写明 slot（来自 stageArchiveSlot），直接沿用；
    - 否则按拓扑自动编号：latent 依次 s1..sK，并列 video 落 s(K+1)，串联 video 顺延 s(上游+1)。
    """
    n_lat = 0
    by_id = {}
    out = []
    for item in flow:
        if item["kind"] == "latent":
            n_lat += 1
            slot = item["slot"] or ("s%d" % n_lat)
            ord_n = int(slot[1:]) if slot.startswith("s") and slot[1:].isdigit() else n_lat
        else:
            if item["slot"] and item["slot"].startswith("s") and item["slot"][1:].isdigit():
                slot = item["slot"]
                ord_n = int(slot[1:])
            else:
                up_video = [by_id[u]["ordinal"] for u in item["from"]
                            if u in by_id and by_id[u]["kind"] == "video"]
                ord_n = (max(up_video) + 1) if up_video else (max(n_lat, 1) + 1)
                slot = "s%d" % ord_n
        rec = dict(item, slot=slot, ordinal=ord_n)
        out.append(rec)
        if rec["id"]:
            by_id[rec["id"]] = rec
    return out


def _latents(flow):
    """所有 latent 阶段按出现顺序给全局 s 序号。"""
    return [x for x in _assign_slots(flow) if x["kind"] == "latent"]


def downstream_latent_stage(stage_flow):
    """口11（下游潜空间）：第一个「直接 latent 上游被禁用」的启用 latent 阶段，读该上游档。

    上游启用则走活线、不读档；起点阶段无上游。无边界返回 None。
    """
    latents = _latents(normalized(stage_flow))
    for i, cur in enumerate(latents):
        if not cur["enabled"] or i == 0:
            continue
        prev = latents[i - 1]
        if not prev["enabled"]:
            return prev["slot"]
    return None


def downstream_film_stage(stage_flow):
    """口12（下游视频）：为首个「上游被禁用」的启用视频阶段找到直接上游的存档槽位。

    支持：
    1) 二采(关) → 三采/超分(开)：返回 s2；
    2) 三采(关, video) → 四采(开, video)：返回 s3（不再错退回 s2/s1）；
    3) 兜底（无显式 from 拓扑的老 stage_flow）：取首个启用 video 之前最后启用的阶段或最近档。
    """
    stages = _assign_slots(normalized(stage_flow))
    by_id = {s["id"]: s for s in stages if s["id"]}
    enabled_videos = [s for s in stages if s["kind"] == "video" and s["enabled"]]
    if not enabled_videos:
        return None

    # 优先按真实上游边（from）定位直接被关闭的上游阶段
    for cur in enabled_videos:
        disabled_ups = [by_id[u] for u in cur["from"] if u in by_id and not by_id[u]["enabled"]]
        if disabled_ups:
            disabled_ups.sort(key=lambda x: x["ordinal"])
            return disabled_ups[-1]["slot"]

    # 兼容无 from 字段的老 stage_flow：在首个启用 video 之前，优先看被关闭的 video，再看 latent
    first_idx = stages.index(enabled_videos[0])
    before = stages[:first_idx]
    if not before:
        return None
    before_enabled = [x for x in before if x["enabled"]]
    if before_enabled:
        return before_enabled[-1]["slot"]
    return before[-1]["slot"]
