# -*- coding: utf-8 -*-
"""
🎼 BanzhangYuE2SmartPlan —— YuE2 智能乐谱中枢
================================================================================
一个节点替代官方模板里的「YuE2GenerateABC + Switch + PreviewAny + EmptyABC +
SheetSage2AudioToABC」整块 ABC 处理逻辑。

设计（对齐 BanZhang_LoRA_VramSafe 的「单一配置 JSON」模式）：
    · 面板的全部状态（模式 / 高级采样参数 / 本地风格歌词 / 手动乐谱）
      序列化为一个 JSON，经隐藏的 config 输入传给后端，内部状态不占对外端口；
    · 高级采样参数前端默认收起（新手视图），展开后分组紧凑排列、白话悬停解释；
    · 对外只暴露 6 个真正需要连线的输入：style / lyrics / abc（forceInput，
      可不连，不连时用面板里写的值）、clip / audio_encoder / reference_audio。

六种模式（plan_mode）：
    smart        智能（默认）：接参考音频 → 翻唱转谱；没接 → 文生规划
    text_full    文生：Style + Lyrics → 旋律 + 和弦 ABC
    text_melody  文生：Style + Lyrics → 仅旋律 ABC（伴奏更自由）
    cover        翻唱：参考音频 → SheetSage2 提取旋律 ABC
    manual       手动：使用面板里编辑的 ABC
    off          直生：输出空 ABC，YuE2 自动走 off 直接演唱

输出 style / lyrics / abc / active_source。

ACE Music Flash 兼容（2026-12-12）：
    按接入 CLIP 的分词器自动分流——YuE2 走上面的原逻辑；
    AceMusicFlashTokenizer 则在本节点内一次完成官方
    「AceMusicFlashGenerateABC + TextEncodeAceMusicFlash」两节点的工作，
    额外输出 conditioning / seconds / plan（尾部追加，旧 YuE2 工作流不受影响）。
    ACE Flash v1 不支持参考音频翻唱，cover / smart+参考音频会明确报错。
"""
import json

# 内部英文枚举（禁止汉化）：主模式
PLAN_MODES = ["smart", "text_full", "text_melody", "cover", "manual", "off"]
# 翻唱转谱 / 规划粒度
SCORE_MODES = ["melody", "full"]

# 面板状态默认值（前端也有一份；config JSON 缺键时用这里兜底）
DEFAULT_CONFIG = {
    "plan_mode": "smart",
    "seed": 0,
    "max_abc_tokens": 8192,
    "abc_temperature": 0.7,
    "abc_top_p": 0.9,
    "abc_top_k": 30,
    "repetition_penalty": 1.005,
    "penalty_window": 100,
    "cover_transcribe_mode": "melody",
    "style": "",
    "lyrics": "",
    "manual_abc": "",
    # —— ACE Music Flash 专用（接 YuE2 模型时不生效）——
    "duration": 60.0,
    "loop_depth": 2,
    "music_temperature": 1.0,
    "music_top_k": 100,
    "music_top_p": 0.95,
    "music_repetition_penalty": 1.2,
    "music_penalty_window": 50,
    "plan_temperature": 1.0,
    "plan_top_k": 30,
    "plan_top_p": 0.9,
    "plan_repetition_penalty": 1.0,
    "plan_penalty_window": 0,
}


class BanzhangYuE2SmartPlan:
    """YuE2 智能乐谱中枢：一个节点收口 ABC 的全部来源。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                # 隐藏 config：承载面板全部状态 JSON（由前端面板维护）
                "config": ("STRING", {
                    "default": json.dumps(DEFAULT_CONFIG, ensure_ascii=False),
                    "tooltip": "面板状态 JSON（由前端面板维护，无需手动填写）",
                }),
            },
            "optional": {
                # 风格 / 歌词 / abc：可外部连线；未连线时回退到面板里编辑的值
                "style": ("STRING", {
                    "forceInput": True,
                    "tooltip": "可选：外部风格文本；不连则用面板内编辑的风格",
                }),
                "lyrics": ("STRING", {
                    "forceInput": True,
                    "tooltip": "可选：外部歌词文本；不连则用面板内编辑的歌词",
                }),
                "abc": ("STRING", {
                    "forceInput": True,
                    "tooltip": "可选：外部 ABC 乐谱；接入后直接采用，优先级最高",
                }),
                "clip": ("CLIP", {
                    "tooltip": "文生规划需要：来自 CheckpointLoader 的 CLIP",
                }),
                "audio_encoder": ("AUDIO_ENCODER", {
                    "tooltip": "翻唱需要：AudioEncoderLoader 加载的 sheetsage2 编码器",
                }),
                "reference_audio": ("AUDIO", {
                    "tooltip": "翻唱需要：参考歌曲，智能模式据此自动路由",
                }),
                "duration": ("FLOAT", {
                    "forceInput": True,
                    "tooltip": "可选：时长上限（秒），仅 ACE Flash 生效；不连则用面板值",
                }),
            },
        }

    # 输出顺序即右侧端口自上而下：前 4 个与旧版完全一致（旧 YuE2 工作流按序号连线不受影响），
    # 尾部追加 ACE Flash 用的 条件 / 秒数 / 计划
    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "CONDITIONING", "FLOAT", "STRING")
    RETURN_NAMES = ("style", "lyrics", "abc", "active_source", "conditioning", "seconds", "plan")
    FUNCTION = "plan"
    CATEGORY = "👨‍🏫班长/音频音乐"

    def plan(self, config, style=None, lyrics=None, abc=None, clip=None,
             audio_encoder=None, reference_audio=None, duration=None):
        # —— 解析面板配置，缺键兜底 ——
        try:
            cfg = json.loads(config) if config else {}
        except (ValueError, TypeError):
            cfg = {}
        if not isinstance(cfg, dict):
            cfg = {}

        def pick(key, caster, default):
            value = cfg.get(key, default)
            if value is None:
                return default
            try:
                return caster(value)
            except (ValueError, TypeError):
                return default

        plan_mode = pick("plan_mode", str, "smart")
        seed = pick("seed", int, 0)
        max_abc_tokens = pick("max_abc_tokens", int, 8192)
        abc_temperature = pick("abc_temperature", float, 0.7)
        abc_top_p = pick("abc_top_p", float, 0.9)
        abc_top_k = pick("abc_top_k", int, 30)
        repetition_penalty = pick("repetition_penalty", float, 1.005)
        penalty_window = pick("penalty_window", int, 100)
        cover_transcribe_mode = pick("cover_transcribe_mode", str, "melody")
        style_local = pick("style", str, "")
        lyrics_local = pick("lyrics", str, "")
        manual_abc = pick("manual_abc", str, "")

        # 外部连线优先，否则用面板本地值
        style = style if style is not None else (style_local or "")
        lyrics = lyrics if lyrics is not None else (lyrics_local or "")

        # —— ACE Music Flash 分流：按接入 CLIP 的分词器自动识别 ——
        if clip is not None and type(clip.tokenizer).__name__ == "AceMusicFlashTokenizer":
            return self._plan_ace(pick, style, lyrics, abc, clip, reference_audio, duration)

        # —— 外部 ABC 端口优先级最高：接入即直接采用，跳过内部生成 ——
        if abc is not None and str(abc).strip():
            return (style, lyrics, str(abc), "external_abc", None, 0.0, "")

        # —— 智能路由：参考音频是唯一判据 ——
        effective = plan_mode
        if plan_mode == "smart":
            effective = "cover" if reference_audio is not None else "text_full"

        # —— 文生规划：Style + Lyrics → ABC ——
        if effective in ("text_full", "text_melody"):
            if clip is None:
                raise RuntimeError(
                    "【智能乐谱中枢】文生乐谱需要 CLIP：请把 CheckpointLoader 的 "
                    "CLIP 端口接入本节点。")
            cot_mode = "full" if effective == "text_full" else "melody"
            tokens = clip.tokenize(style, lyrics=lyrics, cot=cot_mode, seed=seed,
                                   max_tokens=max_abc_tokens, penalty_window=penalty_window)
            ids = clip.generate(tokens, max_length=max_abc_tokens,
                                temperature=abc_temperature, top_p=abc_top_p, top_k=abc_top_k,
                                repetition_penalty=repetition_penalty, seed=seed)
            abc = clip.decode(ids)
            return (style, lyrics, abc, effective, None, 0.0, "")

        # —— 翻唱转谱：参考音频 → 旋律 ABC ——
        if effective == "cover":
            if reference_audio is None:
                raise RuntimeError(
                    "【智能乐谱中枢】翻唱需要参考音频：请接入 reference_audio 端口。")
            if audio_encoder is None:
                raise RuntimeError(
                    "【智能乐谱中枢】翻唱需要音频编码器：请用 AudioEncoderLoader 加载 "
                    "sheetsage2 并接入 audio_encoder 端口。")
            abc_list = audio_encoder.generate_abc(
                reference_audio["waveform"], reference_audio["sample_rate"],
                melody_only=cover_transcribe_mode == "melody")
            if not abc_list:
                raise RuntimeError("【智能乐谱中枢】参考音频转谱失败，未得到 ABC。")
            # SheetSage2 输出为列表，取第一段
            return (style, lyrics, abc_list[0], "cover", None, 0.0, "")

        # —— 手动乐谱 ——
        if effective == "manual":
            return (style, lyrics, manual_abc or "", "manual", None, 0.0, "")

        # —— 直生：空 ABC，YuE2 自动走 off ——
        return (style, lyrics, "", "off", None, 0.0, "")

    # ==========================================================================
    # ACE Music Flash 分流：一个节点内完成官方 Generate ABC + Generate Music 两步
    # ==========================================================================
    def _plan_ace(self, pick, style, lyrics, abc, clip, reference_audio, duration):
        from comfy.text_encoders.ace_music_flash import FRAMES_PER_SECOND, SAMPLING_DEFAULTS

        plan_mode = pick("plan_mode", str, "smart")
        seed = pick("seed", int, 0)
        max_abc_tokens = pick("max_abc_tokens", int, 8192)
        loop_depth = pick("loop_depth", int, 2)
        manual_abc = pick("manual_abc", str, "")
        # 时长：外部连线优先，否则面板值；ACE 上限 600 秒
        dur = float(duration) if duration is not None else pick("duration", float, 60.0)
        dur = max(0.08, min(600.0, dur))

        # ACE Flash v1 不支持参考音频翻唱：smart 接了参考音频 / 显式 cover 都明确报错
        # （外部 ABC 优先于守卫，与 YuE2 路径「外部 ABC 优先级最高」语义对齐）
        has_external_abc = abc is not None and bool(str(abc).strip())
        if not has_external_abc and (
                plan_mode == "cover" or (plan_mode == "smart" and reference_audio is not None)):
            raise RuntimeError(
                "【智能乐谱中枢】ACE Music Flash 暂不支持参考音频翻唱。"
                "请改用文生 / 手动 / 直生模式，或换回 YuE2 模型使用翻唱。")

        # 采样参数：abc 段复用中枢现有键，music / plan 段用 ACE 专用键
        def stage(name, temp, top_k, top_p, rep, win):
            return SAMPLING_DEFAULTS[name]._replace(
                temperature=temp, top_k=top_k, top_p=top_p,
                repetition_penalty=rep, penalty_window=win)

        abc_s = stage("abc",
                      pick("abc_temperature", float, 0.7), pick("abc_top_k", int, 30),
                      pick("abc_top_p", float, 0.9), pick("repetition_penalty", float, 1.005),
                      pick("penalty_window", int, 100))
        music_s = stage("music",
                        pick("music_temperature", float, 1.0), pick("music_top_k", int, 100),
                        pick("music_top_p", float, 0.95), pick("music_repetition_penalty", float, 1.2),
                        pick("music_penalty_window", int, 50))
        plan_s = stage("plan",
                       pick("plan_temperature", float, 1.0), pick("plan_top_k", int, 30),
                       pick("plan_top_p", float, 0.9), pick("plan_repetition_penalty", float, 1.0),
                       pick("plan_penalty_window", int, 0))

        # —— 第一步：确定 ABC 乐谱与 YAML 计划（外部 ABC 优先）——
        plan_text = ""
        if has_external_abc:
            abc_text, active = str(abc), "external_abc"
        elif plan_mode == "manual":
            abc_text, active = manual_abc or "", "manual"
        elif plan_mode == "off":
            abc_text, active = "", "off"
        else:
            # smart / text_full / text_melody → 文生写谱（ACE 无仅旋律粒度，统一 full）
            sampling = {"abc": abc_s, "plan": plan_s}
            tokens = clip.tokenize(style, lyrics=lyrics, duration=dur, seed=seed,
                                   plan="", sampling=sampling, loop_depth=loop_depth)
            ids = clip.generate(tokens, max_length=max_abc_tokens,
                                temperature=abc_s.temperature, top_k=abc_s.top_k,
                                top_p=abc_s.top_p, repetition_penalty=abc_s.repetition_penalty,
                                seed=seed)
            decoded = clip.decode(ids, skip_special_tokens=False)
            # 官方拆法（nodes_ace.py:185）：思考段以 </abc> 收尾，乐谱段以 <abc> 开头
            if "</think>\n<abc>\n" not in decoded:
                raise RuntimeError(
                    "【智能乐谱中枢】ACE 写谱输出缺少乐谱分段标记（可能被截断）。"
                    "请重试，或在中枢面板调大「ABC token 上限」。")
            plan_text, abc_text = decoded.split("</think>\n<abc>\n", 1)
            abc_text = abc_text.removesuffix("</abc>")
            plan_text = plan_text.removeprefix("<think>").strip()
            active = "text_full"

        # —— 第二步：文本 + 乐谱 → 音频条件与真实秒数 ——
        sampling = {"music": music_s, "plan": plan_s, "abc": abc_s}
        tokens = clip.tokenize(style, lyrics=lyrics, duration=dur, seed=seed,
                               plan=plan_text, use_abc=False, abc=abc_text,
                               sampling=sampling, loop_depth=loop_depth)
        conditioning = clip.encode_from_tokens_scheduled(tokens)
        seconds = conditioning[0][1]["audio_codes"].shape[-1] / FRAMES_PER_SECOND
        return (style, lyrics, abc_text, active, conditioning, float(seconds), plan_text)


NODE_CLASS_MAPPINGS = {
    "BanzhangYuE2SmartPlan": BanzhangYuE2SmartPlan,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BanzhangYuE2SmartPlan": "🎼 YuE2 智能乐谱中枢",
}
