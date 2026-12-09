import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const ID = "BanZhang_H3MultiCharacterSwap";
const RUN_STAGE = "执行替换";
const COLORS = { 1: "#ff453a", 2: "#0a84ff", 3: "#30d158", lock: "#ffd60a" };
const SLOT_TITLES = { 1: "红色 · 角色 1", 2: "蓝色 · 角色 2", 3: "绿色 · 角色 3" };
const SLOT_NAMES = { 1: "红色 · 角色 1", 2: "蓝色 · 角色 2", 3: "绿色 · 角色 3", lock: "保护区域" };
const LABELS = {
    source_frames: "原始视频帧",
    sam3_model: "SAM3 模型",
    sam3_clip: "SAM3 CLIP",
    h3_clip: "H3 CLIP",
    video_vae: "视频 VAE",
    audio_vae: "音频 VAE",
    picture_1: "参考图1 · 红",
    picture_2: "参考图2 · 蓝",
    picture_3: "参考图3 · 绿",
    normals: "法线图",
    pose_keypoint: "骨骼关键点",
    pose_backend: "骨骼来源",
    ref_image_size: "参考图精度",
    ref_encode_mode: "编码加速",
    source_audio: "原始音频",
    shot_manifest: "分镜清单",
    guide_mode: "引导方式",
    fps: "帧率",
    threshold: "检测阈值",
    strip_frames: "关键帧数量",
    normal_convention: "法线坐标约定",
    selection: "人物绑定数据",
};

const POSE_SOURCES = ["自动", "DWPose · SAM ROI", "RTMW Lightweight · SAM ROI", "RTMW Balanced · SAM ROI", "外接 DWPose"];

const PERSON_SVG =
    '<svg viewBox="0 0 32 40" aria-hidden="true">' +
    '<circle cx="16" cy="9" r="6" fill="currentColor"/>' +
    '<path d="M8 18Q16 13 24 18L29 28H23L22 39H17L16 29L14 39H9L9 28H3Z" fill="currentColor" opacity=".82"/>' +
    "</svg>";

const DEFAULT_WIDTH = 490;

const css = document.createElement("link");
css.rel = "stylesheet";
css.href = new URL("./banzhang_h3_multi_swap.css", import.meta.url).href;
if (!document.querySelector("link[data-bzms-style]")) {
    css.dataset.bzmsStyle = "1";
    document.head.append(css);
}

function el(tag, cls = "", text = "") {
    const item = document.createElement(tag);
    if (cls) item.className = cls;
    if (text) item.textContent = text;
    return item;
}

function btn(text, fn, cls = "") {
    const b = el("button", cls, text);
    b.type = "button";
    b.onclick = fn;
    return b;
}

function viewURL(file) {
    return api.apiURL(
        "/view?" +
            new URLSearchParams({
                filename: file.filename,
                subfolder: file.subfolder || "",
                type: file.type || "temp",
            })
    );
}

function loadImage(url) {
    return new Promise((resolve, reject) => {
        const img = new Image();
        img.onload = () => resolve(img);
        img.onerror = reject;
        img.src = url;
    });
}

function readState(widget) {
    try {
        return JSON.parse(widget.value || "{}");
    } catch {
        return {};
    }
}

function writeState(widget, state) {
    widget.value = JSON.stringify(state);
    widget.callback?.(widget.value);
    app.graph?.setDirtyCanvas?.(true, true);
}

function formatTimecode(frame, fps) {
    const rate = Number(fps) > 0 ? Number(fps) : 24;
    const sec = Math.max(0, frame) / rate;
    const m = Math.floor(sec / 60);
    const s = (sec % 60).toFixed(2).padStart(5, "0");
    return `${String(m).padStart(2, "0")}:${s}`;
}

function hideNativeWidget(w) {
    if (!w) return;
    w.hidden = true;
    if (w.options) w.options.hidden = true;
    w.computeSize = () => [0, -4];
    w.draw = () => {};
    w.mouse = () => false;
}

class Studio {
    constructor(node) {
        this.node = node;
        this.selection = node.widgets?.find((w) => w.name === "selection");
        this.stage = node.widgets?.find((w) => w.name === "stage");
        this.mode = node.widgets?.find((w) => w.name === "guide_mode");
        this.fpsWidget = node.widgets?.find((w) => w.name === "fps");
        this.normWidget = node.widgets?.find((w) => w.name === "normal_convention");
        this.detectionWidgets = node.widgets?.filter((w) => w.name === "threshold" || w.name === "strip_frames") || [];
        if (!this.selection || !this.stage || !this.mode) {
            throw new Error("多角色节点基础控件未注册");
        }
        for (const i of node.inputs || []) {
            if (LABELS[i.name]) i.label = LABELS[i.name];
        }
        for (const w of node.widgets || []) {
            if (LABELS[w.name]) w.label = LABELS[w.name];
        }

        this.root = el("div", "bzms-studio");
        this.data = null;
        this.frame = 0;
        this.active = "1";
        this.tab = "source";
        this.point = false;
        this.serial = 0;
        this.busy = false;
        this.pendingPromptId = null;
        this.masks = [];
        this.playing = false;
        this.timer = null;
        this.disposed = false;
        this.uploading = false;
        this.dialog = null;
        this.resizeObserver = null;
        this.poseBackend = node.widgets?.find((w) => w.name === "pose_backend")
            || node.addWidget?.("combo", "pose_backend", POSE_SOURCES[0], undefined, { values: POSE_SOURCES });
        this.fitRaf = null;
        this.thumbCache = new Map();
        this.thumbPending = new Set();

        this.build();
        this.bindApiEvents();
    }

    bindApiEvents() {
        this.statusListener = (e) => {
            if (String(e.detail?.node) !== String(this.node.id)) return;
            this.busy = true;
            this.root.classList.add("bzms-busy");
            const p = e.detail.progress;
            this.progress.value = Number.isFinite(p) ? Math.round(p * 100) : this.progress.value;
            const raw = String(e.detail?.text || "");
            let label = "正在处理人物追踪";
            if (/segmenting/.test(raw)) label = "正在分割候选人物";
            else if (/tracking/.test(raw)) label = "正在逐帧追踪";
            else if (/drawing/.test(raw)) label = "正在绘制骨骼引导";
            else if (/timeline/.test(raw)) label = "正在生成时间轴预览";
            else if (/done/.test(raw)) label = "人物处理完成，正在整理结果";
            this.setStatus(label + (Number.isFinite(p) ? ` · ${Math.round(p * 100)}%` : ""));
        };

        this.executingListener = (e) => {
            if (!this.busy) return;
            const d = e.detail;
            if (d && typeof d === "object" && d.prompt_id && !this.pendingPromptId) {
                if (String(d.node) === String(this.node.id)) {
                    this.pendingPromptId = d.prompt_id;
                }
            }
        };

        this.cachedListener = (e) => {
            const d = e.detail;
            if (this.busy && !this.pendingPromptId && d?.nodes?.map(String).includes(String(this.node.id))) {
                this.pendingPromptId = d.prompt_id;
            }
        };

        this.errorListener = (e) => {
            if (!this.busy) return;
            const d = e.detail || {};
            if (this.pendingPromptId && d.prompt_id && d.prompt_id !== this.pendingPromptId) return;
            if (d.node_id && String(d.node_id) !== String(this.node.id) && !this.pendingPromptId) return;
            this.finishRun();
            const msg = d.exception_message ? String(d.exception_message).split("\n")[0] : "";
            this.setStatus(msg ? `运行失败：${msg}` : "运行未完成，请查看 ComfyUI 错误详情后重试。", true);
        };

        this.successListener = (e) => {
            if (!this.busy) return;
            const d = e.detail || {};
            if (!this.pendingPromptId || d.prompt_id !== this.pendingPromptId) return;
            this.finishRun();
            this.setStatus("替换流程已完成。");
        };

        api.addEventListener("bfs_vsegpick_status", this.statusListener);
        api.addEventListener("executing", this.executingListener);
        api.addEventListener("execution_cached", this.cachedListener);
        api.addEventListener("execution_error", this.errorListener);
        api.addEventListener("execution_interrupted", this.errorListener);
        api.addEventListener("execution_success", this.successListener);
    }

    getFPS() {
        const v = Number(this.fpsWidget?.value);
        return Number.isFinite(v) && v > 0 ? v : 24;
    }

    setStatus(text, error = false) {
        this.status.textContent = text;
        this.status.classList.toggle("bzms-error", error);
    }

    build() {
        // 1. 顶部精简标题栏
        const header = el("div", "bzms-heading");
        const logo = el("div", "bzms-logo", "H3");
        const titleWrap = el("div", "bzms-title");
        titleWrap.append(el("h1", "", "H3 多角色替换"), el("small", "", "CHARACTER STUDIO"));
        const right = el("div", "bzms-head-right");
        right.append(btn("独立窗口", () => this.openDialog(), "bzms-popout"));
        header.append(logo, titleWrap, right);
        this.root.append(header);

        // 3. 预览卡片（画布 + 播放条 + 滑条 + 帧信息）
        const previewBox = el("div", "bzms-preview");
        previewBox.tabIndex = 0;
        previewBox.addEventListener("keydown", (e) => {
            if (!this.data) return;
            if (e.key === " ") {
                e.preventDefault();
                e.stopPropagation();
                this.togglePlay();
            } else if (e.key === "ArrowLeft") {
                e.preventDefault();
                e.stopPropagation();
                this.move(-1);
            } else if (e.key === "ArrowRight") {
                e.preventDefault();
                e.stopPropagation();
                this.move(1);
            }
        });

        this.viewport = el("div", "bzms-viewport");
        this.canvas = el("canvas", "bzms-canvas");
        this.canvas.width = 640;
        this.canvas.height = 360;
        this.canvas.setAttribute("aria-label", "原视频人物选择预览");
        this.canvas.onclick = (e) => this.pick(e);
        this.overlayTag = el("span", "bzms-overlay-tag", "等待素材");
        this.viewport.append(this.canvas, this.overlayTag);

        const transport = el("div", "bzms-transport");
        this.prevBtn = btn("|◀", () => this.move(-1));
        this.prevBtn.setAttribute("aria-label", "上一帧");
        this.playBtn = btn("▶ 播放", () => this.togglePlay());
        this.playBtn.setAttribute("aria-label", "播放或暂停预览");
        this.nextBtn = btn("▶|", () => this.move(1));
        this.nextBtn.setAttribute("aria-label", "下一帧");
        this.frameLabel = el("small", "", "00:00.00 / 00:00.00");
        transport.append(this.prevBtn, this.playBtn, this.nextBtn, el("div", "bzms-spacer"), this.frameLabel);

        this.scrubber = el("input", "bzms-range");
        Object.assign(this.scrubber, { type: "range", min: 0, max: 0, value: 0, disabled: true });
        this.scrubber.setAttribute("aria-label", "视频时间轴");
        this.scrubber.oninput = () => {
            this.pause();
            this.frame = Number(this.scrubber.value);
            this.render();
        };

        const metaBar = el("div", "bzms-meta-bar");
        this.metaLeft = el("small", "", "连接视频与 SAM3 后识别");
        this.metaRight = el("small", "", "候选：0");
        metaBar.append(this.metaLeft, this.metaRight);

        previewBox.append(this.viewport, transport, this.scrubber, metaBar);
        this.root.append(previewBox);

        // 动态提示/候选区（无数据时不占多余高度）
        this.frameHint = el("div", "bzms-hint");
        this.objectList = el("div", "bzms-objects");
        this.lost = el("div", "bzms-lost");
        this.root.append(this.frameHint, this.objectList, this.lost);

        // 4. 角色绑定区（标题 + 精简工具按钮同一行）
        const secHead = el("div", "bzms-sec-head");
        secHead.append(el("span", "", "角色绑定"));
        const tools = el("div", "bzms-tools");
        this.pointBtn = btn("补漏", () => {
            this.pause();
            if (this.data) this.tab = "track";
            this.point = !this.point;
            this.pointBtn.classList.toggle("active", this.point);
            this.pointBtn.textContent = this.point ? "补漏中" : "补漏";
            this.render();
        });
        this.pointBtn.title = "点选补漏：开启后点击画面人物补充遗漏目标";
        this.lockBtn = btn("保护区", () => {
            if (this.mode.value === "骨骼引导") return;
            this.active = this.active === "lock" ? "1" : "lock";
            if (this.data) this.tab = "track";
            this.render();
        });
        this.lockBtn.title = "保护区域（仅法线引导有效）";
        this.bindingTools = [
            this.pointBtn,
            this.lockBtn,
            btn("清本帧", () => this.clearFrame()),
            btn("清空", () => this.clearAll())
        ];
        tools.append(...this.bindingTools);
        secHead.append(tools);
        this.root.append(secHead);

        this.cards = el("div", "bzms-cards");
        this.root.append(this.cards);

        // 5. 引导方式和参数
        const settingsCard = el("div", "bzms-settings-card");

        // 行 1：引导模式分段控件（单人直出 / 法线引导 / 骨骼引导）+ 保留原音 Apple Toggle
        const modeRow = el("div", "bzms-row-mode");
        this.modeBar = el("div", "bzms-segments");
        for (const [val, text] of [
            ["单人直出", "单人直出"],
            ["法线引导", "法线多人"],
            ["骨骼引导", "骨骼多人"],
        ]) {
            const b = btn(text, () => {
                if (this.busy || this.uploading || this.mode.value === val) return;
                this.mode.value = val;
                this.mode.callback?.(val);
                if (val !== "法线引导" && this.active === "lock") this.active = "1";
                this.invalidate();
                this.syncControls();
                this.renderCards();
                this.scheduleFit();
            });
            b.dataset.mode = val;
            this.modeBar.append(b);
        }
        const driveWrap = el("label", "bzms-toggle-wrap");
        driveWrap.title = "从本段首帧用原声引导口型（需连接音频 VAE 与原始音频）";
        driveWrap.append(el("span", "", "音频驱动"));
        this.driveCheck = el("input", "bzms-switch");
        this.driveCheck.type = "checkbox";
        this.driveCheck.onchange = () => {
            const st = readState(this.selection);
            st.audio_drive = this.driveCheck.checked;
            writeState(this.selection, st);
            this.setStatus(this.driveCheck.checked ? "已开启音频驱动对口型（请确认已连接音频 VAE 与原始音频）。" : "已关闭音频驱动。");
        };
        driveWrap.append(this.driveCheck);

        modeRow.append(this.modeBar, driveWrap);
        settingsCard.append(modeRow);

        if (this.poseBackend) {
            this.poseRow = el("label", "bzms-param-cell bzms-pose-source");
            this.poseRow.append(el("span", "", "骨骼来源"));
            this.poseSelect = el("select");
            this.poseSelect.addEventListener("keydown", (event) => event.stopPropagation());
            const values = this.poseBackend.options?.values;
            this.poseOptions = Array.isArray(values) && values.length ? values : POSE_SOURCES;
            for (const value of this.poseOptions) {
                const option = el("option", "", value === "自动" ? "自动（优先 DWPose · SAM ROI）" : value);
                option.value = value;
                this.poseSelect.append(option);
            }
            this.poseSelect.onchange = () => {
                this.poseBackend.value = this.poseSelect.value;
                this.poseBackend.callback?.(this.poseBackend.value);
                this.invalidate();
            };
            this.poseRow.append(this.poseSelect);
            settingsCard.append(this.poseRow);
        }

        const detCell = el("label", "bzms-param-cell");
        detCell.title = "SAM3 检测目标词：默认 person，换物品可填 staff / car / dog 等英文词";
        detCell.append(el("span", "", "检测目标"));
        this.detectPromptInput = el("input");
        this.detectPromptInput.type = "text";
        this.detectPromptInput.placeholder = "person";
        this.detectPromptInput.onchange = () => {
            const st = readState(this.selection);
            st.detect_prompt = this.detectPromptInput.value.trim() || "person";
            writeState(this.selection, st);
            this.invalidate();
        };
        detCell.append(this.detectPromptInput);
        settingsCard.append(detCell);

        // 行 3：自定义提示词（留空自动换人；填写后支持无参考图纯提示词替换物品/角色）
        this.customPromptInput = el("textarea", "bzms-prompt-input");
        this.customPromptInput.placeholder = "自定义提示词（留空自动换人；填写后可不传参考图直接替换物品或角色）";
        this.customPromptInput.addEventListener("keydown", (e) => e.stopPropagation());
        this.customPromptInput.onchange = () => {
            const st = readState(this.selection);
            st.custom_prompt = this.customPromptInput.value.trim();
            writeState(this.selection, st);
        };
        settingsCard.append(this.customPromptInput);
        this.root.append(settingsCard);

        // 6. 底部极简单主按钮（自动按当前状态执行识别或生成，并在预览窗实时显示）
        const actions = el("div", "bzms-actions");
        this.buildBtn = btn("开始识别人物", () => this.runSmart(), "bzms-primary");
        actions.append(this.buildBtn);
        this.root.append(actions);

        this.progress = el("progress", "bzms-progress");
        this.progress.max = 100;
        this.progress.value = 0;

        const statusBar = el("div", "bzms-status-bar");
        this.status = el("div", "bzms-status", "就绪 · 连接视频与模型后点击「识别人物」");
        const unlock = btn(
            "重置状态",
            () => {
                this.finishRun();
                this.setStatus("状态已重置，请确认队列空闲后再试。");
            },
            "bzms-unlock"
        );
        statusBar.append(this.status, unlock);
        this.root.append(this.progress, statusBar);

        this.setTransportEnabled(false);
        this.renderCards();
        this.syncControls();
        this.drawPlaceholder("连接视频与 SAM3 后点击「识别人物」");
    }

    setTransportEnabled(enabled) {
        this.prevBtn.disabled = !enabled;
        this.playBtn.disabled = !enabled;
        this.nextBtn.disabled = !enabled;
        this.scrubber.disabled = !enabled;
    }

    measureContentHeight() {
        const h = this.root.scrollHeight || 0;
        return Math.max(660, Math.min(1180, h > 200 ? h + 6 : 720));
    }

    mount() {
        if (typeof this.node.addDOMWidget === "function") {
            try {
                const dom = this.node.addDOMWidget("bzms_panel", "custom", this.root, {
                    serialize: false,
                    hideOnZoom: false,
                    getMinHeight: () => this.measureContentHeight(),
                    getMaxHeight: () => 1240,
                    getHeight: () => this.measureContentHeight(),
                });
                dom.serialize = false;
                dom.computeSize = (width) => [Math.max(DEFAULT_WIDTH, width || DEFAULT_WIDTH), this.measureContentHeight()];
                this.dom = dom;
            } catch (e) {
                console.error("[H3 多角色替换] DOM 挂载失败", e);
                this.setStatus("内嵌面板无法挂载，请点击独立窗口。", true);
            }
        }

        if (this.dom) {
            for (const w of [
                this.selection,
                this.stage,
                this.mode,
                this.fpsWidget,
                this.normWidget,
                this.poseBackend,
                ...this.detectionWidgets,
            ]) {
                hideNativeWidget(w);
            }
        }

        const n = this.node;
        n.properties ||= {};
        if (!Number.isFinite(n.properties._bzms_w) || n.properties._bzms_w < DEFAULT_WIDTH) {
            n.properties._bzms_w = Math.max(DEFAULT_WIDTH, n.size?.[0] || DEFAULT_WIDTH);
        }
        const origResize = n.onResize;
        n.onResize = function (size) {
            if (origResize) origResize.apply(this, arguments);
            if (this._bzms_fixingW) return;
            const userDragging = app.canvas?.resizing_node === this;
            if (userDragging) {
                this.properties._bzms_w = Math.max(DEFAULT_WIDTH, Math.round(size[0]));
            } else if (Number.isFinite(this.properties._bzms_w) && Math.abs(size[0] - this.properties._bzms_w) > 2) {
                this._bzms_fixingW = true;
                try {
                    this.setSize([this.properties._bzms_w, size[1]]);
                } finally {
                    this._bzms_fixingW = false;
                }
            }
        };

        if (typeof ResizeObserver === "function") {
            this.resizeObserver = new ResizeObserver(() => {
                if (!this.disposed && !this.dialog?.open) this.scheduleFit();
            });
            this.resizeObserver.observe(this.root);
        }
        this.restorePreview();
        this.scheduleFit();
    }

    restorePreview() {
        const cached = this.node.properties?._bzms_preview;
        if (!cached || !Array.isArray(cached.panels) || !(cached.count > 0)) return;
        this.data = cached;
        this.frame = Math.min(this.frame, Math.max(0, cached.count - 1));
        this.scrubber.max = Math.max(0, cached.count - 1);
        this.scrubber.value = this.frame;
        this.setTransportEnabled(true);
        this.tab = this.mode.value === "单人直出" || cached.mode === "单人直出"
            ? "source"
            : cached.stage === "识别人物" ? "track" : cached.guide_sequence ? "guide" : "source";
        this.render();
    }

    scheduleFit() {
        if (this.fitRaf || this.disposed) return;
        this.fitRaf = requestAnimationFrame(() => {
            this.fitRaf = null;
            if (!this.disposed) this.fit();
        });
    }

    fit() {
        const n = this.node;
        if (!n?.size || !n?.setSize) return;
        const targetW = Math.max(DEFAULT_WIDTH, n.properties?._bzms_w || n.size[0] || DEFAULT_WIDTH);
        const computed = n.computeSize?.() || [targetW, this.measureContentHeight() + 240];
        const targetH = Math.max(computed[1] || 0, this.measureContentHeight() + 215);
        if (Math.abs(n.size[0] - targetW) > 2 || Math.abs(n.size[1] - targetH) > 4) {
            n._bzms_fixingW = true;
            try {
                n.setSize([targetW, targetH]);
            } finally {
                n._bzms_fixingW = false;
            }
        }
        app.graph?.setDirtyCanvas?.(true, true);
    }

    openDialog() {
        if (this.dialog?.open) return;
        const dialog = el("dialog", "bzms-dialog");
        const close = btn("关闭工作室", () => dialog.close());
        const parent = this.root.parentNode;
        const placeholder = el("div", "bzms-hint", "已在独立窗口打开，关闭后自动归还。");
        if (parent) parent.insertBefore(placeholder, this.root);
        dialog.append(close, this.root);
        document.body.append(dialog);
        this.dialog = dialog;
        dialog.addEventListener("close", () => {
            this.pause();
            if (placeholder.parentNode) {
                placeholder.parentNode.insertBefore(this.root, placeholder);
                placeholder.remove();
            } else if (parent?.isConnected) {
                parent.append(this.root);
            }
            dialog.remove();
            this.dialog = null;
            this.scheduleFit();
        });
        dialog.showModal();
    }

    syncControls() {
        for (const b of this.modeBar.children) {
            b.classList.toggle("active", b.dataset.mode === this.mode.value);
        }
        const isSingle = this.mode.value === "单人直出";
        this.root.classList.toggle("bzms-single-mode", isSingle);
        for (const button of this.bindingTools) button.disabled = isSingle;
        if (isSingle) {
            this.active = "1";
            this.point = false;
            this.pointBtn.classList.remove("active");
            this.pointBtn.textContent = "补漏";
        }
        if (!this.data) this.metaLeft.textContent = isSingle ? "接入视频与参考图 1，或填写自定义提示词" : "连接视频与 SAM3 后识别";
        this.lockBtn.disabled = this.mode.value !== "法线引导";
        if (this.poseRow) {
            this.poseRow.hidden = this.mode.value !== "骨骼引导";
            this.poseSelect.value = this.poseBackend.value || this.poseOptions[0];
        }
        this._updatePrimaryLabel();
        const st = readState(this.selection);
        if (this.driveCheck) this.driveCheck.checked = Boolean(st.audio_drive);
        if (this.detectPromptInput) this.detectPromptInput.value = st.detect_prompt || "person";
        if (this.customPromptInput) this.customPromptInput.value = st.custom_prompt || "";
    }

    boundSlots(state = readState(this.selection)) {
        return ["1", "2", "3"].filter((key) => this._firstBoundId(state, key));
    }

    _updatePrimaryLabel() {
        if (!this.buildBtn) return;
        if (this.mode.value === "单人直出") {
            this.buildBtn.textContent = "开始单人替换";
        } else if (!this.data || !this.boundSlots().length) {
            this.buildBtn.textContent = "识别人物";
        } else {
            this.buildBtn.textContent = "执行替换";
        }
    }

    runSmart() {
        if (this.mode.value === "单人直出") {
            this.run(RUN_STAGE);
        } else if (!this.data || !this.boundSlots().length) {
            this.run("识别人物");
        } else {
            this.run(RUN_STAGE);
        }
    }

    invalidate() {
        const st = readState(this.selection);
        st.approval = "";
        writeState(this.selection, st);
        this.pause();
        if (this.data) this.tab = this.mode.value === "单人直出" ? "source" : "track";
        this.render();
        this.setStatus("设置已更新。");
    }

    sequenceURL(seq, frame) {
        return seq && frame < seq.count
            ? viewURL({ filename: String(frame).padStart(6, "0") + ".jpg", subfolder: seq.subfolder, type: seq.type })
            : null;
    }

    pause() {
        this.playing = false;
        clearTimeout(this.timer);
        if (this.playBtn) this.playBtn.textContent = "▶ 播放";
    }

    togglePlay() {
        if (this.playing) {
            this.pause();
            this.render();
            return;
        }
        if (!this.data) {
            this.setStatus("请先识别人物。", true);
            return;
        }
        if (this.tab === "guide" && !this.data.guide_sequence) {
            this.setStatus("引导预览尚未生成。", true);
            return;
        }
        this.playing = true;
        this.playBtn.textContent = "Ⅱ 暂停";
        const fps = this.getFPS();
        const tick = async () => {
            if (!this.playing || this.disposed) return;
            const start = performance.now();
            this.frame = (this.frame + 1) % this.data.count;
            await this.render();
            if (this.playing) {
                this.timer = setTimeout(tick, Math.max(0, 1000 / fps - (performance.now() - start)));
            }
        };
        tick();
    }

    async upload(key, file) {
        if (!file || this.busy || this.uploading) return;
        if (this.mode.value === "单人直出" && key !== "1") return;
        const port = this.node.inputs?.find((x) => x.name === `picture_${key}`);
        if (port?.link != null) {
            this.setStatus("已连接外部参考图，请先断开连线再上传。", true);
            return;
        }
        this.uploading = true;
        this.setStatus("正在上传参考图…");
        try {
            const form = new FormData();
            form.append("image", file, file.name);
            form.append("type", "input");
            form.append("subfolder", "bz_h3_multiswap");
            const response = await api.fetchApi("/upload/image", { method: "POST", body: form });
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            const result = await response.json();
            if (
                result.subfolder !== "bz_h3_multiswap" ||
                result.type !== "input" ||
                typeof result.name !== "string" ||
                /[\\/]/.test(result.name)
            ) {
                throw new Error("上传返回路径不正确");
            }
            const st = readState(this.selection);
            st.uploads ||= {};
            st.uploads[key] = result.name;
            st.approval = "";
            writeState(this.selection, st);
            this.renderCards();
            this.setStatus("参考图已上传。");
        } catch (e) {
            this.setStatus(`上传失败：${e.message || e}`, true);
        } finally {
            this.uploading = false;
        }
    }

    move(dir) {
        this.pause();
        if (this.data) {
            this.frame = Math.max(0, Math.min(this.data.count - 1, this.frame + dir));
            this.render();
        }
    }

    clearFrame() {
        if (this.busy) return;
        const s = readState(this.selection);
        if (!s.frames) return;
        delete s.frames[String(this.frame)];
        s.approval = "";
        writeState(this.selection, s);
        this.active = ["1", "2", "3"].find((key) => !this._firstBoundId(s, key)) || "1";
        this.tab = "track";
        this.render();
        this.setStatus("此帧绑定已清除。");
    }

    clearAll() {
        if (this.busy) return;
        const s = readState(this.selection);
        if (!window.confirm("清空所有人物绑定？")) return;
        s.frames = {};
        s.approval = "";
        writeState(this.selection, s);
        this.active = "1";
        this.tab = "track";
        this.render();
        this.setStatus("绑定已清空。");
    }

    addFrame() {
        if (this.busy) return;
        const s = readState(this.selection);
        if (!s.source_key) return;
        s.frames ||= {};
        s.frames[String(this.frame)] ||= {};
        s.approval = "";
        writeState(this.selection, s);
        this.run("识别人物");
    }

    bind(id, point = null) {
        if (this.busy || this.playing || !this.data) return;
        const s = readState(this.selection);
        if (s.source_key !== this.data.state.source_key) return;
        const before = this.boundSlots(s);
        const key = this.active;
        s.frames ||= {};
        const f = (s.frames[String(this.frame)] ||= {});
        const assigned = id && Object.keys(f).find((slot) => f[slot].selected?.includes(id));
        if (assigned && assigned !== key) {
            this.setStatus(`该目标已绑定到 ${SLOT_NAMES[assigned]}。`);
            return;
        }
        const slot = (f[key] ||= { selected: [], added: [], next: 1 });
        if (point) {
            id = `p${Date.now()}`;
            slot.added ||= [];
            slot.added.push({ id, points: [{ x: point.x, y: point.y, label: 1 }] });
        }
        const exists = slot.selected.includes(id);
        if (exists) slot.selected = slot.selected.filter((x) => x !== id);
        else slot.selected.push(id);
        const after = this.boundSlots(s);
        if (point) {
            this.point = false;
            this.pointBtn.classList.remove("active");
            this.pointBtn.textContent = "补漏";
        } else if (key !== "lock" && !exists && !before.includes(key)) {
            this.active = ["1", "2", "3"].find((slot) => !after.includes(slot)) || key;
        }
        s.approval = "";
        writeState(this.selection, s);
        this.tab = "track";
        this.render();
        if (point) {
            this.run("识别人物");
        } else if (before.length < 3 && after.length === 3) {
            const refs = after.map((slot) => Boolean(s.uploads?.[slot] || this.node.inputs?.some(
                (input) => input.name === `picture_${slot}` && input.link != null
            )));
            if (refs.every(Boolean) || (!refs.some(Boolean) && s.custom_prompt?.trim())) {
                this.run(RUN_STAGE);
            } else {
                this.setStatus("三个角色已绑定，请补齐对应参考图后执行替换。");
            }
        } else {
            this.setStatus(exists ? `已取消 ${SLOT_NAMES[key]} 的选中目标。` : `已绑定 ${SLOT_NAMES[key]}。`);
        }
    }

    setStage(stage) {
        this.stage.value = stage;
        this.stage.callback?.(stage);
    }

    finishRun() {
        this.busy = false;
        this.pendingPromptId = null;
        this.root.classList.remove("bzms-busy");
        this.setStage("识别人物");
    }

    async run(stage) {
        if (this.busy || this.uploading) return;
        this.pause();
        this.setStage(stage);
        this.busy = true;
        this.pendingPromptId = null;
        this.root.classList.add("bzms-busy");
        this.progress.value = 0;
        this.setStatus({
            "识别人物": "正在识别人物…",
            [RUN_STAGE]: this.mode.value === "单人直出" ? "正在编码原片并构建单人替换条件…" : "正在生成引导并构建替换条件…",
        }[stage]);
        try {
            const result = await app.queuePrompt(0, 1, stage === "识别人物" ? [String(this.node.id)] : undefined);
            if (result === false) throw new Error("队列提交未通过校验");
        } catch (e) {
            this.finishRun();
            this.setStatus(`提交失败：${e.message || e}`, true);
        }
    }

    receive(data) {
        if (!data || !Array.isArray(data.panels)) return;
        this.data = data;
        // 持久化临时预览索引和缩略图，刷新后恢复画面。
        this.node.properties ||= {};
        this.node.properties._bzms_preview = {
            panels: data.panels,
            indices: data.indices,
            count: data.count,
            timeline: data.timeline || [],
            lost: data.lost || [],
            cuts: data.cuts || [],
            subject_thumbs: data.subject_thumbs || {},
            state: data.state,
            stage: data.stage,
            mode: data.mode,
            source_sequence: data.source_sequence || null,
            guide_sequence: data.guide_sequence || null,
        };
        if (data.mode !== "单人直出" && !data.shot?.inherited) writeState(this.selection, data.state);
        if (data.shot?.needs_binding) {
            const slicer = this.node.graph?.getNodeById?.(data.shot.slicer_node_id);
            const index = slicer?.widgets?.find((widget) => widget.name === "🎯 当前段落");
            if (index) {
                index.value = data.shot.index;
                index.callback?.(index.value);
            }
        }
        const detected = data.stage === "识别人物";
        this.frame = Math.min(this.frame, Math.max(0, data.count - 1));
        if (detected) {
            this.active = ["1", "2", "3"].find((key) => !this._firstBoundId(data.state, key)) || "1";
            const first = data.panels.findIndex((panel) => panel.objects?.length);
            if (first >= 0 && !data.panels[data.indices.indexOf(this.frame)]?.objects?.length) {
                this.frame = data.indices[first];
            }
        }
        this.scrubber.max = Math.max(0, data.count - 1);
        this.scrubber.value = this.frame;
        this.setTransportEnabled(data.count > 0);
        this.pause();
        this.tab = data.mode === "单人直出" ? "source" : detected ? "track" : "guide";
        this.progress.value = 100;
        if (detected || data.stage === "预览引导") this.finishRun();
        else this.setStage("识别人物");
        this.syncControls();
        this.render();
        this.scheduleFit();
        this.setStatus(
            data.mode === "单人直出"
                ? "单人替换条件已就绪 · 等待下游采样完成"
                : data.shot?.reentry && data.shot.reentry !== "review"
                ? `第 ${data.shot.index}/${data.shot.total} 段已自动找回角色 · 引导已显示`
                : data.shot?.needs_binding
                ? `第 ${data.shot.index}/${data.shot.total} 段需要重新点选人物，绑定后可继续。`
                : data.shot?.inherited
                ? `第 ${data.shot.index}/${data.shot.total} 段已接续人物 · 引导已显示`
                : detected
                ? (this.boundSlots().length ? "识别完成 · 可继续点选或执行替换" : "识别完成 · 点击画面中的目标人物")
                : data.stage === "预览引导"
                ? "引导已就绪"
                : "引导已显示 · 等待下游采样完成"
        );
    }

    _getLinkedOriginNode(key) {
        let port = this.node.inputs?.find((x) => x.name === `picture_${key}`);
        const graph = this.node.graph || app.graph;
        const seen = new Set();
        while (port?.link != null && !seen.has(port.link)) {
            seen.add(port.link);
            const link = graph?.getLink?.(port.link) || graph?.links?.[port.link];
            const origin = link && graph?.getNodeById?.(link.origin_id);
            if (!origin) return null;

            const type = origin.comfyClass || origin.type;
            const imageInputs = (origin.inputs || []).filter((input) => input.type === "IMAGE");
            if (type === "BanZhang_BEN3_RMBG") {
                // 三路独立，未接入的槽位不能借用旁边角色的图片。
                const inputName = [ "🖼️ 图像1", "🖼️ 图像2", "🖼️ 图像3" ][link.origin_slot];
                port = imageInputs.find((input) => input.name === inputName);
            } else if (type === "Reroute") {
                port = origin.inputs?.[0];
            } else {
                const preview = origin.imgs?.[0];
                if (origin.widgets?.some((w) => w.name === "image" && typeof w.value === "string" && w.value)
                    || (preview?.complete && (preview.naturalWidth || preview.width))) return origin;
                // 缩放、裁剪等只有一个图像输入时才能确定来源。
                port = imageInputs.length === 1 ? imageInputs[0] : null;
            }
        }
        return null;
    }

    _toThumbDataURL(img, maxSide = 128) {
        const iw = img.naturalWidth || img.width || 0;
        const ih = img.naturalHeight || img.height || 0;
        if (!iw || !ih) return null;
        const scale = Math.min(1, maxSide / Math.max(iw, ih));
        const cw = Math.max(1, Math.round(iw * scale));
        const ch = Math.max(1, Math.round(ih * scale));
        const c = el("canvas");
        c.width = cw;
        c.height = ch;
        c.getContext("2d").drawImage(img, 0, 0, cw, ch);
        return c.toDataURL("image/jpeg", 0.72);
    }

    _requestThumb(cacheKey, url) {
        if (this.thumbCache.has(cacheKey)) return this.thumbCache.get(cacheKey);
        if (!url || this.thumbPending.has(cacheKey)) return null;
        this.thumbPending.add(cacheKey);
        loadImage(url)
            .then((img) => {
                if (this.disposed) return;
                const dataUrl = this._toThumbDataURL(img, 128);
                if (dataUrl) {
                    this.thumbCache.set(cacheKey, dataUrl);
                    this.renderCards();
                }
            })
            .catch(() => {})
            .finally(() => this.thumbPending.delete(cacheKey));
        return null;
    }

    _resolveRefThumb(key, linked, filename) {
        if (linked) {
            const backendRef = this.data?.refs?.[Number(key) - 1];
            if (backendRef) return backendRef;
            const origin = this._getLinkedOriginNode(key);
            if (!origin) return null;
            // 优先从上游已加载图片元素直接缩成 128px 缩略图，零网络开销
            const existingImg = origin.imgs?.[0];
            if (existingImg && existingImg.complete && (existingImg.naturalWidth || existingImg.width)) {
                const cKey = `node:${origin.id}:${existingImg.src || "img"}`;
                if (!this.thumbCache.has(cKey)) {
                    const tiny = this._toThumbDataURL(existingImg, 128);
                    if (tiny) this.thumbCache.set(cKey, tiny);
                }
                return this.thumbCache.get(cKey) || null;
            }
            // 其次读取 LoadImage 等节点的 image 控件文件名，经 ComfyUI /view 生成 128px 缩略图并缓存
            const imgWidget = origin.widgets?.find((w) => w.name === "image" && typeof w.value === "string" && w.value);
            if (imgWidget) {
                const raw = imgWidget.value;
                const slash = raw.lastIndexOf("/");
                const bslash = raw.lastIndexOf("\\");
                const sep = Math.max(slash, bslash);
                const subfolder = sep >= 0 ? raw.slice(0, sep) : "";
                const fname = sep >= 0 ? raw.slice(sep + 1) : raw;
                const url = viewURL({ filename: fname, subfolder, type: "input" });
                return this._requestThumb(`input:${raw}`, url);
            }
            return null;
        }
        if (filename) {
            const url = viewURL({ filename, subfolder: "bz_h3_multiswap", type: "input" });
            return this._requestThumb(`upload:${filename}`, url);
        }
        return null;
    }

    _firstBoundId(state, key) {
        const cur = state.frames?.[String(this.frame)]?.[key]?.selected;
        if (cur?.length) return cur[0];
        for (const f of Object.values(state.frames || {})) {
            if (f?.[key]?.selected?.length) return f[key].selected[0];
        }
        return null;
    }

    renderCards() {
        const state = readState(this.selection);
        const isSingle = this.mode.value === "单人直出";
        this.cards.replaceChildren();
        const thumbs = this.data?.subject_thumbs || {};

        for (const key of ["1", "2", "3"]) {
            if (isSingle && key !== "1") {
                const inactive = btn(SLOT_TITLES[key], null);
                inactive.disabled = true;
                inactive.title = "多人模式可用";
                this.cards.append(inactive);
                continue;
            }
            const card = el("div", "bzms-card");
            card.style.setProperty("--slot", COLORS[key]);
            card.classList.toggle("active", this.active === key);
            card.onclick = () => {
                this.pause();
                this.active = key;
                if (this.data && this.mode.value !== "单人直出") this.tab = "track";
                this.render();
            };

            const personBox = el("div", "bzms-thumb-person");
            const boundId = isSingle ? null : this._firstBoundId(state, key);
            if (boundId && thumbs[boundId]) {
                const img = el("img");
                img.src = thumbs[boundId];
                img.alt = `原人物 ${boundId}`;
                personBox.append(img);
            } else {
                personBox.innerHTML = PERSON_SVG;
            }

            const frameCount = Object.values(state.frames || {}).filter((f) => f[key]?.selected?.length).length;
            const arrow = el("span", "bzms-arrow", "→");

            const linked = this.node.inputs?.some((x) => x.name === `picture_${key}` && x.link != null);
            const filename = state.uploads?.[key];
            const refSrc = this._resolveRefThumb(key, linked, filename);

            const fileInput = el("input");
            fileInput.type = "file";
            fileInput.accept = "image/png,image/jpeg,image/webp";
            fileInput.hidden = true;
            fileInput.onchange = () => this.upload(key, fileInput.files?.[0]);

            const target = el("div", "bzms-target");
            target.title = linked ? "已外接参考图，断开后可上传" : "点击上传或更换参考图";
            target.onclick = (e) => {
                e.stopPropagation();
                if (this.busy || this.uploading) return;
                if (linked) {
                    this.setStatus("该槽位已连接外部参考图，请先断开连线。", true);
                    return;
                }
                fileInput.click();
            };
            if (refSrc) {
                const img = el("img");
                img.src = refSrc;
                img.alt = `参考图 ${key}`;
                target.append(img, el("span", "bzms-target-badge", linked ? "外接" : "更换"));
            } else {
                target.textContent = linked ? "外接" : "＋ 图";
            }

            const clearBtn = btn(
                "×",
                (e) => {
                    e.stopPropagation();
                    if (this.busy) return;
                    const st = readState(this.selection);
                    let changed = false;
                    for (const f of isSingle ? [] : Object.values(st.frames || {})) {
                        if (f?.[key]) {
                            delete f[key];
                            changed = true;
                        }
                    }
                    if (!linked && st.uploads?.[key]) {
                        delete st.uploads[key];
                        changed = true;
                    }
                    if (changed) {
                        st.approval = "";
                        writeState(this.selection, st);
                        if (this.data && !isSingle) this.tab = "track";
                        this.render();
                        this.setStatus(isSingle ? "红色参考图已移除。" : `${SLOT_TITLES[key]} 已解除绑定。`);
                    }
                },
                "bzms-clear-slot"
            );
            clearBtn.setAttribute("aria-label", isSingle ? "移除红色参考图" : `解除 ${SLOT_TITLES[key]}`);

            const topRow = el("div", "bzms-card-top");
            topRow.append(el("b", "", SLOT_TITLES[key]), clearBtn);
            const pairRow = el("div", "bzms-card-pair");
            pairRow.append(personBox, arrow, target);
            const sub = el("small", "bzms-card-sub", isSingle ? "自动启用" : boundId ? `ID:${boundId} · ${frameCount}帧` : "未绑定");

            card.append(topRow, pairRow, sub);
            if (this.mode?.value === "骨骼引导") {
                const rawVal = Number(state.height_scales?.[key]);
                const curScale = Number.isFinite(rawVal) ? Math.max(0.35, Math.min(1.2, rawVal)) : 1.0;
                const scaleRow = el("div", "bzms-card-scale");
                scaleRow.title = "骨骼引导身高比例（拖动调整，双击恢复 1.00；小动物/Q版建议 0.45~0.65）";
                const scaleLabel = el("span", "bzms-scale-lbl", "身高");
                const slider = el("input", "bzms-scale-slider");
                slider.type = "range";
                slider.min = "0.35";
                slider.max = "1.20";
                slider.step = "0.05";
                slider.value = curScale.toFixed(2);
                const valTxt = el("span", "bzms-scale-val", `${curScale.toFixed(2)}x`);
                valTxt.classList.toggle("is-custom", Math.abs(curScale - 1.0) > 0.01);

                const stop = (e) => e.stopPropagation();
                scaleRow.addEventListener("pointerdown", stop);
                scaleRow.addEventListener("click", stop);
                slider.addEventListener("input", (e) => {
                    e.stopPropagation();
                    const v = Number(slider.value);
                    valTxt.textContent = `${v.toFixed(2)}x`;
                    valTxt.classList.toggle("is-custom", Math.abs(v - 1.0) > 0.01);
                });
                const commitScale = (v) => {
                    const st = readState(this.selection);
                    const nextScales = { ...(st.height_scales || {}) };
                    const clamped = Math.round(Math.max(0.35, Math.min(1.2, v)) * 100) / 100;
                    if (Math.abs(clamped - 1.0) <= 0.005) {
                        delete nextScales[key];
                    } else {
                        nextScales[key] = clamped;
                    }
                    st.height_scales = nextScales;
                    st.approval = "";
                    writeState(this.selection, st);
                    slider.value = clamped.toFixed(2);
                    valTxt.textContent = `${clamped.toFixed(2)}x`;
                    valTxt.classList.toggle("is-custom", Math.abs(clamped - 1.0) > 0.01);
                };
                slider.addEventListener("change", (e) => {
                    e.stopPropagation();
                    commitScale(Number(slider.value));
                });
                scaleRow.addEventListener("dblclick", (e) => {
                    e.stopPropagation();
                    commitScale(1.0);
                });
                scaleRow.append(scaleLabel, slider, valTxt);
                card.append(scaleRow);
            }
            card.append(fileInput);
            this.cards.append(card);
        }

        this.lockBtn?.classList.toggle("active", this.active === "lock");
        this._updatePrimaryLabel();
    }

    drawPlaceholder(msg) {
        const ctx = this.canvas.getContext("2d");
        ctx.fillStyle = "#1c1d21";
        ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
        ctx.fillStyle = "#8e8e93";
        ctx.font = '14px -apple-system, BlinkMacSystemFont, "Microsoft YaHei", sans-serif';
        ctx.textAlign = "center";
        ctx.fillText(msg, this.canvas.width / 2, this.canvas.height / 2);
    }

    async render() {
        if (!this.playing) this.renderCards();
        const d = this.data;
        if (!d) return;
        const isSingle = this.mode.value === "单人直出";
        if (isSingle) this.tab = "source";

        const nonce = ++this.serial;
        this.masks = [];
        const fps = this.getFPS();
        this.scrubber.value = this.frame;
        this.frameLabel.textContent = `${formatTimecode(this.frame, fps)} / ${formatTimecode(d.count, fps)}`;

        const index = d.indices.indexOf(this.frame);
        const panel = d.panels[index];
        const objCount = panel?.objects?.length || 0;
        this.metaLeft.textContent = `${d.count} 帧 · ${fps} FPS · 第 ${this.frame + 1} 帧`;
        this.metaRight.textContent = this.tab === "track" ? (index >= 0 ? `候选：${objCount}` : "非关键帧") : "";
        this.overlayTag.textContent =
            this.tab === "source" ? "原始画面" : this.tab === "track" ? "人物追踪" : `${this.mode.value}预览`;

        this.objectList.replaceChildren();
        this.lost.replaceChildren();
        this.frameHint.replaceChildren();
        const state = readState(this.selection);
        const bindings = state.frames?.[String(this.frame)] || {};
        const assigned = (id) => Object.keys(bindings).find((k) => bindings[k].selected?.includes(id));

        if (!isSingle && d.lost?.length) {
            this.lost.append(el("small", "", "缺失区间："));
            for (const r of d.lost.slice(0, 8)) {
                this.lost.append(
                    btn(`${SLOT_NAMES[r.subject] || r.subject} ${r.start + 1}–${r.end + 1}`, () => {
                        this.frame = r.start;
                        this.tab = "track";
                        this.render();
                    })
                );
            }
        }
        if (!isSingle && d.cuts?.length) {
            this.lost.append(el("small", "", `检测到 ${d.cuts.length} 处切镜`));
        }

        if (index < 0 && this.tab === "track") {
            this.frameHint.append(el("span", "", "此帧未分割"), btn("添加关键帧", () => this.addFrame()));
        }

        if (panel && this.tab === "track") {
            for (const o of panel.objects || []) {
                const key = assigned(o.id);
                const lbl =
                    o.label === "person" ? "人物" : o.label === "animal" ? "动物" : o.label === "objects" ? "物体" : o.label;
                const b = btn(`${o.id} ${lbl}`, () => this.bind(o.id));
                if (key) b.style.borderColor = COLORS[key];
                this.objectList.append(b);
            }
        }

        try {
            let url;
            if (this.tab === "source") {
                url = this.sequenceURL(d.source_sequence, this.frame) || (panel ? viewURL(panel.image) : null);
            } else if (this.tab === "track" && panel && !this.playing) {
                url = viewURL(panel.image);
            } else if (this.tab === "guide") {
                url = this.sequenceURL(d.guide_sequence, this.frame) || (index >= 0 ? d.guides?.[index] : null);
            } else {
                const item = d.timeline?.find((x) => x.frame === this.frame);
                if (item) url = viewURL(item);
                else if (panel) url = viewURL(panel.image);
                else url = this.sequenceURL(d.source_sequence, this.frame);
            }
            if (!url) {
                this.drawPlaceholder("当前帧无预览");
                return;
            }
            const im = await loadImage(url);
            if (nonce !== this.serial) return;
            const scale = Math.min(1, 640 / im.width, 480 / im.height);
            this.canvas.width = Math.max(1, Math.round(im.width * scale));
            this.canvas.height = Math.max(1, Math.round(im.height * scale));
            const ctx = this.canvas.getContext("2d");
            ctx.drawImage(im, 0, 0, this.canvas.width, this.canvas.height);

            if (this.tab !== "track" || !panel || this.playing) return;
            const objs = [...(panel.objects || [])].sort((a, b) => (b.area || 0) - (a.area || 0));
            for (const o of objs) {
                const mask = await loadImage(viewURL(o.mask));
                if (nonce !== this.serial) return;
                const temp = el("canvas");
                temp.width = this.canvas.width;
                temp.height = this.canvas.height;
                const c = temp.getContext("2d", { willReadFrequently: true });
                c.drawImage(mask, 0, 0, temp.width, temp.height);
                const rgba = c.getImageData(0, 0, temp.width, temp.height).data;
                this.masks.push({ id: o.id, rgba, area: o.area || 0 });
                const key = assigned(o.id);
                c.globalCompositeOperation = "source-in";
                c.fillStyle = key ? COLORS[key] : "#98989f";
                c.fillRect(0, 0, temp.width, temp.height);
                ctx.globalAlpha = key ? 0.5 : 0.22;
                ctx.drawImage(temp, 0, 0);
                ctx.globalAlpha = 1;
                if (o.box) {
                    const [x, y, w, h] = o.box;
                    const bx = x * temp.width;
                    const by = y * temp.height;
                    const bw = w * temp.width;
                    const bh = h * temp.height;
                    ctx.save();
                    ctx.strokeStyle = key ? COLORS[key] : "#c8c8cf";
                    ctx.lineWidth = key ? 2.5 : 1.5;
                    if (!key) ctx.setLineDash([4, 4]);
                    ctx.strokeRect(bx, by, bw, bh);
                    ctx.restore();
                    ctx.fillStyle = key ? COLORS[key] : "#2c2c30";
                    ctx.fillRect(bx, Math.max(0, by - 18), 36, 18);
                    ctx.font = "bold 11px sans-serif";
                    ctx.fillStyle = "#ffffff";
                    ctx.fillText(o.id, bx + 4, Math.max(12, by - 5));
                }
            }
            for (const [slotKey, slotVal] of Object.entries(bindings)) {
                const color = COLORS[slotKey] || "#ffffff";
                for (const item of slotVal.added || []) {
                    for (const pt of item.points || []) {
                        const px = pt.x * this.canvas.width;
                        const py = pt.y * this.canvas.height;
                        ctx.beginPath();
                        ctx.arc(px, py, 5, 0, Math.PI * 2);
                        ctx.fillStyle = color;
                        ctx.fill();
                        ctx.lineWidth = 2;
                        ctx.strokeStyle = "#ffffff";
                        ctx.stroke();
                    }
                }
            }
        } catch {
            if (nonce === this.serial) {
                this.drawPlaceholder(isSingle ? "预览已过期，请重新执行替换" : "预览已过期，请重新识别");
                this.setStatus(isSingle ? "临时预览文件不存在，请重新执行替换。" : "临时预览文件不存在，请重新识别。", true);
            }
        }
    }

    pick(e) {
        if (this.busy || this.playing || this.tab !== "track" || !this.data?.indices.includes(this.frame)) return;
        const r = this.canvas.getBoundingClientRect();
        if (!r.width || !r.height) return;
        const x = (e.clientX - r.left) / r.width;
        const y = (e.clientY - r.top) / r.height;
        if (x < 0 || x >= 1 || y < 0 || y >= 1) return;
        if (this.point) {
            this.bind(null, { x, y });
            return;
        }
        const pixel = (Math.floor(y * this.canvas.height) * this.canvas.width + Math.floor(x * this.canvas.width)) * 4 + 3;
        let hits = this.masks.filter((m) => m.rgba[pixel] > 127).sort((a, b) => a.area - b.area);
        // 像素遮罩未命中时，用候选框 box 做兜底命中，提升点选灵敏度
        if (!hits.length) {
            const index = this.data.indices.indexOf(this.frame);
            const panel = this.data.panels[index];
            const boxHits = (panel?.objects || [])
                .filter((o) => {
                    if (!o.box || o.box.length !== 4) return false;
                    const [bx, by, bw, bh] = o.box;
                    return x >= bx && x <= bx + bw && y >= by && y <= by + bh;
                })
                .sort((a, b) => (a.area || 0) - (b.area || 0));
            if (boxHits.length) hits = boxHits;
        }
        if (hits.length) this.bind(hits[0].id);
        else this.setStatus("未命中候选，请切到「法线多人」开启「补漏」点击该人物后重识别。", true);
    }

    dispose() {
        this.disposed = true;
        this.pause();
        if (this.fitRaf) cancelAnimationFrame(this.fitRaf);
        this.resizeObserver?.disconnect();
        this.dialog?.close();
        this.thumbCache.clear();
        this.thumbPending.clear();
        this.serial++;
        api.removeEventListener("bfs_vsegpick_status", this.statusListener);
        api.removeEventListener("executing", this.executingListener);
        api.removeEventListener("execution_cached", this.cachedListener);
        api.removeEventListener("execution_error", this.errorListener);
        api.removeEventListener("execution_interrupted", this.errorListener);
        api.removeEventListener("execution_success", this.successListener);
    }
}

function attach(node) {
    if ((node.comfyClass || node.type) !== ID || node.bzmsStudio) return;
    try {
        const studio = new Studio(node);
        node.bzmsStudio = studio;
        studio.mount();
    } catch (e) {
        console.error("[H3 多角色替换] 界面挂载失败", e);
        node.bzmsStudio?.dispose();
        delete node.bzmsStudio;
        if (!node.bzmsError) {
            node.bzmsError = true;
            const w = node.addWidget?.(
                "button",
                "界面加载失败 · 查看原因",
                null,
                () => window.alert(`H3 多角色替换界面加载失败：${e.message}\n请查看浏览器 F12 控制台。`),
                { serialize: false }
            );
            if (w) w.serialize = false;
        }
    }
}

app.registerExtension({
    name: "BanZhang.H3MultiSwap.v1.2",
    nodeCreated(node) {
        attach(node);
    },
    loadedGraphNode(node) {
        attach(node);
        node.bzmsStudio?.setStage("识别人物");
        node.bzmsStudio?.syncControls();
        node.bzmsStudio?.renderCards();
        node.bzmsStudio?.scheduleFit();
    },
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== ID) return;
        const executed = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            executed?.call(this, message);
            attach(this);
            this.bzmsStudio?.receive(message?.bz_h3_multiswap?.[0]);
        };
        const removed = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function (...args) {
            this.bzmsStudio?.dispose();
            delete this.bzmsStudio;
            return removed?.apply(this, args);
        };
        const connections = nodeType.prototype.onConnectionsChange;
        nodeType.prototype.onConnectionsChange = function (...args) {
            const result = connections?.apply(this, args);
            if (this.bzmsStudio) {
                this.bzmsStudio.invalidate();
                this.bzmsStudio.renderCards();
            }
            return result;
        };
    },
});
