/**
 * BanZhang_WrapperParser — 动态输出端口扩展
 * 解析结果变化时，自动为每个字段重命名 / 增删输出端口（工具端口 JSON/记录数/预览 永不动）。
 * 初始零字段端口；示例以灰色 placeholder 呈现，不参与解析。
 */
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE_ID = "BanZhang_WrapperParser";
const MAX_PORTS = 24;
const UTIL_COUNT = 3; // 📦 JSON / 🔢 记录数 / 📄 预览

const W = {
    text: "输入文本",
    style: "包裹符格式",
    customRegex: "自定义正则(2捕获组:名称,内容)",
    fieldSpec: "输出字段清单(每行一个,留空=自动)",
};

// 灰色示例：仅提示格式，不是真实值
const PLACEHOLDER = [
    "<<<SCENE_VALUE>>>在此粘贴场景<<<SCENE_VALUE_END>>>",
    "<<<CHARACTER_VALUE>>>角色描述<<<CHARACTER_VALUE_END>>>",
    "<<<SHOT_VALUE>>>镜头与运镜<<<SHOT_VALUE_END>>>",
    "字段名与数量不限，解析后点「刷新端口」自动生成输出",
].join("\n");

const STYLE_KEYS = {
    "🤖 自动识别 (推荐)": "auto",
    "🔺 三角 <<<NAME>>>": "triangle",
    "🔤 XML <NAME>": "xml",
    "🔣 双花括号 {{NAME}}": "mustache",
    "📦 方括号 [NAME]": "bbcode",
    "✏️ 自定义正则": "custom",
};

function widget(node, name) {
    return node.widgets?.find((w) => w.name === name);
}
function value(node, name) {
    return widget(node, name)?.value;
}

// 清单行误粘包裹符时，从中提取字段名(四种风格的开标记)
// 与后端一致：字段名允许中文（中文模板 <<<歌名>>>…<<<歌名结束>>>）
const FIELD_MARKERS = [
    /<<<\s*([A-Za-z0-9_\u4e00-\u9fa5 ]+?)\s*>>>/,
    /<([A-Za-z\u4e00-\u9fa5][A-Za-z0-9_\u4e00-\u9fa5 ]*)>/,
    /\{\{\s*([A-Za-z0-9_\u4e00-\u9fa5 ]+?)\s*\}\}/,
    /\[\s*([A-Za-z0-9_\u4e00-\u9fa5 ]+?)\s*\]/,
];
// 中文放开后必须限长：否则整句正文（无标点）也会被当成字段名
const FIELD_VALID = /^(?:[A-Z0-9_]{1,24}|[\u4e00-\u9fa5][\u4e00-\u9fa5A-Za-z0-9_]{0,11})$/;
const FIELD_TYPE_SUFFIX = /[：:]\s*(STRING|INT|FLOAT|BOOLEAN)\s*$/i;

function normalizeName(raw) {
    let n = String(raw)
        .trim()
        .toUpperCase()
        .replace(/[\s-]+/g, "_")
        .replace(/^_+|_+$/g, "");
    if (n.endsWith("_VALUE")) n = n.slice(0, -6);
    return n;
}

/** 容错解析字段清单：提取/归一化字段名，非法行计入 dropped */
function parseFieldSpec(spec) {
    const fields = new Map();
    let dropped = 0;
    for (const rawLine of String(spec || "").split("\n")) {
        let line = rawLine.trim();
        if (!line) continue;
        const suffix = line.match(FIELD_TYPE_SUFFIX);
        const type = suffix ? suffix[1].toUpperCase() : "STRING";
        if (suffix) line = line.slice(0, suffix.index).trim();
        let token = line;
        for (const m of FIELD_MARKERS) {
            const hit = line.match(m);
            if (hit) {
                token = hit[1];
                break;
            }
        }
        const name = normalizeName(token);
        if (FIELD_VALID.test(name)) {
            if (!fields.has(name)) fields.set(name, { name, type });
        } else {
            dropped++;
        }
    }
    return { fields: [...fields.values()].slice(0, MAX_PORTS), dropped };
}

async function detectFields(node) {
    // 用户字段清单优先（纯本地、确定性）
    const spec = parseFieldSpec(value(node, W.fieldSpec));
    if (spec.fields.length) return spec;

    // 自动模式：调用后端解析路由，避免在 JS 里重复正则逻辑
    let fields = [];
    try {
        const res = await api.fetchApi("/banzhang/parse_wrapper", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                text: value(node, W.text) ?? "",
                style: STYLE_KEYS[value(node, W.style)] ?? "auto",
                custom_pattern: value(node, W.customRegex) ?? "",
            }),
        });
        if (res.ok) {
            const data = await res.json();
            fields = (data.fields || []).slice(0, MAX_PORTS).map((name) => ({ name, type: "STRING" }));
        }
    } catch (e) {
        fields = [];
    }
    return { fields, dropped: spec.dropped };
}

/** 在工具端口之前插入一个输出槽（addOutput 总是追加到末尾，先弹出再归位） */
function insertBeforeUtils(node, index, { name, type }) {
    node.addOutput(name, type);
    const slot = node.outputs.pop();
    node.outputs.splice(index, 0, slot);
    // 之后的槽整体后移一位，其连线 origin_slot 同步 +1
    for (let i = index + 1; i < node.outputs.length; i++) {
        const s = node.outputs[i];
        if (s?.links && node.graph) {
            for (const linkId of s.links) {
                const link = node.graph._links.get(linkId);
                if (link) link.origin_slot++;
            }
        }
    }
}

/** 把动态端口同步为 fields；工具端口固定在末尾不动 */
function syncPorts(node, fields) {
    let dyn = Math.max(0, node.outputs.length - UTIL_COUNT);

    // 1. 就地重命名（不改变索引，已有连线安全）
    for (let i = 0; i < dyn; i++) {
        if (i < fields.length) {
            const slot = node.outputs[i];
            const { name, type } = fields[i];
            slot.name = name;
            slot.label = name;
            slot.type = type;
        }
    }

    // 2. 从尾部移除多余且无连线的端口
    for (let i = dyn - 1; i >= fields.length; i--) {
        const slot = node.outputs[i];
        if (slot && (!slot.links || slot.links.length === 0)) {
            node.removeOutput(i);
        }
    }

    // 3. 字段数变多时，在工具端口前补槽
    let cur = Math.max(0, node.outputs.length - UTIL_COUNT);
    for (let i = cur; i < fields.length; i++) {
        insertBeforeUtils(node, i, fields[i]);
    }

    node.setDirtyCanvas?.(true, true);
}

let refreshSeq = 0;
async function refresh(node, silent = false) {
    const seq = ++refreshSeq;
    const { fields, dropped } = await detectFields(node);
    if (seq !== refreshSeq) return; // 已有更新的一次刷新
    syncPorts(node, fields);
    if (dropped > 0) {
        app.extensionManager?.toast?.(
            `字段清单有 ${dropped} 行的字段名或类型无效，已忽略`,
            { variant: "warning" }
        );
    } else if (!silent && !fields.length) {
        app.extensionManager?.toast?.("未检测到包裹字段，请检查输入或点刷新", { variant: "warning" });
    }
}

function hookCallback(node, name, cb) {
    const w = widget(node, name);
    if (!w) return;
    const orig = w.callback;
    w.callback = function () {
        const ret = orig?.apply(this, arguments);
        cb();
        return ret;
    };
}

/** 后端静态端口是 MAX_PORTS 个字段槽＋UTIL_COUNT 个工具口，前端只留 dyn 个字段＋工具口。
 * 字段口两边序号一致；工具口（JSON/记录数/预览）提交队列时必须平移回后端位置
 * （+MAX_PORTS-dyn），否则取到的是空字段槽——症状：预览/JSON 口永远输出空串。 */
function remapUtilSlots(graph, prompt) {
    if (!graph || !prompt) return;
    const dynById = new Map();
    for (const n of graph._nodes || []) {
        if (n.type === NODE_ID || n.comfyClass === NODE_ID) {
            dynById.set(String(n.id), Math.max(0, (n.outputs?.length || 0) - UTIL_COUNT));
        }
    }
    if (!dynById.size) return;
    for (const entry of Object.values(prompt)) {
        const inputs = entry?.inputs;
        if (!inputs) continue;
        for (const v of Object.values(inputs)) {
            // prompt 里连线是 [字符串节点id, 口号]；widget 字面量数组是数字，不误伤
            if (Array.isArray(v) && v.length === 2 && typeof v[0] === "string"
                && typeof v[1] === "number" && dynById.has(v[0]) && v[1] >= dynById.get(v[0])) {
                v[1] = v[1] - dynById.get(v[0]) + MAX_PORTS;
            }
        }
    }
}

const _origGraphToPrompt = app.graphToPrompt;
if (typeof _origGraphToPrompt === "function" && !_origGraphToPrompt._bzParserRemap) {
    const wrapped = async function (...args) {
        const res = await _origGraphToPrompt.apply(this, args);
        try {
            remapUtilSlots(args[0] ?? this.graph ?? app.graph, res?.output ?? res?.prompt ?? res);
        } catch (e) {
            console.warn("[wrapper-parser] 工具口序号平移失败", e);
        }
        return res;
    };
    wrapped._bzParserRemap = true;
    app.graphToPrompt = wrapped;
}

/** 旧 litegraph：多行弹窗打开后给 textarea 钉灰色示例 */
function hookLegacyPopup(node, w) {
    const origMouse = w.mouse;
    w.mouse = function () {
        const ret = origMouse?.apply(this, arguments);
        setTimeout(() => {
            const ta = document.querySelector("textarea.comfy-multiline-input");
            if (ta && !ta.placeholder) ta.placeholder = PLACEHOLDER;
        }, 0);
        return ret;
    };
}

app.registerExtension({
    name: "banzhang.wrapper_parser",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (!nodeData || nodeData.name !== NODE_ID) return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const ret = onNodeCreated?.apply(this, arguments);
            const node = this;

            // 文本框：v2 走 options.placeholder（widgetPropFilter 为黑名单，placeholder 放行）
            const textW = widget(node, W.text);
            if (textW) {
                textW.options = { ...(textW.options || {}), placeholder: PLACEHOLDER };
                hookLegacyPopup(node, textW);
            }

            // 手动刷新按钮（显式可控）
            this.addWidget("button", "🔄 刷新端口", null, () => refresh(this));

            // 关键字段变化即同步
            hookCallback(this, W.style, () => refresh(this));
            hookCallback(this, W.customRegex, () => refresh(this));
            hookCallback(this, W.fieldSpec, () => refresh(this));
            hookCallback(this, W.text, () => refresh(this, true));

            // 初始零字段端口：删掉静态预置的 24 个占位槽，只留工具端口
            syncPorts(node, []);
            return ret;
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (info) {
            const ret = onConfigure?.apply(this, arguments);
            // 加载存档：优先用户字段清单，否则按存档中保存的动态端口名对齐
            const specified = parseFieldSpec(value(this, W.fieldSpec)).fields;
            const saved = ((info?.outputs || [])
                .slice(0, Math.max(0, (info.outputs?.length || 0) - UTIL_COUNT))
                .filter((s) => s.name)
                .map((s) => ({ name: s.name, type: "STRING" })));
            syncPorts(this, specified.length ? specified : saved);
            return ret;
        };
    },
});
