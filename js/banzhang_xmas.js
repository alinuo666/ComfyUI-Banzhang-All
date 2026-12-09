import { api } from "../../scripts/api.js";
import { app } from "../../scripts/app.js";

let ready = false;
let activation;
let updateScene;

const definitions = {
    Enabled: { name: "画布落雪", type: "boolean", defaultValue: true, tooltip: "跑图或切到后台时自动暂停。" },
    Intensity: {
        name: "雪量", type: "combo", defaultValue: "medium",
        options: { light: "小雪", medium: "中雪", heavy: "大雪", blizzard: "暴风雪" },
    },
    Wind: {
        name: "风力", type: "combo", defaultValue: "breeze",
        options: { calm: "无风", breeze: "微风", gust: "阵风" },
    },
    Accumulate: { name: "积雪", type: "boolean", defaultValue: true, tooltip: "控制节点顶边和画布底边是否积雪。关闭时清空已有积雪。" },
    Depth: {
        name: "积雪厚度", type: "combo", defaultValue: "normal",
        options: { thin: "薄", normal: "标准", thick: "厚", deep: "特厚" },
    },
};
const values = Object.fromEntries(Object.entries(definitions).map(([key, entry]) => [key, entry.defaultValue]));

function setValue(key, value) {
    const { options, defaultValue } = definitions[key];
    const valid = options ? Object.hasOwn(options, value) : typeof value === "boolean";
    const next = valid ? value : defaultValue;
    if (values[key] === next) return;
    values[key] = next;
    if (key === "Enabled") void sync();
    else updateScene?.(values);
}

async function sync() {
    if (!ready) return;
    activation?.abort();
    activation = undefined;
    updateScene = undefined;
    if (!values.Enabled) return;

    const controller = new AbortController();
    activation = controller;
    try {
        const { mountSnow } = await import("./xmas/canvas-snow.mjs");
        if (!controller.signal.aborted) updateScene = mountSnow(app, api, controller.signal, values);
    } catch (error) {
        if (!controller.signal.aborted) {
            controller.abort();
            console.warn("[班长] 画布落雪加载失败", error);
        }
    }
}

app.registerExtension({
    name: "BanZhang.CanvasSnow",
    settings: Object.entries(definitions).map(([key, { options, ...definition }]) => ({
        ...definition,
        id: `BanZhang.CanvasSnow.${key}`,
        category: ["班长全家桶", "落雪", definition.name],
        ...(options && { options: Object.entries(options).map(([value, text]) => ({ value, text })) }),
        onChange: value => setValue(key, value),
    })),
    setup() {
        for (const key of Object.keys(definitions)) {
            const id = `BanZhang.CanvasSnow.${key}`;
            const saved = app.extensionManager?.setting?.get(id) ?? app.ui?.settings?.getSettingValue?.(id, values[key]);
            if (saved !== undefined) setValue(key, saved);
        }
        ready = true;
        void sync();
    },
});
