// 🎬 H3 终极放大：在框架按位置恢复控件前迁移历史工作流。
import { app } from "../../scripts/app.js";

const RELAY_WIDGET = "跨段接力";
const RELAY_MODES = ["自动（推荐）", "仅锁头（快）", "锁头+桥接（高去噪）", "关闭"];

app.registerExtension({
    name: "Banzhang.H3UpscaleWorkflowMigration",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "BanZhang_MMH3_Upscale") return;

        const previousConfigure = nodeType.prototype.configure;
        nodeType.prototype.configure = function (info) {
            const values = info?.widgets_values;
            const widgets = this.widgets || [];
            if (!Array.isArray(values) || !widgets.length) {
                return previousConfigure?.apply(this, arguments);
            }

            // 历史格式开头是文件名和强度，现在第一项是数字种子。
            const start = typeof values[0] === "string" && typeof values[1] === "number" ? 2 : 0;
            const restored = values.slice(start, start + widgets.length);
            const relayIndex = widgets.findIndex((widget) => widget.name === RELAY_WIDGET);
            // 更早的存档在末尾留有音频重绘强度。
            if (relayIndex >= 0 && relayIndex < restored.length && !RELAY_MODES.includes(restored[relayIndex])) {
                restored[relayIndex] = RELAY_MODES[0];
            }
            return previousConfigure?.call(this, { ...info, widgets_values: restored });
        };
    },
});
