// 🎬 H3 终极放大：在框架按位置恢复控件前迁移历史工作流，并钉住两用端口显示名与类型。
import { app } from "../../scripts/app.js";

const RELAY_WIDGET = "跨段接力";
const RELAY_MODES = ["自动（推荐）", "仅锁头（快）", "锁头+桥接（高去噪）", "关闭"];
const SPATIAL_WAIT_INPUT = "空间分块参数";
const SPATIAL_WAIT_LABEL = "空间分块/🔗顺序等待";

function pinSpatialDualSlot(node) {
    for (const slot of node?.inputs || []) {
        if (slot && slot.name === SPATIAL_WAIT_INPUT) {
            // 升级老工作流里缓存的旧类型 H3_SPATIAL_PARAM → "*"，免删节点即可连任意上游作顺序等待
            slot.type = "*";
            slot.label = SPATIAL_WAIT_LABEL;
        }
    }
}

app.registerExtension({
    name: "Banzhang.H3UpscaleWorkflowMigration",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "BanZhang_MMH3_Upscale") return;

        const previousOnCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const ret = previousOnCreated?.apply(this, arguments);
            pinSpatialDualSlot(this);
            return ret;
        };

        const previousOnConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const ret = previousOnConfigure?.apply(this, arguments);
            pinSpatialDualSlot(this);
            return ret;
        };

        const previousConfigure = nodeType.prototype.configure;
        nodeType.prototype.configure = function (info) {
            const values = info?.widgets_values;
            const widgets = this.widgets || [];
            if (!Array.isArray(values) || !widgets.length) {
                const ret = previousConfigure?.apply(this, arguments);
                pinSpatialDualSlot(this);
                return ret;
            }

            // 历史格式开头是文件名和强度，现在第一项是数字种子。
            const start = typeof values[0] === "string" && typeof values[1] === "number" ? 2 : 0;
            const restored = values.slice(start, start + widgets.length);
            const relayIndex = widgets.findIndex((widget) => widget.name === RELAY_WIDGET);
            // 更早的存档在末尾留有音频重绘强度。
            if (relayIndex >= 0 && relayIndex < restored.length && !RELAY_MODES.includes(restored[relayIndex])) {
                restored[relayIndex] = RELAY_MODES[0];
            }
            const ret = previousConfigure?.call(this, { ...info, widgets_values: restored });
            pinSpatialDualSlot(this);
            return ret;
        };
    },
});
