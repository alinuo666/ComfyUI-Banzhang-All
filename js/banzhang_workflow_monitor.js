import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { bzStore, STORE_FILM_EVENT } from "./bz_store.js";
import { projectStore } from "./bz_project_store.js";

// =============================================================================
// 🍎 工作流全景总控台 (BanZhang_WorkflowMonitor)
// Apple HIG Dark Glass 单节点驾驶舱：
//   · 骨架只建一次 + 局部增量更新（零闪烁、不重置滚动条/选区）
//   · 后台数据传输监控（含导演台专线：HTTP 写盘/拉取 · WS 广播 · 对账 · 采样流）
//   · 严格遵循节点开发铁律：
//     - 尺寸双通道声明（computeSize + options.getMinHeight）
//     - 宽度真值双写 node.properties，高度由内容实测推导不记忆
//     - onResize 按 app.canvas.resizing_node === this 分流，并兼容折叠态
//     - 隐藏原生 widget 绝不改 widget.type；状态双写 properties 优先恢复
// =============================================================================

const NODE_TYPE = "BanZhang_WorkflowMonitor";
const CAST_TYPE = "CSGlideCastCS";
const DEFAULT_W = 540;
const MIN_W = 440;
const MAX_HISTORY = 8;
const MAX_LOGS = 60;
const MAX_TRANSFERS = 50;
const FETCH_WRAP_KEY = Symbol.for("banzhang.wf_monitor.fetchWrap");

// ── 样式注入（Apple HIG Dark Glass 风格）────────────────────────────────────
(function injectCss() {
    const ID = "bz-wm-apple-css";
    const old = document.getElementById(ID);
    if (old) old.remove();
    const style = document.createElement("style");
    style.id = ID;
    style.textContent = `
.bzwm-root{
    width:100%;
    height:auto;
    box-sizing:border-box;
    padding:10px 12px 12px;
    font-family:-apple-system,BlinkMacSystemFont,"SF Pro Text","SF Pro Display","PingFang SC","Microsoft YaHei",sans-serif;
    color:#F5F5F7;
    background:linear-gradient(180deg,rgba(28,28,32,0.97) 0%,rgba(20,20,24,0.98) 100%);
    border-radius:14px;
    border:1px solid rgba(255,255,255,0.09);
    box-shadow:0 12px 32px rgba(0,0,0,0.42), inset 0 1px 0 rgba(255,255,255,0.06);
    user-select:none;
    font-variant-numeric:tabular-nums;
}
.bzwm-hidden{display:none !important;}
.bzwm-header{
    display:flex;
    align-items:center;
    justify-content:space-between;
    gap:10px;
    padding-bottom:9px;
    border-bottom:1px solid rgba(255,255,255,0.07);
}
.bzwm-status-left{
    display:flex;
    align-items:center;
    gap:8px;
    min-width:0;
    flex:1;
}
.bzwm-dot{
    width:9px;
    height:9px;
    border-radius:50%;
    flex-shrink:0;
    background:#8E8E93;
    box-shadow:0 0 0 3px rgba(142,142,147,0.18);
    transition:background .25s ease, box-shadow .25s ease;
}
.bzwm-dot.running{
    background:#0A84FF;
    box-shadow:0 0 0 4px rgba(10,132,255,0.28);
    animation:bzwm-pulse 1.5s infinite;
}
.bzwm-dot.done{background:#30D158;box-shadow:0 0 0 3px rgba(48,209,88,0.22);}
.bzwm-dot.error{background:#FF453A;box-shadow:0 0 0 4px rgba(255,69,58,0.28);}
.bzwm-dot.warn{background:#FF9F0A;box-shadow:0 0 0 3px rgba(255,159,10,0.24);}
@keyframes bzwm-pulse{
    0%,100%{transform:scale(1);opacity:1;}
    50%{transform:scale(1.22);opacity:0.78;}
}
.bzwm-title-col{min-width:0;flex:1;}
.bzwm-main-status{
    font-size:13px;
    font-weight:600;
    letter-spacing:-0.01em;
    color:#F5F5F7;
    white-space:nowrap;
    overflow:hidden;
    text-overflow:ellipsis;
}
.bzwm-sub-status{
    font-size:11px;
    color:#98989D;
    margin-top:2px;
    white-space:nowrap;
    overflow:hidden;
    text-overflow:ellipsis;
}
.bzwm-actions{
    display:flex;
    align-items:center;
    gap:5px;
    flex-shrink:0;
}
.bzwm-pill-btn{
    appearance:none;
    border:1px solid rgba(255,255,255,0.1);
    background:rgba(255,255,255,0.06);
    color:#E5E5EA;
    font-size:11px;
    font-weight:500;
    padding:4px 9px;
    border-radius:999px;
    cursor:pointer;
    transition:background .16s ease, border-color .16s ease;
    font-family:inherit;
}
.bzwm-pill-btn:hover{
    background:rgba(255,255,255,0.13);
    border-color:rgba(255,255,255,0.2);
}
.bzwm-pill-btn:active{transform:scale(0.97);}

/* ── 神经网络数据流拓扑（仅在「📡 数据传输」Tab 显示）── */
.bzwm-net-wrap{
    margin-bottom:7px;
    border-radius:10px;
    background:radial-gradient(ellipse at 50% 45%, rgba(20,30,48,0.82) 0%, rgba(12,13,18,0.95) 100%);
    border:1px solid rgba(255,255,255,0.09);
    padding:7px 7px 6px;
    overflow:hidden;
}
.bzwm-net-banner{
    display:flex;
    align-items:center;
    gap:6px;
    padding:4px 8px;
    margin-bottom:6px;
    border-radius:7px;
    background:rgba(255,255,255,0.055);
    border:1px solid rgba(255,255,255,0.07);
    font-size:11px;
    color:#E5E5EA;
    white-space:nowrap;
    overflow:hidden;
    text-overflow:ellipsis;
}
.bzwm-net-svg{
    width:100%;
    height:auto;
    display:block;
    overflow:visible;
}
@keyframes bzwm-dash-flow{
    from{stroke-dashoffset:24;}
    to{stroke-dashoffset:0;}
}
.bzwm-edge-flow{
    stroke-dasharray:5 5;
    animation:bzwm-dash-flow 1.1s linear infinite;
}
.bzwm-net-legend{
    display:flex;
    justify-content:space-between;
    align-items:center;
    gap:6px;
    margin-top:5px;
    padding:0 4px;
    font-size:10px;
    color:#AEAEB2;
    flex-wrap:wrap;
}
.bzwm-net-leg-items{
    display:flex;
    align-items:center;
    gap:8px;
    flex-wrap:wrap;
}
.bzwm-net-leg-dot{
    display:inline-block;
    width:7px;
    height:7px;
    border-radius:50%;
    margin-right:3px;
    vertical-align:middle;
}

/* ── 硬件状态条 ── */
.bzwm-metrics{
    display:grid;
    grid-template-columns:1fr 1fr;
    gap:8px;
    margin-top:8px;
}
.bzwm-metric-card{
    background:rgba(255,255,255,0.04);
    border:1px solid rgba(255,255,255,0.06);
    border-radius:10px;
    padding:6px 9px;
}
.bzwm-metric-top{
    display:flex;
    justify-content:space-between;
    align-items:baseline;
    font-size:11px;
    gap:6px;
}
.bzwm-metric-label{color:#8E8E93;font-weight:500;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.bzwm-metric-val{color:#F5F5F7;font-weight:600;font-size:11.5px;flex-shrink:0;}
.bzwm-bar-bg{
    height:4px;
    border-radius:999px;
    background:rgba(255,255,255,0.08);
    margin-top:5px;
    overflow:hidden;
}
.bzwm-bar-fill{
    height:100%;
    border-radius:999px;
    width:0%;
    transition:width .35s ease, background .25s ease;
}

/* ── 阶段流转条 ── */
.bzwm-section-head{
    display:flex;
    justify-content:space-between;
    align-items:center;
    margin-top:9px;
    margin-bottom:5px;
}
.bzwm-section-title{
    font-size:11px;
    font-weight:600;
    color:#8E8E93;
    letter-spacing:0.02em;
}
.bzwm-stage-rail{
    display:flex;
    flex-wrap:wrap;
    gap:6px;
}
.bzwm-stage-chip{
    display:flex;
    align-items:center;
    gap:5px;
    padding:4px 9px;
    border-radius:9px;
    background:rgba(255,255,255,0.045);
    border:1px solid rgba(255,255,255,0.075);
    font-size:11.5px;
    color:#D1D1D6;
    cursor:pointer;
    transition:background .18s ease, border-color .18s ease;
    max-width:100%;
}
.bzwm-stage-chip:hover{
    background:rgba(255,255,255,0.09);
    border-color:rgba(255,255,255,0.16);
}
.bzwm-stage-chip.running{
    background:rgba(10,132,255,0.16);
    border-color:rgba(10,132,255,0.52);
    color:#FFFFFF;
}
.bzwm-stage-chip.done{
    background:rgba(48,209,88,0.12);
    border-color:rgba(48,209,88,0.36);
    color:#E5FFE9;
}
.bzwm-stage-chip.cached{
    background:rgba(191,90,242,0.12);
    border-color:rgba(191,90,242,0.34);
    color:#F3D9FF;
}
.bzwm-stage-chip.error{
    background:rgba(255,69,58,0.18);
    border-color:rgba(255,69,58,0.55);
    color:#FFD7D5;
}
.bzwm-stage-chip.muted{
    opacity:0.42;
    text-decoration:line-through;
}
.bzwm-stage-dot{
    width:6px;
    height:6px;
    border-radius:50%;
    background:#636366;
    flex-shrink:0;
}
.bzwm-stage-chip.running .bzwm-stage-dot{background:#0A84FF;}
.bzwm-stage-chip.done .bzwm-stage-dot{background:#30D158;}
.bzwm-stage-chip.cached .bzwm-stage-dot{background:#BF5AF2;}
.bzwm-stage-chip.error .bzwm-stage-dot{background:#FF453A;}
.bzwm-stage-meta{
    font-size:10.5px;
    color:#98989D;
    margin-left:2px;
}
.bzwm-stage-chip.running .bzwm-stage-meta{color:#8CC6FF;}
.bzwm-stage-chip.done .bzwm-stage-meta{color:#7CE696;}

/* ── 当前步数进度条 ── */
.bzwm-step-box{
    margin-top:8px;
    padding:7px 10px;
    border-radius:10px;
    background:rgba(10,132,255,0.09);
    border:1px solid rgba(10,132,255,0.24);
}
.bzwm-step-top{
    display:flex;
    justify-content:space-between;
    font-size:11.5px;
    color:#DCEEFF;
    gap:8px;
}
.bzwm-step-name{
    overflow:hidden;
    text-overflow:ellipsis;
    white-space:nowrap;
    font-weight:500;
}
.bzwm-step-num{flex-shrink:0;color:#64B5FF;font-weight:600;}
.bzwm-step-extra{
    margin-top:4px;
    font-size:10.5px;
    color:#9BCBFF;
    display:flex;
    gap:10px;
    flex-wrap:wrap;
}

/* ── 体检卡片 ── */
.bzwm-check-card{
    margin-top:8px;
    padding:8px 10px;
    border-radius:11px;
    border:1px solid rgba(255,159,10,0.34);
    background:rgba(255,159,10,0.09);
    font-size:11.5px;
}
.bzwm-check-card.ok{
    border-color:rgba(48,209,88,0.34);
    background:rgba(48,209,88,0.09);
    color:#B7F5C7;
}
.bzwm-check-head{
    display:flex;
    justify-content:space-between;
    align-items:center;
    margin-bottom:4px;
    font-weight:600;
}
.bzwm-check-item{
    display:flex;
    align-items:flex-start;
    justify-content:space-between;
    gap:8px;
    padding:4px 0;
    border-top:1px solid rgba(255,255,255,0.06);
    color:#F2E4C9;
    line-height:1.45;
}
.bzwm-link-btn{
    appearance:none;
    border:none;
    background:rgba(255,255,255,0.1);
    color:#FFFFFF;
    font-size:10.5px;
    padding:2px 7px;
    border-radius:6px;
    cursor:pointer;
    flex-shrink:0;
    font-family:inherit;
}
.bzwm-link-btn:hover{background:rgba(255,255,255,0.2);}
.bzwm-link-btn.active{background:rgba(10,132,255,0.35);color:#FFFFFF;}

/* ── 智能错误医生卡片 ── */
.bzwm-err-card{
    margin-top:8px;
    padding:10px 11px;
    border-radius:12px;
    background:linear-gradient(180deg,rgba(255,69,58,0.16) 0%,rgba(255,69,58,0.08) 100%);
    border:1px solid rgba(255,69,58,0.42);
}
.bzwm-err-top{
    display:flex;
    justify-content:space-between;
    align-items:center;
    gap:8px;
}
.bzwm-err-title{font-size:12.5px;font-weight:700;color:#FF8B84;}
.bzwm-err-badge{
    font-size:10px;
    padding:2px 7px;
    border-radius:999px;
    background:rgba(255,69,58,0.25);
    color:#FFD7D5;
    flex-shrink:0;
}
.bzwm-err-node{
    margin-top:5px;
    display:flex;
    align-items:center;
    justify-content:space-between;
    gap:8px;
    font-size:11.5px;
    color:#F5F5F7;
    background:rgba(0,0,0,0.22);
    padding:5px 8px;
    border-radius:8px;
}
.bzwm-err-cause{margin-top:6px;font-size:11.5px;line-height:1.5;color:#F2D4D2;}
.bzwm-err-fixes{margin:6px 0 0;padding-left:16px;font-size:11.5px;line-height:1.55;color:#FFFFFF;}
.bzwm-err-foot{margin-top:8px;display:flex;gap:6px;align-items:center;flex-wrap:wrap;}
.bzwm-err-raw{
    margin-top:6px;
    padding:7px 8px;
    border-radius:8px;
    background:rgba(0,0,0,0.35);
    color:#D1D1D6;
    font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
    font-size:10.5px;
    line-height:1.45;
    max-height:120px;
    overflow:auto;
    white-space:pre-wrap;
    word-break:break-all;
    user-select:text;
}

/* ── Apple Segmented Control (4 Tab) ── */
.bzwm-seg{
    display:grid;
    grid-template-columns:repeat(4,minmax(0,1fr));
    gap:2px;
    margin-top:9px;
    padding:2px;
    border-radius:9px;
    background:rgba(255,255,255,0.06);
    border:1px solid rgba(255,255,255,0.06);
}
.bzwm-seg-btn{
    appearance:none;
    border:none;
    background:transparent;
    color:#98989D;
    font-size:11px;
    font-weight:500;
    padding:5px 4px;
    border-radius:7px;
    cursor:pointer;
    transition:background .16s ease, color .16s ease;
    font-family:inherit;
    white-space:nowrap;
    overflow:hidden;
    text-overflow:ellipsis;
}
.bzwm-seg-btn.active{
    background:rgba(255,255,255,0.14);
    color:#FFFFFF;
    font-weight:600;
    box-shadow:0 1px 3px rgba(0,0,0,0.28);
}

/* ── 内容面板 ── */
.bzwm-pane{
    margin-top:8px;
    background:rgba(255,255,255,0.03);
    border:1px solid rgba(255,255,255,0.06);
    border-radius:10px;
    padding:7px 9px;
    min-height:120px;
}
.bzwm-empty{
    color:#8E8E93;
    font-size:11.5px;
    text-align:center;
    padding:26px 8px;
    line-height:1.5;
}
.bzwm-top-row{
    padding:5px 4px;
    border-radius:7px;
    cursor:pointer;
    transition:background .15s ease;
}
.bzwm-top-row:hover{background:rgba(255,255,255,0.06);}
.bzwm-top-line{
    display:flex;
    justify-content:space-between;
    align-items:center;
    gap:8px;
    font-size:11.5px;
}
.bzwm-top-name{
    display:flex;
    align-items:center;
    gap:6px;
    min-width:0;
    overflow:hidden;
    text-overflow:ellipsis;
    white-space:nowrap;
    color:#E5E5EA;
}
.bzwm-rank{
    width:16px;
    height:16px;
    border-radius:5px;
    background:rgba(255,255,255,0.08);
    color:#AEAEB2;
    font-size:10px;
    font-weight:700;
    display:inline-flex;
    align-items:center;
    justify-content:center;
    flex-shrink:0;
}
.bzwm-rank.r1{background:rgba(255,159,10,0.25);color:#FFD60A;}
.bzwm-rank.r2{background:rgba(10,132,255,0.22);color:#64B5FF;}
.bzwm-rank.r3{background:rgba(191,90,242,0.22);color:#DA8FFF;}
.bzwm-top-dur{flex-shrink:0;color:#F5F5F7;font-weight:600;font-size:11.5px;}
.bzwm-top-pct{color:#8E8E93;font-weight:400;font-size:10.5px;margin-left:4px;}
.bzwm-top-bar-bg{
    height:3px;
    border-radius:999px;
    background:rgba(255,255,255,0.07);
    margin-top:4px;
    overflow:hidden;
}
.bzwm-top-bar{height:100%;border-radius:999px;}

/* ── 数据传输列表（含导演台专线）── */
.bzwm-tx-summary{
    display:flex;
    flex-wrap:wrap;
    gap:5px 8px;
    padding:5px 7px;
    margin-bottom:6px;
    border-radius:8px;
    background:rgba(0,0,0,0.22);
    font-size:10.5px;
    color:#C7C7CC;
}
.bzwm-tx-toolbar{
    display:flex;
    justify-content:space-between;
    align-items:center;
    gap:6px;
    margin-bottom:6px;
}
.bzwm-tx-filters{display:flex;gap:4px;flex-wrap:wrap;}
.bzwm-tx-list{
    max-height:116px;
    overflow:auto;
    font-size:11px;
}
.bzwm-tx-row{
    display:flex;
    align-items:center;
    justify-content:space-between;
    gap:6px;
    padding:4px 3px;
    border-bottom:1px solid rgba(255,255,255,0.045);
}
.bzwm-tx-row:last-child{border-bottom:none;}
.bzwm-tx-left{
    display:flex;
    align-items:center;
    gap:5px;
    min-width:0;
    flex:1;
}
.bzwm-tx-dir{
    font-size:10px;
    font-weight:700;
    padding:1px 5px;
    border-radius:4px;
    flex-shrink:0;
}
.bzwm-tx-dir.up{background:rgba(10,132,255,0.2);color:#7BC0FF;}
.bzwm-tx-dir.down{background:rgba(48,209,88,0.18);color:#7CE696;}
.bzwm-tx-dir.ws{background:rgba(191,90,242,0.2);color:#E0A8FF;}
.bzwm-tx-label{
    color:#E5E5EA;
    white-space:nowrap;
    overflow:hidden;
    text-overflow:ellipsis;
}
.bzwm-tx-tag{
    font-size:10px;
    color:#98989D;
    white-space:nowrap;
    overflow:hidden;
    text-overflow:ellipsis;
    max-width:110px;
}
.bzwm-tx-right{
    display:flex;
    align-items:center;
    gap:5px;
    flex-shrink:0;
    font-size:10.5px;
    color:#98989D;
}
.bzwm-tx-st{
    font-size:10px;
    font-weight:600;
    padding:1px 5px;
    border-radius:999px;
}
.bzwm-tx-st.pending{background:rgba(10,132,255,0.22);color:#7BC0FF;}
.bzwm-tx-st.ok{background:rgba(48,209,88,0.16);color:#30D158;}
.bzwm-tx-st.err{background:rgba(255,69,58,0.22);color:#FF6961;}

/* ── 历史对比行 ── */
.bzwm-hist-head{
    display:flex;
    justify-content:space-between;
    align-items:center;
    margin-bottom:5px;
    font-size:11px;
    color:#8E8E93;
}
.bzwm-hist-row{
    padding:6px 6px;
    border-radius:8px;
    border-top:1px solid rgba(255,255,255,0.05);
    cursor:pointer;
    transition:background .15s ease;
}
.bzwm-hist-row:first-of-type{border-top:none;}
.bzwm-hist-row:hover{background:rgba(255,255,255,0.05);}
.bzwm-hist-main{
    display:flex;
    align-items:center;
    justify-content:space-between;
    gap:6px;
    font-size:11.5px;
}
.bzwm-hist-left{display:flex;align-items:center;gap:6px;min-width:0;}
.bzwm-hist-time{color:#AEAEB2;font-size:11px;}
.bzwm-hist-dur{color:#FFFFFF;font-weight:600;}
.bzwm-hist-vram{color:#98989D;font-size:10.5px;}
.bzwm-delta{
    font-size:10.5px;
    font-weight:600;
    padding:1px 6px;
    border-radius:999px;
    flex-shrink:0;
}
.bzwm-delta.faster{background:rgba(48,209,88,0.16);color:#30D158;}
.bzwm-delta.slower{background:rgba(255,159,10,0.16);color:#FF9F0A;}
.bzwm-delta.same{background:rgba(255,255,255,0.08);color:#AEAEB2;}
.bzwm-delta.fail{background:rgba(255,69,58,0.18);color:#FF6961;}
.bzwm-hist-detail{
    margin-top:5px;
    padding:5px 7px;
    border-radius:7px;
    background:rgba(0,0,0,0.22);
    font-size:10.5px;
    color:#C7C7CC;
    line-height:1.55;
    word-break:break-word;
}

/* ── 运行日志 ── */
.bzwm-log-list{
    max-height:170px;
    overflow:auto;
    font-size:11px;
    line-height:1.55;
    user-select:text;
}
.bzwm-log-item{
    display:flex;
    gap:7px;
    padding:2px 0;
    border-bottom:1px solid rgba(255,255,255,0.035);
}
.bzwm-log-t{color:#636366;flex-shrink:0;}
.bzwm-log-m{color:#D1D1D6;word-break:break-word;}
.bzwm-log-m.err{color:#FF6961;}
.bzwm-log-m.ok{color:#30D158;}
.bzwm-log-m.warn{color:#FF9F0A;}
`;
    document.head.appendChild(style);
})();

// ── 工具函数 ──────────────────────────────────────────────────────────────────
function fmtSec(sec) {
    if (!Number.isFinite(sec) || sec < 0) return "0.0s";
    if (sec < 60) return `${sec.toFixed(1)}s`;
    const m = Math.floor(sec / 60);
    const s = sec - m * 60;
    return `${m}m ${s.toFixed(0).padStart(2, "0")}s`;
}

function fmtClock(ts) {
    const d = new Date(ts);
    const hh = String(d.getHours()).padStart(2, "0");
    const mm = String(d.getMinutes()).padStart(2, "0");
    const ss = String(d.getSeconds()).padStart(2, "0");
    return `${hh}:${mm}:${ss}`;
}

function fmtBytes(n) {
    if (!Number.isFinite(n) || n <= 0) return "";
    if (n < 1024) return `${Math.round(n)}B`;
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)}K`;
    return `${(n / (1024 * 1024)).toFixed(1)}M`;
}

function fmtMs(ms) {
    if (!Number.isFinite(ms) || ms < 0) return "";
    if (ms < 1000) return `${Math.round(ms)}ms`;
    return `${(ms / 1000).toFixed(2)}s`;
}

function nodeCategoryColor(type) {
    const t = String(type || "").toLowerCase();
    if (t.includes("loader") || t.includes("lora") || t.includes("checkpoint")) return "#0A84FF";
    if (t.includes("sampler") || t.includes("upscale") || t.includes("selflift") || t.includes("cast")) return "#BF5AF2";
    if (t.includes("decode") || t.includes("vae")) return "#FF9F0A";
    if (t.includes("combine") || t.includes("rife") || t.includes("vsr") || t.includes("superresolution") || t.includes("facefix")) return "#30D158";
    return "#64D2FF";
}

function getNodeByIdSafe(nodeId) {
    const g = app.graph;
    if (!g || nodeId == null || nodeId === "") return null;
    return g.getNodeById(Number(nodeId)) || g.getNodeById(String(nodeId)) || null;
}

function getNodeDisplayName(nodeId) {
    const n = getNodeByIdSafe(nodeId);
    if (!n) return `节点 #${nodeId}`;
    return (n.title && n.title !== n.type) ? String(n.title) : String(n.type || `节点 #${nodeId}`);
}

function focusNode(nodeId) {
    const c = app.canvas;
    const n = getNodeByIdSafe(nodeId);
    if (!c || !n) return;
    if (typeof c.centerOnNode === "function") c.centerOnNode(n);
    if (typeof c.selectNode === "function") c.selectNode(n);
    c.setDirty(true, true);
}

function focusGroup(group) {
    const c = app.canvas;
    const b = group && (group._bounding || group.bounding);
    if (!c || !b) return;
    const cx = b[0] + b[2] * 0.5;
    const cy = b[1] + b[3] * 0.5;
    if (c.ds && c.ds.offset && c.canvas) {
        const scale = c.ds.scale || 1;
        const dpr = window.devicePixelRatio || 1;
        // 必须用 CSS 逻辑尺寸，不能用物理像素 c.canvas.width（高分屏会严重偏移）
        const viewW = c.canvas.clientWidth || (c.canvas.width / dpr);
        const viewH = c.canvas.clientHeight || (c.canvas.height / dpr);
        c.ds.offset[0] = (viewW * 0.5) / scale - cx;
        c.ds.offset[1] = (viewH * 0.5) / scale - cy;
        c.setDirty(true, true);
    }
}

function findDirectorNode() {
    const g = app.graph;
    const nodes = g && (g._nodes || g.nodes);
    if (!Array.isArray(nodes)) return null;
    for (const n of nodes) {
        if (n && n.type === CAST_TYPE) return n;
    }
    return null;
}

function getDirectorLiveSnapshot() {
    const cast = findDirectorNode();
    let projName = "";
    let phase = "";
    let currentClip = "";
    let pendingSaves = 0;
    let queuedDebounces = 0;
    let storeInflight = false;
    let storeDirty = false;
    let optReconciling = false;

    if (cast) {
        try {
            projName = String((cast.h3ui && cast.h3ui.castName && cast.h3ui.castName()) || "").trim();
        } catch (_) {
            projName = "";
        }
        try {
            phase = projectStore.phaseOf(cast) || "boot";
        } catch (_) {
            phase = "";
        }
    }

    if (!projName && bzStore && bzStore._wanted && bzStore._wanted.size) {
        projName = Array.from(bzStore._wanted)[0] || "";
    }

    if (projName) {
        try {
            currentClip = bzStore.current(projName) || "";
            storeInflight = !!(bzStore._inflight && bzStore._inflight.has(projName));
            storeDirty = !!(bzStore._dirty && bzStore._dirty.has(projName));
            optReconciling = !!(bzStore._opt && bzStore._opt.has(projName));
        } catch (_) {}
        try {
            const pm = projectStore._pending && projectStore._pending.get(projName);
            if (pm) {
                pendingSaves = pm.size || 0;
                queuedDebounces = pm._fire ? Object.keys(pm._fire).length : 0;
            }
        } catch (_) {}
    }

    return {
        hasCast: !!cast,
        castId: cast ? String(cast.id) : null,
        projName,
        phase,
        currentClip,
        pendingSaves,
        queuedDebounces,
        storeInflight,
        storeDirty,
        optReconciling,
        globallyRendering: !!(projectStore && typeof projectStore.isGloballyRendering === "function" && projectStore.isGloballyRendering()),
    };
}

// ── 接口路由中文语义识别 ──────────────────────────────────────────────────────
function classifyRoute(rawUrl, method) {
    let path = String(rawUrl || "");
    let query = "";
    try {
        const u = new URL(path, window.location.origin);
        path = u.pathname;
        query = u.search;
    } catch (_) {
        const idx = path.indexOf("?");
        if (idx >= 0) {
            query = path.slice(idx);
            path = path.slice(0, idx);
        }
    }

    const m = String(method || "GET").toUpperCase();
    const dir = (m === "GET" || m === "HEAD") ? "down" : "up";

    // 跳过总控台自身轮询，防止刷屏
    if (path.startsWith("/banzhang/wf_monitor/")) return null;

    let scope = "system";
    let label = `${m} ${path}`;

    if (path.startsWith("/cglide/") || path.startsWith("/csglide_")) {
        scope = "director";
        if (path === "/cglide/store/rack") label = "导演台 · 媒体架落库";
        else if (path === "/cglide/store/desk") label = "导演台 · 文案台落库";
        else if (path === "/cglide/store/project") label = "导演台 · 拉取工程库";
        else if (path === "/cglide/store/segment") label = "导演台 · 读取段落绑定";
        else if (path === "/cglide/store/event") label = "导演台 · 写入编译流水";
        else if (path === "/cglide/store/events") label = "导演台 · 拉取审计流水";
        else if (path === "/cglide/store/health") label = "导演台 · 存储健康检查";
        else if (path.startsWith("/cglide/store/snapshot")) label = "导演台 · 还原点快照";
        else if (path === "/cglide/chain/film_summary") label = "导演台 · 拉取全片摘要";
        else if (path === "/cglide/chain/current") label = "导演台 · 切换当前段";
        else if (path === "/cglide/chain/stage") label = "导演台 · 同步阶段配置";
        else if (path.startsWith("/cglide/chain/board")) label = dir === "up" ? "导演台 · 保存分镜轨" : "导演台 · 读取分镜轨";
        else if (path.startsWith("/cglide/chain/transitions")) label = "导演台 · 转场参数同步";
        else if (path === "/cglide/chain/lock") label = "导演台 · 锁定状态同步";
        else if (path.startsWith("/cglide/chain/take")) label = "导演台 · 镜头版本同步";
        else if (path.startsWith("/cglide/chain/run_segments/")) label = "导演台 · 批跑调度指令";
        else if (path.startsWith("/cglide/chain/export_film")) label = "导演台 · 整片导出传输";
        else if (path === "/cglide/chain/import_video") label = "导演台 · 导入视频片段";
        else if (path === "/cglide/chain/sync_check") label = "导演台 · 导出前同步校验";
        else if (path === "/cglide/asset_upload") label = "导演台 · 上传素材文件";
        else if (path === "/cglide/adopt_output") label = "导演台 · 收编新成片";
        else if (path === "/cglide/recent_outputs") label = "导演台 · 扫描最近输出";
        else if (path.startsWith("/cglide/tailref/")) label = "导演台 · 尾帧参考提取";
        else if (path.startsWith("/cglide/join/")) label = "导演台 · 续接合成预览";
        else if (path.startsWith("/cglide/thumb")) return null; // 缩略图高频请求不刷屏
        else label = `导演台 · ${path.replace(/^\/cglide\//, "")}`;
    } else if (path.startsWith("/banzhang/")) {
        scope = "system";
        if (path.startsWith("/banzhang/audio/")) label = "音频工具 · 后台处理";
        else if (path.startsWith("/banzhang/hotreload/")) label = "热重载 · 模块同步";
        else label = `班长后台 · ${path.replace(/^\/banzhang\//, "")}`;
    } else if (path === "/prompt") {
        scope = "system";
        label = "ComfyUI · 提交执行队列";
    } else if (path.startsWith("/upload/")) {
        scope = "system";
        label = "ComfyUI · 上传素材";
    } else if (path === "/interrupt") {
        scope = "system";
        label = "ComfyUI · 中断运行";
    } else if (path === "/free") {
        scope = "system";
        label = "ComfyUI · 释放显存";
    } else {
        // 忽略静态资源、view、history 等无关常规请求
        return null;
    }

    let tag = "";
    if (query) {
        try {
            const sp = new URLSearchParams(query);
            const nm = sp.get("name") || "";
            const cid = sp.get("cid") || sp.get("clip") || "";
            tag = [nm, cid].filter(Boolean).join(" / ");
        } catch (_) {}
    }

    return { scope, dir, label, path, method: m, tag };
}

function extractBodyMeta(body) {
    let size = 0;
    let tag = "";
    if (!body) return { size, tag };
    if (typeof body === "string") {
        size = body.length;
        if (body.length < 250000 && body.trim().startsWith("{")) {
            try {
                const obj = JSON.parse(body);
                const nm = obj.name || obj.project || "";
                const cid = obj.cid || obj.clip || obj.id || "";
                tag = [nm, cid].filter(Boolean).join(" / ");
            } catch (_) {}
        }
    } else if (body instanceof FormData) {
        try {
            const nm = body.get("name") || body.get("subfolder") || "";
            const f = body.get("image") || body.get("file");
            if (f && typeof f === "object" && typeof f.size === "number") size = f.size;
            tag = String(nm || (f && f.name) || "");
        } catch (_) {}
    } else if (body instanceof Blob) {
        size = body.size;
    } else if (body instanceof ArrayBuffer) {
        size = body.byteLength;
    }
    return { size, tag };
}

const WS_KIND_ZH = {
    rack_saved: "媒体架落库完成",
    clip_added: "新增分段",
    clip_updated: "分段信息更新",
    clip_removed: "删除分段",
    clip_imported: "导入片段完成",
    clip_resized: "分段时长变更",
    segment_bound: "段词绑定落库",
    current: "切换当前段",
    board: "分镜轨落盘",
    transition: "转场参数落盘",
    reordered: "段落重排",
    renamed: "工程重命名",
    chain: "工程档案落盘",
};

// ── 画布分组扫描 ──────────────────────────────────────────────────────────────
function scanGraphStages() {
    const g = app.graph;
    if (!g) return { stages: [], nodeToStage: new Map(), totalNodes: 0 };

    const groups = Array.isArray(g._groups) ? [...g._groups] : [];
    const nodes = Array.isArray(g._nodes) ? g._nodes : [];
    const stages = groups
        .map((grp, idx) => {
            const b = grp._bounding || grp.bounding || [0, 0, 0, 0];
            return {
                id: `grp_${idx}`,
                title: String(grp.title || `阶段 ${idx + 1}`).trim(),
                x: b[0],
                y: b[1],
                bounding: b,
                groupRef: grp,
                nodeIds: [],
                activeCount: 0,
                allMuted: false,
            };
        })
        .sort((a, b) => (a.x - b.x) || (a.y - b.y));

    const miscIds = [];
    const nodeToStage = new Map();
    let totalActive = 0;

    for (const n of nodes) {
        if (!n) continue;
        if (n.type === NODE_TYPE || n.type === "Note" || n.type === "MarkdownNote") continue;
        totalActive += 1;
        const pos = n.pos || [0, 0];
        const sz = n.size || [120, 60];
        const cx = pos[0] + sz[0] * 0.5;
        const cy = pos[1] + sz[1] * 0.5;

        let matched = null;
        for (const st of stages) {
            const b = st.bounding;
            if (cx >= b[0] && cx <= b[0] + b[2] && cy >= b[1] && cy <= b[1] + b[3]) {
                matched = st;
                break;
            }
        }
        const nid = String(n.id);
        if (matched) {
            matched.nodeIds.push(nid);
            nodeToStage.set(nid, matched.id);
        } else {
            miscIds.push(nid);
            nodeToStage.set(nid, "grp_core");
        }
    }

    if (miscIds.length > 0) {
        const coreStage = {
            id: "grp_core",
            title: stages.length ? "核心流程" : "全部节点",
            x: -1e9,
            y: 0,
            bounding: null,
            groupRef: null,
            nodeIds: miscIds,
            activeCount: 0,
            allMuted: false,
        };
        stages.splice(Math.min(1, stages.length), 0, coreStage);
    }

    for (const st of stages) {
        let active = 0;
        for (const nid of st.nodeIds) {
            const n = getNodeByIdSafe(nid);
            if (n && n.mode !== 2 && n.mode !== 4) active += 1;
        }
        st.activeCount = active;
        st.allMuted = active === 0;
    }

    return { stages, nodeToStage, totalNodes: totalActive };
}

// ── 一键轻量体检（含导演台对齐检查）──────────────────────────────────────────
function runQuickPreflight() {
    const g = app.graph;
    const issues = [];
    if (!g || !Array.isArray(g._nodes)) return issues;

    const nodes = g._nodes;
    const links = g.links || {};

    for (const n of nodes) {
        if (!n || n.mode === 2 || n.mode === 4) continue;
        if (n.type === "BanZhang_RouteSwitch") {
            const selW = n.widgets?.find((w) => w.name === "selected");
            const sel = Number(selW?.value ?? 1);
            const key = `input_${sel}`;
            const inp = n.inputs?.find((i) => i.name === key);
            if (!inp || inp.link == null) {
                issues.push({
                    nodeId: String(n.id),
                    text: `「${n.title || "互斥选路器"}」当前选中第 ${sel} 路，但该端口没有连线。`,
                });
            } else {
                const lk = links[inp.link];
                const src = lk ? getNodeByIdSafe(lk.origin_id) : null;
                if (src && (src.mode === 2 || src.mode === 4)) {
                    issues.push({
                        nodeId: String(n.id),
                        text: `「${n.title || "互斥选路器"}」选中第 ${sel} 路，但上游「${src.title || src.type}」处于静音/旁路状态。`,
                    });
                }
            }
        }
        if (n.type === "banzhangVideoCombine") {
            const vis = (n.inputs || []).filter((i) =>
                ["🖼️ 图像", "🎬 视频文件", "🎞️ 帧流", "images", "video", "frame_stream"].includes(i.name) && i.link != null
            );
            if (!vis.length) {
                issues.push({
                    nodeId: String(n.id),
                    text: `视频合并节点「${n.title || `#${n.id}`}」未静音，但未接入任何画面或视频输入。`,
                });
            }
        }
        if (n.type === "BanZhang_H3VAEDecodeFast") {
            const tw = n.widgets?.find((w) => w.name === "时间分块" || w.name === "temporal_tiling");
            if (tw && (tw.value === "关" || tw.value === false || tw.value === "off")) {
                issues.push({
                    nodeId: String(n.id),
                    text: `「${n.title || "H3 VAE 快速解码"}」关闭了时间分块，长视频解码易显存吃紧或变慢。`,
                });
            }
        }
        if (n.type === CAST_TYPE) {
            const snap = getDirectorLiveSnapshot();
            if (!snap.projName) {
                issues.push({
                    nodeId: String(n.id),
                    text: "导演台当前工程名为空，直接运行会被提交门禁拦截或无法正确归档。",
                });
            } else if (snap.pendingSaves > 0 || snap.queuedDebounces > 0) {
                issues.push({
                    nodeId: String(n.id),
                    text: `导演台工程「${snap.projName}」仍有 ${snap.pendingSaves + snap.queuedDebounces} 笔编辑正在等待落盘，建议稍等 1 秒再运行。`,
                });
            }
        }
    }

    if (WM.sys.vram_total_gb > 0 && WM.sys.vram_used_gb / WM.sys.vram_total_gb > 0.88) {
        issues.push({
            nodeId: null,
            text: `当前显存占用已达 ${WM.sys.vram_used_gb.toFixed(1)}/${WM.sys.vram_total_gb.toFixed(1)} GB，建议先清理显存再运行。`,
        });
    }
    if (WM.txErrorCount > 0 && WM.transfers[0] && WM.transfers[0].status === "err") {
        issues.push({
            nodeId: null,
            text: `最近后台数据传输失败（${WM.transfers[0].label}：${WM.transfers[0].statusText}），请切到「📡 数据传输」查看。`,
        });
    }
    return issues;
}

// ── 前端兜底错误翻译 ──────────────────────────────────────────────────────────
function localDiagnose(err) {
    const msg = String(err.exception_message || "");
    const low = (String(err.exception_type || "") + " " + msg).toLowerCase();
    if (low.includes("out of memory") || low.includes("显存不足")) {
        return {
            category: "显存不足",
            title: "显卡显存不够用了（OOM）",
            cause: "当前节点显存需求超出剩余容量。",
            fixes: ["开启 H3 VAE 时间分块/帧流模式，或调高显存优化档位后重试。"],
        };
    }
    if (low.includes("value not in list") || low.includes("filenotfound") || low.includes("no such file")) {
        return {
            category: "文件缺失",
            title: "找不到所需的模型或素材文件",
            cause: "节点选中的文件名在本地目录不存在。",
            fixes: ["定位到报错节点，重新下拉选择本机已有文件。"],
        };
    }
    return {
        category: "运行异常",
        title: "节点执行遇到错误",
        cause: msg.split("\n")[0].slice(0, 160) || "未知错误",
        fixes: ["点击「定位节点」检查输入连线与参数设置。"],
    };
}

// ── 全局监控状态中心（单实例，多节点共享，按版本号增量刷新）────────────────────
const WM = {
    instances: new Set(),
    bound: false,
    pollTimer: null,
    tickTimer: null,
    pollCounter: 0,

    status: "idle", // idle | running | done | error | interrupted
    activePromptId: "",
    runStartTs: 0,
    runElapsed: 0,
    peakVramGb: 0,

    currentNodeId: null,
    currentNodeStart: 0,
    stepVal: 0,
    stepMax: 0,
    sampleStats: null, // { step, total, sigma, delta, step_ms, ts }

    stages: [],
    nodeToStage: new Map(),
    stageState: {},
    nodeDurations: {},

    errorInfo: null,
    preflightResult: null,
    logs: [],
    history: [],

    // 后台数据传输状态
    wsState: "online", // online | reconnecting | offline
    wsLastTs: 0,
    transfers: [], // [{ id, ts, scope, dir, label, tag, status: pending|ok|err, statusText, ms, bytes }]
    txSeq: 0,
    txInflight: 0,
    txErrorCount: 0,
    directorBackend: null, // { name, available, backend, db_ok, event_count, recent_events }

    // 神经网络突触脉冲状态（仅在「📡 数据传输」Tab 激活时驱动动画）
    pulses: [], // [{ hops: [[from, to, rev], ...], color, born, dur, err }]
    edgeHitAt: {}, // "a->b" -> { ts, color, err }
    nodeHitAt: {}, // nodeId -> { ts, color, err }
    netRafId: 0,
    lastFlowText: "",
    lastFlowTs: 0,
    lastProgPulseAt: 0,

    sys: {
        vram_used_gb: 0,
        vram_total_gb: 0,
        ram_used_gb: 0,
        ram_total_gb: 0,
        gpu_util: 0,
        gpu_temp: 0,
        gpu_name: "",
    },

    // 局部脏版本号（避免整树重建）
    vStages: 0,
    vPreflight: 0,
    vError: 0,
    vTop: 0,
    vTx: 0,
    vHist: 0,
    vLog: 0,
};

function addLog(msg, level = "info") {
    WM.logs.unshift({ t: fmtClock(Date.now()), msg, level });
    if (WM.logs.length > MAX_LOGS) WM.logs.length = MAX_LOGS;
    WM.vLog += 1;
}

function pushTransfer(item) {
    WM.transfers.unshift(item);
    if (WM.transfers.length > MAX_TRANSFERS) WM.transfers.length = MAX_TRANSFERS;
    WM.vTx += 1;
    scheduleUpdateAll();
}

function markTransferChanged() {
    WM.vTx += 1;
    scheduleUpdateAll();
}

function finalizeCurrentNode(now, isEndOfRun = false) {
    if (!WM.currentNodeId || !WM.currentNodeStart) return;
    const nid = String(WM.currentNodeId);
    const dt = Math.max(0, (now - WM.currentNodeStart) / 1000);
    const n = getNodeByIdSafe(nid);
    const prev = WM.nodeDurations[nid];
    WM.nodeDurations[nid] = {
        id: nid,
        name: getNodeDisplayName(nid),
        type: n?.type || prev?.type || "",
        dur: (prev?.dur || 0) + dt,
        cached: false,
    };
    WM.vTop += 1;

    const sid = WM.nodeToStage.get(nid);
    if (sid && WM.stageState[sid]) {
        const stObj = WM.stageState[sid];
        stObj.elapsed += dt;
        stObj.doneNodes.add(nid);
        const stageDef = WM.stages.find((s) => s.id === sid);
        const targetCnt = stageDef ? stageDef.activeCount : 1;
        // 仅当该阶段活跃节点均已执行/缓存，或整轮结束时才标绿，避免提前变绿
        if (stObj.status === "running") {
            if (isEndOfRun || (targetCnt > 0 && stObj.doneNodes.size >= targetCnt)) {
                stObj.status = "done";
            }
        }
        WM.vStages += 1;
    }
    WM.currentNodeId = null;
    WM.currentNodeStart = 0;
    WM.stepVal = 0;
    WM.stepMax = 0;
}

function completeRun(now) {
    if (WM.status !== "running") return;
    finalizeCurrentNode(now, true);
    for (const sid of Object.keys(WM.stageState)) {
        const stObj = WM.stageState[sid];
        if (stObj.status === "running" || (stObj.status === "pending" && stObj.doneNodes.size > 0)) {
            stObj.status = "done";
        }
    }
    WM.vStages += 1;
    WM.runElapsed = WM.runStartTs ? Math.max(0, (now - WM.runStartTs) / 1000) : 0;
    WM.status = "done";
    WM.sampleStats = null;
    addLog(`工作流执行完成，总耗时 ${fmtSec(WM.runElapsed)}`, "ok");
    recordHistory("done");
    scheduleUpdateAll();
}

function recordHistory(status, errTitle = "") {
    const totalSec = WM.runElapsed;
    const top3 = Object.values(WM.nodeDurations)
        .filter((x) => !x.cached && x.dur > 0.01)
        .sort((a, b) => b.dur - a.dur)
        .slice(0, 3)
        .map((x) => ({ name: x.name, dur: Number(x.dur.toFixed(2)) }));

    const entry = {
        id: `run_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
        ts: Date.now(),
        status,
        totalSec: Number(totalSec.toFixed(2)),
        peakVramGb: Number(WM.peakVramGb.toFixed(2)),
        top3,
        errTitle,
    };
    WM.history.unshift(entry);
    if (WM.history.length > MAX_HISTORY) WM.history.length = MAX_HISTORY;
    WM.vHist += 1;

    for (const node of WM.instances) {
        persistNodeState(node);
    }
}

let _rafQueued = false;
function scheduleUpdateAll() {
    if (_rafQueued) return;
    _rafQueued = true;
    requestAnimationFrame(() => {
        _rafQueued = false;
        for (const node of WM.instances) {
            updatePanel(node);
        }
    });
}

// ── 神经网络数据流拓扑定义（3 层 9 神经元，全中文大白话 + 悬停说明）──────────
const SVG_NS = "http://www.w3.org/2000/svg";
const NET_COL_HEADERS = [
    { x: 72,  text: "① 你操作的面板" },
    { x: 239, text: "② 数据传输通道" },
    { x: 407, text: "③ 后台与硬盘" },
];
const NET_NODES = [
    // 左层：前端操作面板
    { id: "n_cast",   col: 0, x: 10,  y: 26,  w: 124, h: 46, title: "🎬 导演台",        sub: "待机",       accent: "#0A84FF", tip: "导演台主控面板：管理工程名、切换分段、渲染与导出" },
    { id: "n_rack",   col: 0, x: 10,  y: 84,  w: 124, h: 46, title: "📝 文案 / 媒体架", sub: "已同步",     accent: "#64D2FF", tip: "文案台与媒体架：编辑提示词、放参考图/视频/音频后自动存盘" },
    { id: "n_queue",  col: 0, x: 10,  y: 142, w: 124, h: 46, title: "▶️ 画布运行",      sub: "空闲",       accent: "#30D158", tip: "点击运行工作流时，把画布参数提交给后台算图" },
    // 中层：传输通道
    { id: "n_http",   col: 1, x: 180, y: 26,  w: 118, h: 46, title: "💾 保存与读取",    sub: "空闲",       accent: "#0A84FF", tip: "负责把你的修改保存到硬盘，或从硬盘读取工程与素材" },
    { id: "n_ws",     col: 1, x: 180, y: 84,  w: 118, h: 46, title: "⚡ 实时推送",      sub: "已连接",     accent: "#BF5AF2", tip: "后台算图进度、采样步数、导演台变更会通过这里实时推回界面" },
    { id: "n_store",  col: 1, x: 180, y: 142, w: 118, h: 46, title: "🔄 画面同步",      sub: "已对齐",     accent: "#30D158", tip: "让导演台、文案台、媒体架三个面板始终保持同一分段的数据" },
    // 右层：后台与硬盘
    { id: "n_db",     col: 2, x: 344, y: 26,  w: 126, h: 46, title: "🗄️ 工程存档",      sub: "未检出",     accent: "#FF9F0A", tip: "存放导演台每个分段、提示词、分镜轨的本地数据库/档案" },
    { id: "n_disk",   col: 2, x: 344, y: 84,  w: 126, h: 46, title: "📁 素材与成片",    sub: "就绪",       accent: "#64D2FF", tip: "硬盘上的参考图、上传视频、生成的分段成片与导出视频" },
    { id: "n_engine", col: 2, x: 344, y: 142, w: 126, h: 46, title: "⚙️ 渲染引擎",      sub: "空闲",       accent: "#30D158", tip: "ComfyUI 显卡推理引擎，负责模型加载、采样与视频解码" },
];
const NET_NODE_MAP = Object.fromEntries(NET_NODES.map((n) => [n.id, n]));

// 无向基础突触连接（动画可正向/反向流动）
const NET_EDGES = [
    ["n_cast",  "n_http"],
    ["n_cast",  "n_ws"],
    ["n_cast",  "n_store"],
    ["n_rack",  "n_http"],
    ["n_rack",  "n_store"],
    ["n_queue", "n_http"],
    ["n_queue", "n_ws"],
    ["n_http",  "n_db"],
    ["n_http",  "n_disk"],
    ["n_http",  "n_engine"],
    ["n_ws",    "n_db"],
    ["n_ws",    "n_engine"],
    ["n_store", "n_db"],
];

function edgeKey(a, b) {
    return `${a}->${b}`;
}

function routeToSynapse(path, dir) {
    const p = String(path || "");
    if (p === "/cglide/store/rack" || p === "/cglide/store/desk") {
        return { hops: [["n_rack", "n_http", false], ["n_http", "n_db", false]], color: "#0A84FF" };
    }
    if (p === "/cglide/chain/film_summary" || p === "/cglide/store/project" || p === "/cglide/store/segment") {
        return { hops: [["n_store", "n_db", true], ["n_cast", "n_store", true]], color: "#30D158" };
    }
    if (p === "/cglide/asset_upload" || p === "/cglide/adopt_output" || p.startsWith("/cglide/chain/export_film") || p === "/cglide/chain/import_video" || p.startsWith("/cglide/tailref/") || p.startsWith("/cglide/join/")) {
        const rev = dir === "down";
        return rev
            ? { hops: [["n_http", "n_disk", true], ["n_cast", "n_http", true]], color: "#30D158" }
            : { hops: [["n_cast", "n_http", false], ["n_http", "n_disk", false]], color: "#64D2FF" };
    }
    if (p.startsWith("/cglide/")) {
        const rev = dir === "down";
        return rev
            ? { hops: [["n_http", "n_db", true], ["n_cast", "n_http", true]], color: "#30D158" }
            : { hops: [["n_cast", "n_http", false], ["n_http", "n_db", false]], color: "#0A84FF" };
    }
    if (p.startsWith("/upload/")) {
        return { hops: [["n_queue", "n_http", false], ["n_http", "n_disk", false]], color: "#64D2FF" };
    }
    return {
        hops: dir === "down"
            ? [["n_http", "n_engine", true], ["n_queue", "n_http", true]]
            : [["n_queue", "n_http", false], ["n_http", "n_engine", false]],
        color: dir === "down" ? "#30D158" : "#0A84FF",
    };
}

function emitSynapsePulse(hops, color, isErr = false, summaryText = "") {
    if (!Array.isArray(hops) || !hops.length) return;
    const now = performance.now();
    const useColor = isErr ? "#FF453A" : color;
    for (const [a, b] of hops) {
        WM.edgeHitAt[edgeKey(a, b)] = { ts: now, color: useColor, err: isErr };
        WM.nodeHitAt[a] = { ts: now, color: useColor, err: isErr };
        WM.nodeHitAt[b] = { ts: now, color: useColor, err: isErr };
    }
    if (summaryText) {
        WM.lastFlowText = summaryText;
        WM.lastFlowTs = Date.now();
    }
    WM.pulses.push({ hops, color: useColor, born: now, dur: isErr ? 1600 : 1250, err: isErr });
    if (WM.pulses.length > 22) WM.pulses.shift();
    ensureNetAnim();
}

function hasVisibleTransferTab() {
    if (document.hidden) return false;
    for (const node of WM.instances) {
        if (!node.flags?.collapsed && node._bzWmTab === "transfer" && node._bzUi?.net) return true;
    }
    return false;
}

function ensureNetAnim() {
    if (WM.netRafId || !hasVisibleTransferTab()) return;
    const tick = (now) => {
        WM.netRafId = 0;
        if (!hasVisibleTransferTab()) return;

        // 清理过期脉冲
        WM.pulses = WM.pulses.filter((p) => (now - p.born) < p.dur);

        let anyHot = WM.pulses.length > 0;
        for (const node of WM.instances) {
            if (!node.flags?.collapsed && node._bzWmTab === "transfer" && node._bzUi?.net) {
                const hot = renderNeuralFrame(node._bzUi.net, now);
                if (hot) anyHot = true;
            }
        }
        if (anyHot) {
            WM.netRafId = requestAnimationFrame(tick);
        }
    };
    WM.netRafId = requestAnimationFrame(tick);
}

// ── 旁路观测 api.fetchApi（透明无侵入，监控后台数据收发）─────────────────────
function installFetchObserver() {
    if (!api || typeof api.fetchApi !== "function") return;
    if (api.fetchApi[FETCH_WRAP_KEY]) return;

    const origFetch = api.fetchApi.bind(api);
    const wrapped = function (route, options) {
        const method = (options && options.method) || "GET";
        const meta = classifyRoute(route, method);
        if (!meta) return origFetch(route, options);

        const bodyMeta = extractBodyMeta(options && options.body);
        const syn = routeToSynapse(meta.path, meta.dir);
        const rec = {
            id: ++WM.txSeq,
            ts: Date.now(),
            scope: meta.scope,
            dir: meta.dir,
            label: meta.label,
            tag: bodyMeta.tag || meta.tag || "",
            status: "pending",
            statusText: "传输中",
            ms: 0,
            bytes: bodyMeta.size || 0,
        };
        const t0 = performance.now();
        WM.txInflight += 1;
        emitSynapsePulse(syn.hops, syn.color, false, `${meta.dir === "up" ? "正在保存/发送" : "正在读取"}：${meta.label}${rec.tag ? ` (${rec.tag})` : ""}`);
        pushTransfer(rec);

        const p = origFetch(route, options);
        return Promise.resolve(p).then(
            (resp) => {
                WM.txInflight = Math.max(0, WM.txInflight - 1);
                rec.ms = performance.now() - t0;
                const cl = resp && resp.headers && resp.headers.get && resp.headers.get("content-length");
                if (cl && Number(cl) > 0 && !rec.bytes) rec.bytes = Number(cl);
                if (resp && resp.ok) {
                    rec.status = "ok";
                    rec.statusText = `${resp.status}`;
                    WM.lastFlowText = `✅ 已完成：${rec.label}${rec.tag ? ` (${rec.tag})` : ""} · ${fmtMs(rec.ms)}`;
                    WM.lastFlowTs = Date.now();
                } else {
                    rec.status = "err";
                    rec.statusText = resp ? `HTTP ${resp.status}` : "异常";
                    WM.txErrorCount += 1;
                    emitSynapsePulse(syn.hops, "#FF453A", true, `❌ 传输失败：${rec.label} [${rec.statusText}]`);
                    addLog(`传输失败：${rec.label}${rec.tag ? ` (${rec.tag})` : ""} [${rec.statusText}]`, "err");
                }
                markTransferChanged();
                return resp;
            },
            (err) => {
                WM.txInflight = Math.max(0, WM.txInflight - 1);
                rec.ms = performance.now() - t0;
                rec.status = "err";
                rec.statusText = "网络断开";
                WM.txErrorCount += 1;
                emitSynapsePulse(syn.hops, "#FF453A", true, `❌ 网络中断：${rec.label}`);
                addLog(`传输中断：${rec.label}（${err?.message || "请求失败"}）`, "err");
                markTransferChanged();
                throw err;
            }
        );
    };
    wrapped[FETCH_WRAP_KEY] = true;
    api.fetchApi = wrapped;
}

function readWsState() {
    try {
        const sock = api && api.socket;
        if (!sock) return "offline";
        if (sock.readyState === 1) return "online";
        if (sock.readyState === 0) return "reconnecting";
        return "offline";
    } catch (_) {
        return "online";
    }
}

function resetStagesFromGraph() {
    const snap = scanGraphStages();
    WM.stages = snap.stages;
    WM.nodeToStage = snap.nodeToStage;
    WM.stageState = {};
    for (const st of WM.stages) {
        WM.stageState[st.id] = {
            status: st.allMuted ? "muted" : "pending",
            elapsed: 0,
            doneNodes: new Set(),
            cachedCount: 0,
            errorNodeId: null,
        };
    }
    WM.vStages += 1;
}

function ensureGlobalListeners() {
    if (WM.bound) return;
    WM.bound = true;

    installFetchObserver();

    api.addEventListener("status", () => {
        WM.wsState = readWsState();
        WM.wsLastTs = Date.now();
        scheduleUpdateAll();
    });

    // 导演台后端落盘 WS 广播
    api.addEventListener("bz.chain.event", (ev) => {
        const d = (ev && ev.detail) || {};
        WM.wsLastTs = Date.now();
        WM.wsState = "online";
        const kind = String(d.type || "chain");
        const zh = WS_KIND_ZH[kind] || kind;
        const tag = [d.name, d.clip].filter(Boolean).join(" / ");
        emitSynapsePulse([["n_ws", "n_db", true], ["n_cast", "n_ws", true]], "#BF5AF2", false, `⚡ 后台推送：工程存档通知导演台「${zh}」`);
        pushTransfer({
            id: ++WM.txSeq,
            ts: Date.now(),
            scope: "director",
            dir: "ws",
            label: `导演台广播 · ${zh}`,
            tag,
            status: "ok",
            statusText: "WS",
            ms: 0,
            bytes: 0,
        });
    });

    // bzStore 对账完成事件
    if (bzStore && typeof bzStore.addEventListener === "function") {
        bzStore.addEventListener(STORE_FILM_EVENT, (ev) => {
            const d = (ev && ev.detail) || {};
            if (d.reason === "reconcile" || d.reason === "set_current") {
                emitSynapsePulse([["n_store", "n_db", true], ["n_cast", "n_store", true]], "#30D158", false, "🔄 画面同步：导演台与工程存档已对齐");
                WM.vTx += 1;
                scheduleUpdateAll();
            }
        });
    }

    // H3 / 导演台实时采样统计流
    api.addEventListener("minimax_h3_preview_stats", (ev) => {
        const d = (ev && ev.detail) || {};
        WM.wsLastTs = Date.now();
        if (d.phase === "end") {
            WM.sampleStats = null;
        } else if (d.phase === "start" || d.phase === "progress") {
            WM.sampleStats = {
                step: d.step,
                total: d.total,
                sigma: d.sigma,
                delta: d.delta,
                step_ms: d.step_ms,
                ts: Date.now(),
            };
            emitSynapsePulse([["n_ws", "n_engine", true], ["n_cast", "n_ws", true]], "#BF5AF2", false, `⚡ 采样流：引擎推送第 ${d.step}/${d.total} 步到导演台`);
        }
        scheduleUpdateAll();
    });

    api.addEventListener("execution_start", (ev) => {
        resetStagesFromGraph();
        WM.activePromptId = String(ev?.detail?.prompt_id || `p_${Date.now()}`);
        WM.status = "running";
        WM.runStartTs = Date.now();
        WM.runElapsed = 0;
        WM.peakVramGb = WM.sys.vram_used_gb || 0;
        WM.currentNodeId = null;
        WM.currentNodeStart = 0;
        WM.stepVal = 0;
        WM.stepMax = 0;
        WM.sampleStats = null;
        WM.nodeDurations = {};
        WM.errorInfo = null;
        WM.vTop += 1;
        WM.vError += 1;
        emitSynapsePulse([["n_queue", "n_http", false], ["n_http", "n_engine", false]], "#0A84FF", false, "▶️ 画布运行：已提交任务到后台渲染引擎");
        addLog(`开始执行工作流（共 ${WM.stages.length} 个阶段）`, "info");
        scheduleUpdateAll();
    });

    api.addEventListener("execution_cached", (ev) => {
        const list = ev?.detail?.nodes || [];
        for (const rawId of list) {
            const nid = String(rawId);
            const n = getNodeByIdSafe(nid);
            WM.nodeDurations[nid] = {
                id: nid,
                name: getNodeDisplayName(nid),
                type: n?.type || "",
                dur: 0,
                cached: true,
            };
            const sid = WM.nodeToStage.get(nid);
            if (sid && WM.stageState[sid]) {
                WM.stageState[sid].cachedCount += 1;
                WM.stageState[sid].doneNodes.add(nid);
                if (WM.stageState[sid].status === "pending") {
                    WM.stageState[sid].status = "cached";
                }
            }
        }
        if (list.length) {
            WM.vStages += 1;
            addLog(`${list.length} 个节点命中缓存，自动跳过重算`, "info");
            scheduleUpdateAll();
        }
    });

    api.addEventListener("executing", (ev) => {
        const now = Date.now();
        WM.wsLastTs = now;
        const rawDetail = ev?.detail;
        const rawId = (rawDetail && typeof rawDetail === "object") ? rawDetail.node : rawDetail;

        if (rawId === null || rawId === undefined) {
            completeRun(now);
            return;
        }

        // 兜底：若中途刷新页面错过 execution_start，自动补齐运行态
        if (WM.status !== "running") {
            resetStagesFromGraph();
            WM.status = "running";
            WM.runStartTs = now;
            WM.runElapsed = 0;
            WM.peakVramGb = WM.sys.vram_used_gb || 0;
            WM.errorInfo = null;
            WM.vError += 1;
        } else {
            finalizeCurrentNode(now, false);
        }

        const nid = String(rawId);
        WM.currentNodeId = nid;
        WM.currentNodeStart = now;
        WM.stepVal = 0;
        WM.stepMax = 0;

        if (!WM.stages.length) resetStagesFromGraph();
        const sid = WM.nodeToStage.get(nid);
        if (sid) {
            if (!WM.stageState[sid]) {
                WM.stageState[sid] = { status: "running", elapsed: 0, doneNodes: new Set(), cachedCount: 0, errorNodeId: null };
            } else {
                WM.stageState[sid].status = "running";
            }
            WM.vStages += 1;
        }
        const curTitle = getNodeDisplayName(nid);
        emitSynapsePulse([["n_ws", "n_engine", true], ["n_queue", "n_ws", true]], "#BF5AF2", false, `⚙️ 渲染引擎正在执行：${curTitle}`);
        addLog(`正在执行：${curTitle}`, "info");
        scheduleUpdateAll();
    });

    api.addEventListener("execution_success", () => {
        emitSynapsePulse([["n_ws", "n_engine", true], ["n_queue", "n_ws", true]], "#30D158", false, "✅ 渲染引擎已完成本次工作流");
        completeRun(Date.now());
    });

    api.addEventListener("progress", (ev) => {
        const d = ev?.detail || {};
        if (typeof d.value === "number" && typeof d.max === "number" && d.max > 0) {
            WM.stepVal = d.value;
            WM.stepMax = d.max;
            const now = performance.now();
            if (now - WM.lastProgPulseAt > 650) {
                WM.lastProgPulseAt = now;
                emitSynapsePulse([["n_ws", "n_engine", true], ["n_queue", "n_ws", true]], "#BF5AF2", false, `⚡ 实时推送进度：${d.value} / ${d.max} 步`);
            }
            scheduleUpdateAll();
        }
    });

    api.addEventListener("execution_interrupted", () => {
        const now = Date.now();
        finalizeCurrentNode(now, false);
        WM.runElapsed = WM.runStartTs ? Math.max(0, (now - WM.runStartTs) / 1000) : 0;
        WM.status = "interrupted";
        WM.sampleStats = null;
        addLog(`已手动中断运行（已用时 ${fmtSec(WM.runElapsed)}）`, "warn");
        recordHistory("interrupted", "手动中断");
        scheduleUpdateAll();
    });

    api.addEventListener("execution_error", async (ev) => {
        const now = Date.now();
        const d = ev?.detail || {};
        const errPromptId = String(d.prompt_id || WM.activePromptId || "");
        finalizeCurrentNode(now, false);
        WM.runElapsed = WM.runStartTs ? Math.max(0, (now - WM.runStartTs) / 1000) : 0;
        WM.status = "error";
        WM.sampleStats = null;

        const nid = String(d.node_id || WM.currentNodeId || "");
        const nTitle = getNodeDisplayName(nid);
        const sid = WM.nodeToStage.get(nid);
        if (sid && WM.stageState[sid]) {
            WM.stageState[sid].status = "error";
            WM.stageState[sid].errorNodeId = nid;
            WM.vStages += 1;
        }

        const tbArr = Array.isArray(d.traceback) ? d.traceback : [];
        const rawText = [
            `${d.exception_type || "Error"}: ${d.exception_message || ""}`,
            ...tbArr.slice(-10),
        ].join("\n").trim();

        let diag = localDiagnose(d);
        WM.errorInfo = {
            promptId: errPromptId,
            nodeId: nid,
            nodeTitle: nTitle,
            nodeType: d.node_type || "",
            diag,
            raw: rawText,
        };
        WM.vError += 1;
        addLog(`报错于「${nTitle}」：${diag.title}`, "err");
        scheduleUpdateAll();

        try {
            const resp = await api.fetchApi("/banzhang/wf_monitor/diagnose", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    exception_type: d.exception_type || "",
                    exception_message: d.exception_message || "",
                    node_type: d.node_type || "",
                    node_title: nTitle,
                    node_id: nid,
                    traceback: tbArr,
                }),
            });
            if (resp.ok) {
                const serverDiag = await resp.json();
                // 防止用户已开启新一轮运行后被旧诊断响应覆盖
                if (serverDiag && serverDiag.title && WM.errorInfo && WM.errorInfo.promptId === errPromptId) {
                    WM.errorInfo.diag = serverDiag;
                    diag = serverDiag;
                    WM.vError += 1;
                }
            }
        } catch (_) {}

        if (WM.status === "error" && WM.errorInfo && WM.errorInfo.promptId === errPromptId) {
            recordHistory("error", diag.title || "执行出错");
            scheduleUpdateAll();
        }
    });
}

function ensureTimers() {
    if (!WM.pollTimer) {
        const fetchSys = async () => {
            if (!WM.instances.size || document.hidden) return;
            WM.wsState = readWsState();
            WM.pollCounter += 1;
            try {
                const resp = await api.fetchApi("/banzhang/wf_monitor/sysinfo");
                if (resp.ok) {
                    const data = await resp.json();
                    if (data && typeof data.vram_total_gb === "number") {
                        WM.sys = data;
                        if (WM.status === "running" && data.vram_used_gb > WM.peakVramGb) {
                            WM.peakVramGb = data.vram_used_gb;
                        }
                    }
                }
            } catch (_) {}

            // 每 4 轮（约 4.8s）顺带拉一次导演台后台存储健康态
            if (WM.pollCounter % 4 === 1) {
                const snap = getDirectorLiveSnapshot();
                if (snap.projName) {
                    try {
                        const dr = await api.fetchApi(
                            "/banzhang/wf_monitor/director_status?name=" + encodeURIComponent(snap.projName)
                        );
                        if (dr.ok) {
                            WM.directorBackend = await dr.json();
                            WM.vTx += 1;
                        }
                    } catch (_) {}
                } else {
                    WM.directorBackend = null;
                }
            }
            scheduleUpdateAll();
        };
        fetchSys();
        WM.pollTimer = setInterval(fetchSys, 1200);
    }

    if (!WM.tickTimer) {
        WM.tickTimer = setInterval(() => {
            if (!WM.instances.size || WM.status !== "running") return;
            WM.runElapsed = WM.runStartTs ? Math.max(0, (Date.now() - WM.runStartTs) / 1000) : 0;
            scheduleUpdateAll();
        }, 500);
    }
}

function stopTimersIfUnused() {
    if (WM.instances.size > 0) return;
    if (WM.pollTimer) {
        clearInterval(WM.pollTimer);
        WM.pollTimer = null;
    }
    if (WM.tickTimer) {
        clearInterval(WM.tickTimer);
        WM.tickTimer = null;
    }
    if (WM.netRafId) {
        cancelAnimationFrame(WM.netRafId);
        WM.netRafId = 0;
    }
}

// ── 持久化（双写 properties 优先 + widget 兜底）──────────────────────────────
function persistNodeState(node) {
    const payload = JSON.stringify({
        tab: node._bzWmTab || "top",
        txFilter: node._bzWmTxFilter || "all",
        history: WM.history.slice(0, MAX_HISTORY),
    });
    if (node.properties) node.properties["bz_wm_state"] = payload;
    const w = node.widgets?.find((x) => x.name === "monitor_state");
    if (w) w.value = payload;
}

function restoreNodeState(node, isConfigure = false) {
    let raw = null;
    if (node.properties && typeof node.properties["bz_wm_state"] === "string") {
        raw = node.properties["bz_wm_state"];
    } else {
        const w = node.widgets?.find((x) => x.name === "monitor_state");
        if (w && typeof w.value === "string") raw = w.value;
    }
    if (!raw) return;
    try {
        const obj = JSON.parse(raw);
        if (obj && typeof obj === "object") {
            if (["top", "transfer", "history", "log"].includes(obj.tab)) {
                node._bzWmTab = obj.tab;
            }
            if (["all", "director", "err"].includes(obj.txFilter)) {
                node._bzWmTxFilter = obj.txFilter;
            }
            if (Array.isArray(obj.history) && (isConfigure || !WM.history.length)) {
                WM.history = obj.history.slice(0, MAX_HISTORY);
                WM.vHist += 1;
            }
        }
    } catch (_) {}
}

// ── 隐藏原生 widget（绝不改 widget.type）────────────────────────────────────
function hideStateWidget(node) {
    const w = node.widgets?.find((x) => x.name === "monitor_state");
    if (!w) return;
    w.hidden = true;
    w.computeSize = () => [0, -4];
    w.draw = () => {};
    w.mouse = () => {};
    w.serializeValue = () => JSON.stringify({
        tab: node._bzWmTab || "top",
        txFilter: node._bzWmTxFilter || "all",
        history: WM.history.slice(0, MAX_HISTORY),
    });
}

// ── 高度实测推导（不记忆高度，仅记忆宽度，且不干扰折叠态）────────────────────
function syncNodeSizeFromDom(node) {
    if (!node || !node._bzRoot) return;
    if (node.flags && node.flags.collapsed) return;

    const targetW = Math.max(MIN_W, Number(node.properties?.["bz_wm_w"] || DEFAULT_W));
    const measured = Math.ceil(node._bzRoot.offsetHeight || node._bzRoot.scrollHeight || 0);
    const panelH = Math.max(260, measured > 40 ? measured + 4 : (node._bzWmHeight || 320));
    node._bzWmHeight = panelH;

    if (node._bzDomW) {
        node._bzDomW.computeSize = () => [targetW, panelH];
        if (node._bzDomW.options) {
            node._bzDomW.options.getMinHeight = () => panelH;
        }
    }

    const targetH = panelH + 40;
    const curW = node.size ? node.size[0] : 0;
    const curH = node.size ? node.size[1] : 0;
    if (Math.abs(curW - targetW) > 1 || Math.abs(curH - targetH) > 2) {
        node._bz_fixingW = true;
        try {
            node.setSize([targetW, targetH]);
        } finally {
            node._bz_fixingW = false;
        }
        node.setDirtyCanvas(true, true);
    }
}

function scheduleHeightSync(node) {
    if (!node || node._bzSizeRaf) return;
    node._bzSizeRaf = requestAnimationFrame(() => {
        node._bzSizeRaf = 0;
        syncNodeSizeFromDom(node);
    });
}

function buildCopyReportText() {
    const e = WM.errorInfo;
    if (!e) return "";
    const snap = getDirectorLiveSnapshot();
    const lines = [
        "【班长工作流总控台 · 排错报告】",
        `· 时间：${new Date().toLocaleString()}`,
        `· 显卡：${WM.sys.gpu_name || "未知"} | 显存：${WM.sys.vram_used_gb.toFixed(1)}/${WM.sys.vram_total_gb.toFixed(1)} GB | 内存：${WM.sys.ram_used_gb.toFixed(1)}/${WM.sys.ram_total_gb.toFixed(1)} GB`,
        snap.hasCast ? `· 导演台：工程=${snap.projName || "未命名"} | 段=${snap.currentClip || "-"} | 阶段=${snap.phase || "-"} | 待落盘=${snap.pendingSaves + snap.queuedDebounces}` : "",
        `· 出错节点：${e.nodeTitle} (#${e.nodeId} / ${e.nodeType})`,
        `· 诊断结论：[${e.diag?.category || "异常"}] ${e.diag?.title || ""}`,
        `· 原因分析：${e.diag?.cause || ""}`,
        "· 原始异常摘要：",
        (e.raw || "").slice(0, 900),
    ].filter(Boolean);
    return lines.join("\n");
}

// ── 神经网络数据流 SVG 构建与增量渲染（常驻不重建，脉冲零 GC）────────────────
function svgEl(tag, attrs = {}) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
        el.setAttribute(k, String(v));
    }
    return el;
}

function buildNeuralView() {
    const wrap = document.createElement("div");
    wrap.className = "bzwm-net-wrap bzwm-hidden";

    // 新人一眼看懂的一句话实时播报条
    const banner = document.createElement("div");
    banner.className = "bzwm-net-banner";
    banner.textContent = "💡 待机中：在导演台改词/切段/传图，或点击运行后，这里会实时亮灯并显示数据流向";

    const svg = svgEl("svg", { class: "bzwm-net-svg", viewBox: "0 0 480 202" });
    const defs = svgEl("defs");
    const filt = svgEl("filter", { id: "bzwm-glow", x: "-50%", y: "-50%", width: "200%", height: "200%" });
    filt.appendChild(svgEl("feGaussianBlur", { stdDeviation: "3.0", result: "blur" }));
    const merge = svgEl("feMerge");
    merge.appendChild(svgEl("feMergeNode", { in: "blur" }));
    merge.appendChild(svgEl("feMergeNode", { in: "SourceGraphic" }));
    filt.appendChild(merge);
    defs.appendChild(filt);
    svg.appendChild(defs);

    const gHeaders = svgEl("g");
    for (const h of NET_COL_HEADERS) {
        const tx = svgEl("text", {
            x: h.x,
            y: 14,
            "text-anchor": "middle",
            fill: "#8E8E93",
            "font-size": "9.5",
            "font-weight": "600",
            "font-family": "-apple-system,BlinkMacSystemFont,'PingFang SC','Microsoft YaHei',sans-serif",
        });
        tx.textContent = h.text;
        gHeaders.appendChild(tx);
    }

    const gEdges = svgEl("g");
    const gPulses = svgEl("g");
    const gNodes = svgEl("g");
    svg.append(gHeaders, gEdges, gPulses, gNodes);

    const edgeEls = {};
    for (const [aId, bId] of NET_EDGES) {
        const a = NET_NODE_MAP[aId];
        const b = NET_NODE_MAP[bId];
        const x1 = a.x + a.w;
        const y1 = a.y + a.h * 0.5;
        const x2 = b.x;
        const y2 = b.y + b.h * 0.5;
        const dx = (x2 - x1) * 0.52;
        const d = `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;
        const p = svgEl("path", {
            d,
            fill: "none",
            stroke: "rgba(255,255,255,0.20)",
            "stroke-width": "1.5",
            "stroke-linecap": "round",
        });
        gEdges.appendChild(p);
        edgeEls[edgeKey(aId, bId)] = p;
    }

    // 固定 24 个单层脉冲光点池（零动态增删 DOM）
    const pulsePool = [];
    for (let i = 0; i < 24; i++) {
        const c = svgEl("circle", {
            r: "3.4",
            fill: "#0A84FF",
            opacity: "0",
            filter: "url(#bzwm-glow)",
        });
        gPulses.appendChild(c);
        pulsePool.push(c);
    }

    const nodeEls = {};
    for (const nd of NET_NODES) {
        const g = svgEl("g");
        if (nd.tip) {
            const tipEl = svgEl("title");
            tipEl.textContent = `${nd.title}：${nd.tip}`;
            g.appendChild(tipEl);
        }
        const rect = svgEl("rect", {
            x: nd.x,
            y: nd.y,
            width: nd.w,
            height: nd.h,
            rx: 9,
            ry: 9,
            fill: "rgba(30,33,42,0.94)",
            stroke: "rgba(255,255,255,0.16)",
            "stroke-width": "1.1",
        });
        const dot = svgEl("circle", {
            cx: nd.x + 11,
            cy: nd.y + 16,
            r: 3.5,
            fill: "#636366",
        });
        const title = svgEl("text", {
            x: nd.x + 19,
            y: nd.y + 19.5,
            fill: "#F5F5F7",
            "font-size": "10.6",
            "font-weight": "600",
            "font-family": "-apple-system,BlinkMacSystemFont,'PingFang SC','Microsoft YaHei',sans-serif",
        });
        title.textContent = nd.title;
        const sub = svgEl("text", {
            x: nd.x + 11,
            y: nd.y + 35.5,
            fill: "#AEAEB2",
            "font-size": "9.4",
            "font-family": "-apple-system,BlinkMacSystemFont,'PingFang SC','Microsoft YaHei',sans-serif",
        });
        sub.textContent = nd.sub;
        g.append(rect, dot, title, sub);
        gNodes.appendChild(g);
        nodeEls[nd.id] = { rect, dot, title, sub, accent: nd.accent };
    }

    const legend = document.createElement("div");
    legend.className = "bzwm-net-legend";
    const legItems = document.createElement("div");
    legItems.className = "bzwm-net-leg-items";
    const addLeg = (color, text) => {
        const sp = document.createElement("span");
        const dt = document.createElement("span");
        dt.className = "bzwm-net-leg-dot";
        dt.style.background = color;
        sp.append(dt, document.createTextNode(text));
        legItems.appendChild(sp);
    };
    addLeg("#0A84FF", "保存到硬盘");
    addLeg("#30D158", "读取/同步");
    addLeg("#BF5AF2", "后台实时推送");
    addLeg("#FF453A", "传输失败");
    const legRight = document.createElement("span");
    legRight.textContent = "悬停方框看说明";
    legend.append(legItems, legRight);

    wrap.append(banner, svg, legend);
    return { wrap, banner, svg, edgeEls, nodeEls, pulsePool, legRight };
}

function clipStr(s, maxLen = 15) {
    const str = String(s || "");
    return str.length > maxLen ? str.slice(0, maxLen - 1) + "…" : str;
}

function updateNeuralNodes(net, dirSnap) {
    if (!net) return;
    const ne = net.nodeEls;
    const phaseZh = dirSnap.phase === "rendering" ? "渲染锁" : dirSnap.phase === "editing" ? "编辑" : dirSnap.phase === "boot" ? "读档" : "";
    const pendingTotal = dirSnap.pendingSaves + dirSnap.queuedDebounces;

    // 左层
    if (dirSnap.projName) {
        ne.n_cast.sub.textContent = clipStr(`${dirSnap.projName}${dirSnap.currentClip ? ` · ${dirSnap.currentClip}` : ""}`, 17);
        ne.n_cast.dot.setAttribute("fill", dirSnap.phase === "rendering" ? "#BF5AF2" : "#30D158");
    } else {
        ne.n_cast.sub.textContent = dirSnap.hasCast ? "工程未命名" : "未检测到导演台";
        ne.n_cast.dot.setAttribute("fill", dirSnap.hasCast ? "#FF9F0A" : "#636366");
    }

    ne.n_rack.sub.textContent = pendingTotal > 0 ? `待落盘 ${pendingTotal} 笔` : (dirSnap.hasCast ? "三节点已同步" : "待机");
    ne.n_rack.dot.setAttribute("fill", pendingTotal > 0 ? "#0A84FF" : (dirSnap.hasCast ? "#30D158" : "#636366"));

    ne.n_queue.sub.textContent = WM.status === "running" ? "队列执行中" : WM.status === "error" ? "运行报错" : "空闲待命";
    ne.n_queue.dot.setAttribute("fill", WM.status === "running" ? "#0A84FF" : WM.status === "error" ? "#FF453A" : "#30D158");

    // 中层
    const lastHttp = WM.transfers.find((x) => x.dir !== "ws");
    ne.n_http.sub.textContent = WM.txInflight > 0
        ? `在途 ${WM.txInflight} 笔`
        : lastHttp ? `最近 ${fmtMs(lastHttp.ms) || lastHttp.statusText}` : "通道空闲";
    ne.n_http.dot.setAttribute("fill", WM.txInflight > 0 ? "#0A84FF" : (lastHttp && lastHttp.status === "err") ? "#FF453A" : "#30D158");

    ne.n_ws.sub.textContent = WM.wsState === "online" ? "在线 · 实时推送" : WM.wsState === "reconnecting" ? "重连中..." : "已断开";
    ne.n_ws.dot.setAttribute("fill", WM.wsState === "online" ? "#BF5AF2" : WM.wsState === "reconnecting" ? "#FF9F0A" : "#FF453A");

    ne.n_store.sub.textContent = dirSnap.optReconciling || dirSnap.storeDirty
        ? "乐观对账中"
        : dirSnap.storeInflight ? "拉取摘要中" : (phaseZh ? `${phaseZh} · 已对齐` : "待机");
    ne.n_store.dot.setAttribute("fill", (dirSnap.optReconciling || dirSnap.storeDirty) ? "#FF9F0A" : dirSnap.storeInflight ? "#0A84FF" : "#30D158");

    // 右层
    const db = WM.directorBackend;
    if (db && db.available) {
        ne.n_db.sub.textContent = db.backend === "db" ? `已存盘 · ${db.event_count}条记录` : "已存盘 (JSON)";
        ne.n_db.dot.setAttribute("fill", db.db_ok ? "#30D158" : "#FF9F0A");
    } else {
        ne.n_db.sub.textContent = dirSnap.projName ? "正在连接存档…" : "未检测到工程";
        ne.n_db.dot.setAttribute("fill", "#636366");
    }

    const diskCnt = WM.transfers.filter((x) => x.label.includes("上传") || x.label.includes("收编") || x.label.includes("导出") || x.label.includes("导入")).length;
    ne.n_disk.sub.textContent = diskCnt > 0 ? `已读写 ${diskCnt} 次` : "硬盘就绪";
    ne.n_disk.dot.setAttribute("fill", diskCnt > 0 ? "#64D2FF" : "#30D158");

    ne.n_engine.sub.textContent = WM.status === "running"
        ? (WM.stepMax > 0 ? `算图中 ${WM.stepVal}/${WM.stepMax}` : "算图运行中")
        : `空闲 · 显存 ${WM.sys.vram_used_gb.toFixed(1)}G`;
    ne.n_engine.dot.setAttribute("fill", WM.status === "running" ? "#0A84FF" : "#30D158");

    if (WM.lastFlowText && (Date.now() - WM.lastFlowTs) < 60000) {
        net.banner.textContent = WM.lastFlowText;
    } else if (WM.status === "running") {
        net.banner.textContent = "⚡ 正在运行：渲染引擎正在持续把进度推送到画布";
    } else if (dirSnap.hasCast) {
        net.banner.textContent = `🎬 导演台就绪${dirSnap.projName ? `（${dirSnap.projName}）` : ""}：改词/切段/传图或运行后这里会亮灯流转`;
    } else {
        net.banner.textContent = "💡 待机中：点击运行工作流或在导演台操作后，这里会实时亮灯显示流向";
    }
    net.legRight.textContent = WM.txInflight > 0 ? `正在传输 ${WM.txInflight} 笔` : "悬停方框看说明";
}

function renderNeuralFrame(net, now) {
    let anyHot = false;
    const HOLD_MS = 2600;
    const ERR_HOLD_MS = 18000;
    const runningEdges = new Set(
        WM.status === "running"
            ? ["n_queue->n_ws", "n_ws->n_engine", "n_queue->n_http", "n_http->n_engine"]
            : []
    );

    // 1. 突触连线亮度衰减 + 运行中常驻流动虚线
    for (const [k, pathEl] of Object.entries(net.edgeEls)) {
        const hit = WM.edgeHitAt[k];
        const age = hit ? (now - hit.ts) : 1e9;
        const limit = hit && hit.err ? ERR_HOLD_MS : HOLD_MS;
        if (hit && age < limit) {
            const fade = Math.max(0.35, 1 - age / limit);
            pathEl.classList.remove("bzwm-edge-flow");
            pathEl.setAttribute("stroke", hit.color);
            pathEl.setAttribute("stroke-opacity", fade.toFixed(2));
            pathEl.setAttribute("stroke-width", hit.err ? "2.6" : (1.9 + fade * 1.3).toFixed(2));
            pathEl.setAttribute("filter", "url(#bzwm-glow)");
            if (hit.err) pathEl.setAttribute("stroke-dasharray", "5 3");
            else pathEl.removeAttribute("stroke-dasharray");
            if (!hit.err) anyHot = true;
        } else if (runningEdges.has(k)) {
            pathEl.classList.add("bzwm-edge-flow");
            pathEl.setAttribute("stroke", "#BF5AF2");
            pathEl.setAttribute("stroke-opacity", "0.55");
            pathEl.setAttribute("stroke-width", "1.9");
            pathEl.removeAttribute("filter");
            pathEl.removeAttribute("stroke-dasharray");
        } else {
            pathEl.classList.remove("bzwm-edge-flow");
            pathEl.setAttribute("stroke", "rgba(255,255,255,0.20)");
            pathEl.setAttribute("stroke-opacity", "1");
            pathEl.setAttribute("stroke-width", "1.5");
            pathEl.removeAttribute("filter");
            pathEl.removeAttribute("stroke-dasharray");
        }
    }

    // 2. 神经元边框微光衰减
    for (const [nid, el] of Object.entries(net.nodeEls)) {
        const hit = WM.nodeHitAt[nid];
        if (hit && (now - hit.ts) < (hit.err ? ERR_HOLD_MS : HOLD_MS)) {
            const age = now - hit.ts;
            const limit = hit.err ? ERR_HOLD_MS : HOLD_MS;
            const fade = Math.max(0.35, 1 - age / limit);
            el.rect.setAttribute("stroke", hit.color);
            el.rect.setAttribute("stroke-opacity", fade.toFixed(2));
            el.rect.setAttribute("stroke-width", "2.0");
            if (!hit.err) anyHot = true;
        } else {
            el.rect.setAttribute("stroke", "rgba(255,255,255,0.16)");
            el.rect.setAttribute("stroke-opacity", "1");
            el.rect.setAttribute("stroke-width", "1.1");
        }
    }

    // 3. 沿贝塞尔曲线流动的单层脉冲光点
    let poolIdx = 0;
    for (const p of WM.pulses) {
        if (poolIdx >= net.pulsePool.length) break;
        const prog = (now - p.born) / p.dur;
        if (prog < 0 || prog >= 1) continue;
        anyHot = true;
        const hopCount = p.hops.length;
        const scaled = prog * hopCount;
        const hopIdx = Math.min(hopCount - 1, Math.floor(scaled));
        const localT = scaled - hopIdx;
        const [a, b, rev] = p.hops[hopIdx];
        const pathEl = net.edgeEls[edgeKey(a, b)];
        if (!pathEl || typeof pathEl.getTotalLength !== "function") continue;
        const len = pathEl.getTotalLength();
        const pt = pathEl.getPointAtLength((rev ? (1 - localT) : localT) * len);
        const circle = net.pulsePool[poolIdx++];
        circle.setAttribute("cx", pt.x.toFixed(1));
        circle.setAttribute("cy", pt.y.toFixed(1));
        circle.setAttribute("fill", p.color);
        circle.setAttribute("opacity", (1 - Math.abs(localT - 0.5) * 0.4).toFixed(2));
    }
    for (let i = poolIdx; i < net.pulsePool.length; i++) {
        net.pulsePool[i].setAttribute("opacity", "0");
    }
    return anyHot;
}

// ── DOM 骨架构建（每个节点只建一次，永不全量 innerHTML 清空）──────────────────
function buildPanelSkeleton(node, root) {
    // 1. 顶栏
    const header = document.createElement("div");
    header.className = "bzwm-header";
    const sLeft = document.createElement("div");
    sLeft.className = "bzwm-status-left";
    const dot = document.createElement("span");
    dot.className = "bzwm-dot";
    const tCol = document.createElement("div");
    tCol.className = "bzwm-title-col";
    const mainSt = document.createElement("div");
    mainSt.className = "bzwm-main-status";
    const subSt = document.createElement("div");
    subSt.className = "bzwm-sub-status";
    tCol.append(mainSt, subSt);
    sLeft.append(dot, tCol);

    const actions = document.createElement("div");
    actions.className = "bzwm-actions";

    const checkBtn = document.createElement("button");
    checkBtn.type = "button";
    checkBtn.className = "bzwm-pill-btn";
    checkBtn.textContent = "体检";
    checkBtn.title = "运行前快速检查路由、导演台对齐、解码与显存风险";
    checkBtn.onclick = (e) => {
        e.stopPropagation();
        resetStagesFromGraph();
        WM.preflightResult = { ts: Date.now(), issues: runQuickPreflight() };
        WM.vPreflight += 1;
        scheduleUpdateAll();
    };

    const refreshBtn = document.createElement("button");
    refreshBtn.type = "button";
    refreshBtn.className = "bzwm-pill-btn";
    refreshBtn.textContent = "刷新";
    refreshBtn.title = "重新扫描画布分组与导演台状态";
    refreshBtn.onclick = (e) => {
        e.stopPropagation();
        resetStagesFromGraph();
        WM.preflightResult = null;
        WM.vPreflight += 1;
        WM.vTx += 1;
        scheduleUpdateAll();
    };
    actions.append(checkBtn, refreshBtn);
    header.append(sLeft, actions);

    // 2. 硬件条（VRAM + RAM）
    const metrics = document.createElement("div");
    metrics.className = "bzwm-metrics";

    const makeMetric = (initLabel) => {
        const card = document.createElement("div");
        card.className = "bzwm-metric-card";
        const top = document.createElement("div");
        top.className = "bzwm-metric-top";
        const label = document.createElement("span");
        label.className = "bzwm-metric-label";
        label.textContent = initLabel;
        const val = document.createElement("span");
        val.className = "bzwm-metric-val";
        val.textContent = "--";
        top.append(label, val);
        const bg = document.createElement("div");
        bg.className = "bzwm-bar-bg";
        const fill = document.createElement("div");
        fill.className = "bzwm-bar-fill";
        bg.appendChild(fill);
        card.append(top, bg);
        return { card, label, val, fill };
    };
    const vMetric = makeMetric("显存 VRAM");
    const rMetric = makeMetric("内存 RAM");
    metrics.append(vMetric.card, rMetric.card);

    // 3. 阶段流转条
    const stHead = document.createElement("div");
    stHead.className = "bzwm-section-head";
    const stTitle = document.createElement("span");
    stTitle.className = "bzwm-section-title";
    stTitle.textContent = "流程阶段（点击定位分组）";
    stHead.appendChild(stTitle);

    const stageRail = document.createElement("div");
    stageRail.className = "bzwm-stage-rail";

    // 4. 运行中步数进度条
    const stepBox = document.createElement("div");
    stepBox.className = "bzwm-step-box bzwm-hidden";
    const stepTop = document.createElement("div");
    stepTop.className = "bzwm-step-top";
    const stepName = document.createElement("span");
    stepName.className = "bzwm-step-name";
    const stepNum = document.createElement("span");
    stepNum.className = "bzwm-step-num";
    stepTop.append(stepName, stepNum);
    const stepBg = document.createElement("div");
    stepBg.className = "bzwm-bar-bg";
    const stepFill = document.createElement("div");
    stepFill.className = "bzwm-bar-fill";
    stepFill.style.background = "#0A84FF";
    stepBg.appendChild(stepFill);
    const stepExtra = document.createElement("div");
    stepExtra.className = "bzwm-step-extra bzwm-hidden";
    stepBox.append(stepTop, stepBg, stepExtra);

    // 5. 体检卡 & 错误医生卡容器
    const checkHost = document.createElement("div");
    checkHost.className = "bzwm-hidden";
    const errHost = document.createElement("div");
    errHost.className = "bzwm-hidden";

    // 6. Apple Segmented Control (4 Tab)
    const seg = document.createElement("div");
    seg.className = "bzwm-seg";
    const tabDefs = [
        { id: "top", base: "🔥 耗时 Top" },
        { id: "transfer", base: "📡 数据传输" },
        { id: "history", base: "📊 历史对比" },
        { id: "log", base: "📝 运行日志" },
    ];
    const tabBtns = {};
    for (const t of tabDefs) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "bzwm-seg-btn";
        b.textContent = t.base;
        b.onclick = (e) => {
            e.stopPropagation();
            if (node._bzWmTab === t.id) return;
            node._bzWmTab = t.id;
            persistNodeState(node);
            updatePanel(node, true);
        };
        seg.appendChild(b);
        tabBtns[t.id] = b;
    }

    // 7. 底部内容区（神经网络 SVG 常驻 net.wrap，列表放 paneBody，互不破坏）
    const pane = document.createElement("div");
    pane.className = "bzwm-pane";
    const net = buildNeuralView();
    const paneBody = document.createElement("div");
    pane.append(net.wrap, paneBody);

    root.append(header, metrics, stHead, stageRail, stepBox, checkHost, errHost, seg, pane);

    return {
        dot, mainSt, subSt,
        vMetric, rMetric,
        stageRail,
        stepBox, stepName, stepNum, stepFill, stepExtra,
        checkHost, errHost,
        tabBtns, pane, net, paneBody,
        lastVStages: -1,
        lastVPreflight: -1,
        lastVError: -1,
        lastShowRaw: null,
        lastPaneKey: "",
    };
}

// ── 局部增量更新（零全量清空）────────────────────────────────────────────────
function updatePanel(node, forcePane = false) {
    const ui = node._bzUi;
    if (!ui) return;

    if (!WM.stages.length && app.graph) {
        resetStagesFromGraph();
    }

    // 1. 顶栏状态（纯 textContent / className）
    const dotCls =
        WM.status === "running" ? "bzwm-dot running" :
        WM.status === "done" ? "bzwm-dot done" :
        WM.status === "error" ? "bzwm-dot error" :
        WM.status === "interrupted" ? "bzwm-dot warn" : "bzwm-dot";
    if (ui.dot.className !== dotCls) ui.dot.className = dotCls;

    if (WM.status === "running") {
        const curName = WM.currentNodeId ? getNodeDisplayName(WM.currentNodeId) : "准备执行";
        ui.mainSt.textContent = `运行中 · ${curName}`;
        ui.subSt.textContent = `已用时 ${fmtSec(WM.runElapsed)} · 峰值显存 ${WM.peakVramGb.toFixed(1)} GB`;
    } else if (WM.status === "done") {
        ui.mainSt.textContent = `运行完成 · 总耗时 ${fmtSec(WM.runElapsed)}`;
        ui.subSt.textContent = `峰值显存 ${WM.peakVramGb.toFixed(1)} GB · 共 ${WM.stages.length} 个阶段`;
    } else if (WM.status === "error") {
        ui.mainSt.textContent = `运行出错 · ${WM.errorInfo?.diag?.title || "请查看下方诊断"}`;
        ui.subSt.textContent = `已用时 ${fmtSec(WM.runElapsed)} · 点击下方「定位节点」直达问题处`;
    } else if (WM.status === "interrupted") {
        ui.mainSt.textContent = `已手动中断 · ${fmtSec(WM.runElapsed)}`;
        ui.subSt.textContent = "可随时重新点击运行";
    } else {
        ui.mainSt.textContent = "就绪 · 工作流全景监控中";
        ui.subSt.textContent = `已识别 ${WM.stages.length} 个阶段 · 无需连线，点运行即可实时追踪`;
    }

    // 2. 硬件条
    const vTot = WM.sys.vram_total_gb || 0;
    const vUsed = WM.sys.vram_used_gb || 0;
    const vPct = vTot > 0 ? Math.min(100, (vUsed / vTot) * 100) : 0;
    const vColor = vPct > 88 ? "#FF453A" : (vPct > 72 ? "#FF9F0A" : "#0A84FF");
    ui.vMetric.label.textContent = `显存 VRAM${WM.sys.gpu_temp ? ` · ${WM.sys.gpu_temp}℃` : ""}`;
    ui.vMetric.val.textContent = vTot > 0 ? `${vUsed.toFixed(1)} / ${vTot.toFixed(0)} GB` : "--";
    ui.vMetric.fill.style.width = `${vPct.toFixed(1)}%`;
    ui.vMetric.fill.style.background = vColor;

    const rTot = WM.sys.ram_total_gb || 0;
    const rUsed = WM.sys.ram_used_gb || 0;
    const rPct = rTot > 0 ? Math.min(100, (rUsed / rTot) * 100) : 0;
    const rColor = rPct > 88 ? "#FF453A" : (rPct > 75 ? "#FF9F0A" : "#30D158");
    ui.rMetric.label.textContent = `内存 RAM${WM.sys.gpu_util ? ` · GPU ${WM.sys.gpu_util}%` : ""}`;
    ui.rMetric.val.textContent = rTot > 0 ? `${rUsed.toFixed(1)} / ${rTot.toFixed(0)} GB` : "--";
    ui.rMetric.fill.style.width = `${rPct.toFixed(1)}%`;
    ui.rMetric.fill.style.background = rColor;

    // 3. 阶段流转条（仅在阶段版本号变化时重建）
    let needResize = false;
    if (ui.lastVStages !== WM.vStages) {
        ui.lastVStages = WM.vStages;
        renderStageRail(ui.stageRail);
        needResize = true;
    }

    // 4. 运行中步数进度条（局部更新，含导演台/H3 采样统计）
    const showStep = WM.status === "running" && !!WM.currentNodeId;
    const wasStepHidden = ui.stepBox.classList.contains("bzwm-hidden");
    if (showStep) {
        ui.stepBox.classList.remove("bzwm-hidden");
        const pct = WM.stepMax > 0 ? Math.min(100, (WM.stepVal / WM.stepMax) * 100) : 100;
        ui.stepName.textContent = `⚡ ${getNodeDisplayName(WM.currentNodeId)}`;
        ui.stepNum.textContent = WM.stepMax > 0 ? `${WM.stepVal} / ${WM.stepMax} 步 (${pct.toFixed(0)}%)` : "处理中...";
        ui.stepFill.style.width = `${pct.toFixed(1)}%`;
        if (WM.sampleStats && (Date.now() - WM.sampleStats.ts) < 15000) {
            ui.stepExtra.classList.remove("bzwm-hidden");
            const s = WM.sampleStats;
            const sig = Number.isFinite(Number(s.sigma)) ? Number(s.sigma).toFixed(3) : "-";
            const del = Number.isFinite(Number(s.delta)) ? Number(s.delta).toFixed(4) : "-";
            const sms = fmtMs(Number(s.step_ms));
            ui.stepExtra.textContent = `采样流推送 · σ=${sig} · Δ=${del}${sms ? ` · 单步 ${sms}` : ""}`;
        } else {
            ui.stepExtra.classList.add("bzwm-hidden");
        }
    } else {
        ui.stepBox.classList.add("bzwm-hidden");
    }
    if (wasStepHidden === showStep) needResize = true;

    // 5. 体检卡（仅版本号变化时更新）
    if (ui.lastVPreflight !== WM.vPreflight) {
        ui.lastVPreflight = WM.vPreflight;
        renderPreflightCard(ui.checkHost);
        needResize = true;
    }

    // 6. 错误医生卡（仅版本号或展开态变化时更新，保留堆栈选区与滚动）
    if (ui.lastVError !== WM.vError || ui.lastShowRaw !== !!node._bzWmShowRaw) {
        ui.lastVError = WM.vError;
        ui.lastShowRaw = !!node._bzWmShowRaw;
        renderErrorCard(node, ui.errHost);
        needResize = true;
    }

    // 7. Tab 按钮标题与激活态
    const curTab = node._bzWmTab || "top";
    ui.tabBtns.top.className = "bzwm-seg-btn" + (curTab === "top" ? " active" : "");
    ui.tabBtns.transfer.className = "bzwm-seg-btn" + (curTab === "transfer" ? " active" : "");
    ui.tabBtns.history.className = "bzwm-seg-btn" + (curTab === "history" ? " active" : "");
    ui.tabBtns.log.className = "bzwm-seg-btn" + (curTab === "log" ? " active" : "");

    ui.tabBtns.transfer.textContent = WM.txInflight > 0
        ? `📡 传输 (${WM.txInflight})`
        : WM.txErrorCount > 0 ? "📡 传输 !" : "📡 数据传输";
    ui.tabBtns.history.textContent = `📊 历史 (${WM.history.length})`;

    // 8. 神经网络视图显隐与节点文本更新（常驻 DOM，切换 Tab 不重建）
    const dirSnap = getDirectorLiveSnapshot();
    const isTxTab = curTab === "transfer";
    const wasNetHidden = ui.net.wrap.classList.contains("bzwm-hidden");
    if (isTxTab) {
        ui.net.wrap.classList.remove("bzwm-hidden");
        updateNeuralNodes(ui.net, dirSnap);
        renderNeuralFrame(ui.net, performance.now());
        if (WM.pulses.length > 0) ensureNetAnim();
    } else {
        ui.net.wrap.classList.add("bzwm-hidden");
    }
    if (wasNetHidden === isTxTab) needResize = true;

    // 9. 底部内容面板（按当前 tab 版本号按需刷新，保留滚动位置）
    const paneKey = curTab === "top"
        ? `top:${WM.vTop}`
        : curTab === "transfer"
            ? `tx:${WM.vTx}:${node._bzWmTxFilter || "all"}`
            : curTab === "history"
                ? `hist:${WM.vHist}:${node._bzWmExpandedHist || ""}`
                : `log:${WM.vLog}`;

    if (forcePane || ui.lastPaneKey !== paneKey) {
        ui.lastPaneKey = paneKey;
        const scroller = ui.paneBody.querySelector(".bzwm-log-list, .bzwm-tx-list");
        const prevScrollTop = scroller ? scroller.scrollTop : 0;
        renderTabPane(node, ui.paneBody, curTab);
        const newScroller = ui.paneBody.querySelector(".bzwm-log-list, .bzwm-tx-list");
        if (newScroller && prevScrollTop > 0) newScroller.scrollTop = prevScrollTop;
        needResize = true;
    }

    if (needResize) scheduleHeightSync(node);
}

function renderStageRail(rail) {
    rail.textContent = "";
    if (!WM.stages.length) {
        const emp = document.createElement("div");
        emp.className = "bzwm-sub-status";
        emp.textContent = "画布暂无节点";
        rail.appendChild(emp);
        return;
    }
    for (const st of WM.stages) {
        const info = WM.stageState[st.id] || { status: st.allMuted ? "muted" : "pending", elapsed: 0, doneNodes: new Set() };
        const chip = document.createElement("div");
        chip.className = "bzwm-stage-chip " + (st.allMuted ? "muted" : info.status);
        const sDot = document.createElement("span");
        sDot.className = "bzwm-stage-dot";
        const sName = document.createElement("span");
        sName.textContent = st.title;
        const sMeta = document.createElement("span");
        sMeta.className = "bzwm-stage-meta";
        if (st.allMuted) sMeta.textContent = "已跳过";
        else if (info.status === "running") sMeta.textContent = st.activeCount > 1 ? `${info.doneNodes.size}/${st.activeCount}` : "进行中";
        else if (info.status === "done") sMeta.textContent = fmtSec(info.elapsed);
        else if (info.status === "cached") sMeta.textContent = "缓存";
        else if (info.status === "error") sMeta.textContent = "出错";
        else sMeta.textContent = "";

        chip.append(sDot, sName, sMeta);
        chip.onclick = (e) => {
            e.stopPropagation();
            if (info.errorNodeId) focusNode(info.errorNodeId);
            else if (st.groupRef) focusGroup(st.groupRef);
            else if (st.nodeIds.length) focusNode(st.nodeIds[0]);
        };
        rail.appendChild(chip);
    }
}

function renderPreflightCard(host) {
    host.textContent = "";
    if (!WM.preflightResult) {
        host.classList.add("bzwm-hidden");
        return;
    }
    host.classList.remove("bzwm-hidden");
    const issues = WM.preflightResult.issues || [];
    const cCard = document.createElement("div");
    cCard.className = "bzwm-check-card" + (issues.length ? "" : " ok");
    const cHead = document.createElement("div");
    cHead.className = "bzwm-check-head";
    const cTitle = document.createElement("span");
    cTitle.textContent = issues.length ? `⚠️ 体检发现 ${issues.length} 项提醒` : "✅ 画布体检通过，未发现明显阻塞项";
    const closeBtn = document.createElement("button");
    closeBtn.type = "button";
    closeBtn.className = "bzwm-link-btn";
    closeBtn.textContent = "收起";
    closeBtn.onclick = (e) => {
        e.stopPropagation();
        WM.preflightResult = null;
        WM.vPreflight += 1;
        scheduleUpdateAll();
    };
    cHead.append(cTitle, closeBtn);
    cCard.appendChild(cHead);

    issues.slice(0, 5).forEach((it) => {
        const row = document.createElement("div");
        row.className = "bzwm-check-item";
        const txt = document.createElement("span");
        txt.textContent = "• " + it.text;
        row.appendChild(txt);
        if (it.nodeId) {
            const go = document.createElement("button");
            go.type = "button";
            go.className = "bzwm-link-btn";
            go.textContent = "定位";
            go.onclick = (e) => { e.stopPropagation(); focusNode(it.nodeId); };
            row.appendChild(go);
        }
        cCard.appendChild(row);
    });
    host.appendChild(cCard);
}

function renderErrorCard(node, host) {
    host.textContent = "";
    if (!WM.errorInfo) {
        host.classList.add("bzwm-hidden");
        return;
    }
    host.classList.remove("bzwm-hidden");
    const e = WM.errorInfo;
    const diag = e.diag || {};
    const eCard = document.createElement("div");
    eCard.className = "bzwm-err-card";

    const eTop = document.createElement("div");
    eTop.className = "bzwm-err-top";
    const eTitle = document.createElement("div");
    eTitle.className = "bzwm-err-title";
    eTitle.textContent = `🩺 ${diag.title || "节点运行出错"}`;
    const eBadge = document.createElement("span");
    eBadge.className = "bzwm-err-badge";
    eBadge.textContent = diag.category || "运行异常";
    eTop.append(eTitle, eBadge);

    const eNode = document.createElement("div");
    eNode.className = "bzwm-err-node";
    const eNodeTxt = document.createElement("span");
    eNodeTxt.textContent = `出错节点：${e.nodeTitle} (#${e.nodeId})`;
    const locBtn = document.createElement("button");
    locBtn.type = "button";
    locBtn.className = "bzwm-link-btn";
    locBtn.textContent = "🎯 定位节点";
    locBtn.onclick = (ev) => { ev.stopPropagation(); focusNode(e.nodeId); };
    eNode.append(eNodeTxt, locBtn);

    const eCause = document.createElement("div");
    eCause.className = "bzwm-err-cause";
    eCause.textContent = diag.cause || "";

    const ul = document.createElement("ul");
    ul.className = "bzwm-err-fixes";
    (diag.fixes || []).forEach((f) => {
        const li = document.createElement("li");
        li.textContent = f;
        ul.appendChild(li);
    });

    const foot = document.createElement("div");
    foot.className = "bzwm-err-foot";

    const rawBtn = document.createElement("button");
    rawBtn.type = "button";
    rawBtn.className = "bzwm-pill-btn";
    rawBtn.textContent = node._bzWmShowRaw ? "收起技术堆栈" : "查看技术堆栈";
    rawBtn.onclick = (ev) => {
        ev.stopPropagation();
        node._bzWmShowRaw = !node._bzWmShowRaw;
        updatePanel(node);
    };

    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "bzwm-pill-btn";
    copyBtn.textContent = "📋 一键复制排错报告";
    copyBtn.onclick = (ev) => {
        ev.stopPropagation();
        const txt = buildCopyReportText();
        if (navigator.clipboard && navigator.clipboard.writeText) {
            navigator.clipboard.writeText(txt).then(() => {
                copyBtn.textContent = "✅ 已复制";
                setTimeout(() => { copyBtn.textContent = "📋 一键复制排错报告"; }, 1600);
            }).catch(() => {});
        }
    };

    foot.append(rawBtn, copyBtn);
    eCard.append(eTop, eNode, eCause, ul, foot);

    if (node._bzWmShowRaw) {
        const pre = document.createElement("pre");
        pre.className = "bzwm-err-raw";
        pre.textContent = e.raw || "无原始堆栈信息";
        eCard.appendChild(pre);
    }
    host.appendChild(eCard);
}

function renderTabPane(node, pane, curTab) {
    pane.textContent = "";

    if (curTab === "top") {
        const list = Object.values(WM.nodeDurations)
            .filter((x) => !x.cached && x.dur > 0.01)
            .sort((a, b) => b.dur - a.dur);
        const totalDur = list.reduce((acc, x) => acc + x.dur, 0) || 1;
        if (!list.length) {
            const emp = document.createElement("div");
            emp.className = "bzwm-empty";
            emp.textContent = "运行一次工作流后，这里将按耗时排行列出最慢的节点（点击可定位）";
            pane.appendChild(emp);
            return;
        }
        list.slice(0, 6).forEach((item, idx) => {
            const pct = Math.min(100, (item.dur / totalDur) * 100);
            const row = document.createElement("div");
            row.className = "bzwm-top-row";
            row.title = `点击定位到节点 #${item.id}`;
            row.onclick = (e) => { e.stopPropagation(); focusNode(item.id); };

            const line = document.createElement("div");
            line.className = "bzwm-top-line";
            const nameWrap = document.createElement("span");
            nameWrap.className = "bzwm-top-name";
            const rank = document.createElement("span");
            rank.className = "bzwm-rank" + (idx === 0 ? " r1" : idx === 1 ? " r2" : idx === 2 ? " r3" : "");
            rank.textContent = String(idx + 1);
            const nameTxt = document.createElement("span");
            nameTxt.textContent = item.name;
            nameWrap.append(rank, nameTxt);

            const durWrap = document.createElement("span");
            durWrap.className = "bzwm-top-dur";
            durWrap.textContent = fmtSec(item.dur);
            const pctSpan = document.createElement("span");
            pctSpan.className = "bzwm-top-pct";
            pctSpan.textContent = `${pct.toFixed(0)}%`;
            durWrap.appendChild(pctSpan);
            line.append(nameWrap, durWrap);

            const barBg = document.createElement("div");
            barBg.className = "bzwm-top-bar-bg";
            const bar = document.createElement("div");
            bar.className = "bzwm-top-bar";
            bar.style.width = `${pct.toFixed(1)}%`;
            bar.style.background = nodeCategoryColor(item.type);
            barBg.appendChild(bar);

            row.append(line, barBg);
            pane.appendChild(row);
        });
        return;
    }

    if (curTab === "transfer") {
        // 筛选工具栏（神经网络拓扑图常驻在上方 net.wrap 中）
        const bar = document.createElement("div");
        bar.className = "bzwm-tx-toolbar";
        const filters = document.createElement("div");
        filters.className = "bzwm-tx-filters";
        const curF = node._bzWmTxFilter || "all";
        const fDefs = [
            { id: "all", label: "全部" },
            { id: "director", label: "🎬 导演台" },
            { id: "err", label: `⚠️ 异常 (${WM.txErrorCount})` },
        ];
        for (const f of fDefs) {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "bzwm-link-btn" + (curF === f.id ? " active" : "");
            btn.textContent = f.label;
            btn.onclick = (e) => {
                e.stopPropagation();
                node._bzWmTxFilter = f.id;
                persistNodeState(node);
                updatePanel(node, true);
            };
            filters.appendChild(btn);
        }

        const clrBtn = document.createElement("button");
        clrBtn.type = "button";
        clrBtn.className = "bzwm-link-btn";
        clrBtn.textContent = "清空";
        clrBtn.onclick = (e) => {
            e.stopPropagation();
            WM.transfers = [];
            WM.txErrorCount = 0;
            WM.pulses = [];
            WM.edgeHitAt = {};
            WM.nodeHitAt = {};
            WM.vTx += 1;
            scheduleUpdateAll();
        };
        bar.append(filters, clrBtn);
        pane.appendChild(bar);

        const filtered = WM.transfers.filter((x) => {
            if (curF === "director") return x.scope === "director";
            if (curF === "err") return x.status === "err";
            return true;
        });

        if (!filtered.length) {
            const emp = document.createElement("div");
            emp.className = "bzwm-empty";
            emp.textContent = curF === "err"
                ? "暂无传输异常记录，前后端同步健康"
                : "暂无后台数据传输记录（编辑导演台/切段/上传素材/提交运行时自动捕获）";
            pane.appendChild(emp);
            return;
        }

        const list = document.createElement("div");
        list.className = "bzwm-tx-list";
        for (const it of filtered) {
            const row = document.createElement("div");
            row.className = "bzwm-tx-row";
            row.title = `${fmtClock(it.ts)} ${it.label}${it.tag ? ` [${it.tag}]` : ""}`;

            const left = document.createElement("div");
            left.className = "bzwm-tx-left";
            const dirEl = document.createElement("span");
            dirEl.className = `bzwm-tx-dir ${it.dir}`;
            dirEl.textContent = it.dir === "up" ? "↑写" : it.dir === "down" ? "↓读" : "⚡推";
            const lbl = document.createElement("span");
            lbl.className = "bzwm-tx-label";
            lbl.textContent = it.label;
            left.append(dirEl, lbl);
            if (it.tag) {
                const tg = document.createElement("span");
                tg.className = "bzwm-tx-tag";
                tg.textContent = it.tag;
                left.appendChild(tg);
            }

            const right = document.createElement("div");
            right.className = "bzwm-tx-right";
            if (it.bytes > 0) {
                const bEl = document.createElement("span");
                bEl.textContent = fmtBytes(it.bytes);
                right.appendChild(bEl);
            }
            if (it.ms > 0) {
                const mEl = document.createElement("span");
                mEl.textContent = fmtMs(it.ms);
                right.appendChild(mEl);
            }
            const stEl = document.createElement("span");
            stEl.className = `bzwm-tx-st ${it.status}`;
            stEl.textContent = it.statusText;
            const tEl = document.createElement("span");
            tEl.textContent = fmtClock(it.ts);
            right.append(stEl, tEl);

            row.append(left, right);
            list.appendChild(row);
        }
        pane.appendChild(list);
        return;
    }

    if (curTab === "history") {
        if (!WM.history.length) {
            const emp = document.createElement("div");
            emp.className = "bzwm-empty";
            emp.textContent = "暂无历史记录，运行完成后自动记录耗时与峰值显存用于前后对比";
            pane.appendChild(emp);
            return;
        }
        const hHead = document.createElement("div");
        hHead.className = "bzwm-hist-head";
        const hTip = document.createElement("span");
        hTip.textContent = `最近 ${WM.history.length} 次运行（点击展开耗时明细）`;
        const clrBtn = document.createElement("button");
        clrBtn.type = "button";
        clrBtn.className = "bzwm-link-btn";
        clrBtn.textContent = "清空";
        clrBtn.onclick = (e) => {
            e.stopPropagation();
            WM.history = [];
            WM.vHist += 1;
            node._bzWmExpandedHist = null;
            for (const inst of WM.instances) persistNodeState(inst);
            scheduleUpdateAll();
        };
        hHead.append(hTip, clrBtn);
        pane.appendChild(hHead);

        WM.history.slice(0, 6).forEach((rec, i) => {
            const row = document.createElement("div");
            row.className = "bzwm-hist-row";
            row.onclick = (e) => {
                e.stopPropagation();
                node._bzWmExpandedHist = (node._bzWmExpandedHist === rec.id) ? null : rec.id;
                updatePanel(node, true);
            };

            const main = document.createElement("div");
            main.className = "bzwm-hist-main";
            const left = document.createElement("div");
            left.className = "bzwm-hist-left";
            const dot = document.createElement("span");
            dot.style.cssText = `width:7px;height:7px;border-radius:50%;flex-shrink:0;background:${rec.status === "done" ? "#30D158" : rec.status === "error" ? "#FF453A" : "#FF9F0A"}`;
            const tSp = document.createElement("span");
            tSp.className = "bzwm-hist-time";
            tSp.textContent = fmtClock(rec.ts);
            const dSp = document.createElement("span");
            dSp.className = "bzwm-hist-dur";
            dSp.textContent = fmtSec(rec.totalSec);
            const vSp = document.createElement("span");
            vSp.className = "bzwm-hist-vram";
            vSp.textContent = `峰值 ${Number(rec.peakVramGb || 0).toFixed(1)}G`;
            left.append(dot, tSp, dSp, vSp);

            const delta = document.createElement("span");
            if (rec.status === "error") {
                delta.className = "bzwm-delta fail";
                delta.textContent = "失败";
            } else if (rec.status === "interrupted") {
                delta.className = "bzwm-delta slower";
                delta.textContent = "中断";
            } else {
                const prevOk = WM.history.slice(i + 1).find((x) => x.status === "done");
                if (prevOk && prevOk.totalSec > 0.1) {
                    const diff = rec.totalSec - prevOk.totalSec;
                    const pct = (Math.abs(diff) / prevOk.totalSec) * 100;
                    if (diff < -0.3) {
                        delta.className = "bzwm-delta faster";
                        delta.textContent = `▼ 快 ${fmtSec(-diff)} (-${pct.toFixed(0)}%)`;
                    } else if (diff > 0.3) {
                        delta.className = "bzwm-delta slower";
                        delta.textContent = `▲ 慢 ${fmtSec(diff)} (+${pct.toFixed(0)}%)`;
                    } else {
                        delta.className = "bzwm-delta same";
                        delta.textContent = "≈ 持平";
                    }
                } else {
                    delta.className = "bzwm-delta same";
                    delta.textContent = "基准";
                }
            }
            main.append(left, delta);
            row.appendChild(main);

            if (node._bzWmExpandedHist === rec.id) {
                const det = document.createElement("div");
                det.className = "bzwm-hist-detail";
                if (rec.errTitle) {
                    det.textContent = `失败原因：${rec.errTitle}`;
                } else if (rec.top3 && rec.top3.length) {
                    det.textContent = "最耗时 Top 3：" + rec.top3.map((x, k) => `${k + 1}. ${x.name} (${fmtSec(x.dur)})`).join("  ·  ");
                } else {
                    det.textContent = "本次全部命中缓存或无显著耗时节点。";
                }
                row.appendChild(det);
            }
            pane.appendChild(row);
        });
        return;
    }

    // 运行日志
    if (!WM.logs.length) {
        const emp = document.createElement("div");
        emp.className = "bzwm-empty";
        emp.textContent = "暂无运行日志";
        pane.appendChild(emp);
        return;
    }
    const list = document.createElement("div");
    list.className = "bzwm-log-list";
    for (const lg of WM.logs) {
        const it = document.createElement("div");
        it.className = "bzwm-log-item";
        const tEl = document.createElement("span");
        tEl.className = "bzwm-log-t";
        tEl.textContent = lg.t;
        const mEl = document.createElement("span");
        mEl.className = "bzwm-log-m" + (lg.level === "err" ? " err" : lg.level === "ok" ? " ok" : lg.level === "warn" ? " warn" : "");
        mEl.textContent = lg.msg;
        it.append(tEl, mEl);
        list.appendChild(it);
    }
    pane.appendChild(list);
}

// ── 面板挂载 ──────────────────────────────────────────────────────────────────
function setupMonitorNode(node) {
    if (node._bzWmReady) return;
    node._bzWmReady = true;
    node._bzWmTab = "top";
    node._bzWmTxFilter = "all";
    node._bzWmShowRaw = false;
    node._bzWmExpandedHist = null;

    if (!node.properties) node.properties = {};
    if (!node.properties["bz_wm_w"]) {
        node.properties["bz_wm_w"] = Math.max(MIN_W, node.size?.[0] || DEFAULT_W);
    }

    hideStateWidget(node);
    restoreNodeState(node, false);

    const root = document.createElement("div");
    root.className = "bzwm-root";
    // 拦截点击/按键避免误拖画布，同时允许非滚动区滚轮正常缩放画布
    root.addEventListener("mousedown", (e) => e.stopPropagation());
    root.addEventListener("pointerdown", (e) => e.stopPropagation());
    root.addEventListener("keydown", (e) => e.stopPropagation());
    root.addEventListener("wheel", (e) => {
        const sc = e.target && e.target.closest && e.target.closest(".bzwm-log-list, .bzwm-tx-list, .bzwm-err-raw");
        if (sc && sc.scrollHeight > sc.clientHeight + 1) {
            e.stopPropagation();
        }
    }, { passive: true });

    node._bzRoot = root;
    node._bzUi = buildPanelSkeleton(node, root);
    node._bzDomW = node.addDOMWidget("workflow_monitor_ui", "workflow_monitor_ui", root, {
        serialize: false,
        getMinHeight: () => node._bzWmHeight || 320,
    });

    const wi = node.widgets.indexOf(node._bzDomW);
    if (wi > 0) node.widgets.splice(0, 0, node.widgets.splice(wi, 1)[0]);

    // 监听内容实际折行高度变化（拖宽/展开/折行自动贴合，绝不溢出裁切）
    if (typeof ResizeObserver === "function") {
        const ro = new ResizeObserver(() => {
            if (!node.flags || !node.flags.collapsed) scheduleHeightSync(node);
        });
        ro.observe(root);
        node._bzWmRo = ro;
    }

    WM.instances.add(node);
    ensureGlobalListeners();
    ensureTimers();
    updatePanel(node, true);
    scheduleHeightSync(node);
}

// ── 注册扩展 ──────────────────────────────────────────────────────────────────
app.registerExtension({
    name: "banzhang.workflow.monitor.apple",

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_TYPE) return;

        const origCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = origCreated ? origCreated.apply(this, arguments) : undefined;
            setupMonitorNode(this);
            return r;
        };

        const origConfigure = nodeType.prototype.configure;
        nodeType.prototype.configure = function (info) {
            const r = origConfigure ? origConfigure.apply(this, arguments) : undefined;
            hideStateWidget(this);
            restoreNodeState(this, true);
            if (!this.properties) this.properties = {};
            if (!this.properties["bz_wm_w"]) {
                this.properties["bz_wm_w"] = Math.max(MIN_W, this.size?.[0] || DEFAULT_W);
            }
            if (this._bzUi) {
                updatePanel(this, true);
                scheduleHeightSync(this);
            }
            return r;
        };

        // 铁律：onResize 是尺寸唯一写入口，精确按 resizing_node === this 分流，并放行折叠态
        const origResize = nodeType.prototype.onResize;
        nodeType.prototype.onResize = function (size) {
            if (origResize) origResize.apply(this, arguments);
            if (this._bz_fixingW) return;
            if (this.flags && this.flags.collapsed) return;
            const userResizing = app.canvas && app.canvas.resizing_node === this;
            if (!this.properties) this.properties = {};
            if (userResizing) {
                const w = Math.max(MIN_W, Math.round(size[0]));
                this.properties["bz_wm_w"] = w;
                scheduleHeightSync(this);
            } else {
                const savedW = Math.max(MIN_W, Number(this.properties["bz_wm_w"] || DEFAULT_W));
                const h = (this._bzWmHeight || 320) + 40;
                if (Math.abs(size[0] - savedW) > 1 || Math.abs(size[1] - h) > 2) {
                    this._bz_fixingW = true;
                    try { this.setSize([savedW, h]); } finally { this._bz_fixingW = false; }
                }
            }
        };

        const origRemoved = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function () {
            if (this._bzWmRo) {
                try { this._bzWmRo.disconnect(); } catch (_) {}
                this._bzWmRo = null;
            }
            if (this._bzSizeRaf) {
                cancelAnimationFrame(this._bzSizeRaf);
                this._bzSizeRaf = 0;
            }
            WM.instances.delete(this);
            stopTimersIfUnused();
            return origRemoved ? origRemoved.apply(this, arguments) : undefined;
        };
    },
});
