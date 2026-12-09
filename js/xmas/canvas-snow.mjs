import { SnowScene } from "./snow-scene.mjs";

const interval = 1000 / 24;
const maxPixels = 1400000;

export function mountSnow(app, api, signal, optionsAtStart) {
    const host = app.canvas?.canvas?.parentElement;
    if (!host) return;
    const layer = document.createElement("div");
    layer.dataset.bzCanvasSnow = "";
    layer.style.cssText = "position:absolute;inset:0;z-index:8;overflow:hidden;pointer-events:none;contain:strict;";
    const surface = document.createElement("canvas");
    surface.setAttribute("aria-hidden", "true");
    surface.style.cssText = "display:block;width:100%;height:100%;";
    const ctx = surface.getContext("2d");
    if (!ctx) return;
    layer.append(surface);
    host.append(layer);

    const scene = new SnowScene(optionsAtStart);
    const options = { signal };
    const vueNodes = new Map();
    let pane;
    let vueDirty = true;
    let scenePaused = true;
    let queue = null;
    let queueRevision = 0;
    let timer = 0;
    let frame = 0;
    let last = 0;

    const vueObserver = new MutationObserver(() => {
        vueDirty = true;
    });
    const canvasObserver = new ResizeObserver(refreshSize);

    function refreshSize() {
        const width = host.clientWidth;
        const height = host.clientHeight;
        scene.width = width;
        scene.height = height;
        if (width && height) {
            const resolution = Math.min(window.devicePixelRatio || 1, 1.5, Math.sqrt(maxPixels / (width * height)));
            const pixelWidth = Math.max(1, Math.floor(width * resolution));
            const pixelHeight = Math.max(1, Math.floor(height * resolution));
            if (surface.width !== pixelWidth) surface.width = pixelWidth;
            if (surface.height !== pixelHeight) surface.height = pixelHeight;
            ctx.setTransform(surface.width / width, 0, 0, surface.height / height, 0, 0);
        }
        reconcile();
    }

    function vueGeometry() {
        if (!vueDirty) return;
        vueDirty = false;
        const next = host.querySelector('[data-testid="transform-pane"]');
        if (next !== pane) {
            vueObserver.disconnect();
            vueObserver.observe(host, { childList: true });
            if (next) vueObserver.observe(next, { childList: true });
            pane = next;
        }
        vueNodes.clear();
        if (pane) for (const node of pane.querySelectorAll(".lg-node[data-node-id]")) {
            vueNodes.set(node.dataset.nodeId, node);
        }
    }

    function tick(now) {
        frame = 0;
        if (scenePaused) return;
        if (last && now - last < interval - 0.2) {
            frame = requestAnimationFrame(tick);
            return;
        }
        const dt = last ? Math.min(0.07, (now - last) / 1000) : interval / 1000;
        last = now;
        if (scene.accumulate) {
            vueGeometry();
            const box = pane ? host.getBoundingClientRect() : null;
            scene.syncRoofs(app.canvas, dt, pane ? vueNodes : null, box?.left, box?.top);
        }
        scene.step(dt);
        scene.paint(ctx);
        timer = window.setTimeout(() => {
            timer = 0;
            frame = requestAnimationFrame(tick);
        }, Math.max(0, interval - (performance.now() - now) - 4));
    }

    function reconcile() {
        const pause = signal.aborted || document.hidden || queue !== 0 || scene.width < 80 || scene.height < 90;
        if (pause === scenePaused) return;
        scenePaused = pause;
        layer.hidden = pause;
        if (pause) {
            clearTimeout(timer);
            cancelAnimationFrame(frame);
            timer = frame = 0;
        } else {
            last = 0;
            scene.roofs.forEach(roof => {
                roof.positioned = false;
                roof.vx = roof.vy = 0;
            });
            frame = requestAnimationFrame(tick);
        }
    }

    function queueState(value) {
        queue = Number.isFinite(value) ? value : null;
        queueRevision++;
        reconcile();
    }

    layer.hidden = true;
    api.addEventListener("status", event => queueState(event.detail?.exec_info?.queue_remaining), options);
    api.addEventListener("execution_start", () => queueState(1), options);
    document.addEventListener("visibilitychange", reconcile, options);
    window.addEventListener("resize", refreshSize, options);
    signal.addEventListener("abort", () => {
        reconcile();
        vueObserver.disconnect();
        canvasObserver.disconnect();
        layer.remove();
    }, { once: true });

    vueObserver.observe(host, { childList: true });
    canvasObserver.observe(host);
    refreshSize();
    // 首次打开时只读一次队列摘要，此后的状态沿用原生推送。
    const revision = queueRevision;
    void api.fetchApi("/prompt", { signal }).then(response => response.json()).then(data => {
        if (!signal.aborted && revision === queueRevision) queueState(data.exec_info?.queue_remaining);
    }).catch(error => {
        if (!signal.aborted) console.warn("[班长] 无法读取队列状态，落雪等待队列推送", error);
    });
    return next => scene.configure(next);
}
