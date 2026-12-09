import { clamp, Snowpack } from "./snowpack.mjs";

const maxParticles = 144;
const hitColumns = 40;
const snowfall = {
    light: { rate: 0.4, limit: 36 },
    medium: { rate: 1, limit: 72 },
    heavy: { rate: 1.9, limit: 98 },
    blizzard: { rate: 3.1, limit: 120 },
};
const windLevels = { calm: 0, breeze: 0.55, gust: 1 };
const depthLevels = { thin: 0.5, normal: 1, thick: 2, deep: 4 };
const roofDepth = 9;
const floorDepth = 13;

export class SnowScene {
    constructor(options = {}) {
        this.floor = new Snowpack(96, floorDepth);
        this.particles = Array.from({ length: maxParticles }, () => ({}));
        this.count = 0;
        this.buckets = Array.from({ length: hitColumns }, () => []);
        this.roofs = new Map();
        this.bounds = new Float32Array(4);
        this.time = 0;
        this.credit = 0;
        this.width = 0;
        this.height = 0;
        this.configure(options);
        if (this.accumulate) this.floor.depth.fill(1.8 * this.depthFactor);
    }

    configure({ Intensity, Wind, Accumulate, Depth }) {
        const { rate, limit } = snowfall[Intensity] ?? snowfall.medium;
        this.snowfallRate = rate;
        this.fallLimit = limit;
        const wind = windLevels[Wind] ?? 0.55;
        this.windFactor = wind && (wind + (Intensity === "blizzard" ? 0.7 : 0));
        const depth = depthLevels[Depth] ?? 1;
        if (depth !== this.depthFactor) {
            this.depthFactor = depth;
            this.floor.resizeLimit(floorDepth * depth);
            this.roofs.forEach(roof => roof.pack.resizeLimit(roofDepth * depth));
        }
        const accumulate = Accumulate !== false;
        if (this.accumulate && !accumulate) {
            this.floor.depth.fill(0);
            this.floor.overflow.fill(0);
            this.roofs.clear();
            for (const bucket of this.buckets) bucket.length = 0;
        }
        this.accumulate = accumulate;
    }

    spawn(x, y, vx, vy, radius, mass, source = null) {
        if (this.count >= maxParticles || (!source && this.count >= this.fallLimit)) return;
        const flake = this.particles[this.count++];
        flake.x = x;
        flake.y = y;
        flake.vx = vx;
        flake.vy = vy;
        flake.r = radius;
        flake.mass = mass;
        flake.source = source;
        flake.seed = Math.random() * 14;
    }

    drop(roof, fraction, drift, whole = false) {
        const pack = roof.pack;
        const stride = Math.max(1, Math.floor(pack.depth.length / 7));
        for (let i = 0; i <= pack.last; i += stride) {
            let mass = 0;
            for (let j = i; j < i + stride && j <= pack.last; j++) {
                mass += pack.take(j, pack.depth[j] * fraction);
            }
            if (mass < 0.22) continue;
            const x = roof.x + roof.width * (i + 0.5) / pack.depth.length;
            this.spawn(x, roof.y - 3, drift * 0.35 + (Math.random() - 0.5) * 24,
                whole ? 24 : 22 + Math.random() * 32, Math.min(6, 1 + Math.sqrt(mass)), mass, roof);
        }
    }

    syncRoofs(canvas, dt, vueNodes, left, top) {
        const graph = canvas.getCurrentGraph?.() ?? canvas.graph;
        const scale = canvas.ds.scale;
        const [ox, oy] = canvas.ds.offset;
        if (graph !== this.graph) {
            this.graph = graph;
            this.roofs.clear();
        }
        this.scale = scale;
        this.roofs.forEach(roof => { roof.visible = false; });
        for (const bucket of this.buckets) bucket.length = 0;
        let visible = 0;
        for (const node of canvas.visible_nodes ?? []) {
            if (visible >= 144) break;
            if (node.graph !== graph || node.flags?.ghost) continue;
            const box = node.getBounding?.(this.bounds) ?? this.bounds;
            let x = (box[0] + ox) * scale;
            let y = (box[1] + oy) * scale;
            let width = box[2] * scale;
            const vue = vueNodes?.get(String(node.id));
            if (vue) {
                const bounds = vue.getBoundingClientRect();
                x = bounds.left - left;
                y = bounds.top - top;
                width = bounds.width;
            }
            if (width < 12 || x + width <= 0 || x >= this.width || y < -16 || y >= this.height - 12) continue;
            visible++;
            let roof = this.roofs.get(node);
            if (!roof) {
                if (this.roofs.size >= 192) continue;
                roof = { pack: new Snowpack(clamp(Math.round(width / (8 * scale)), 6, 36), roofDepth * this.depthFactor),
                    visible: false, vx: 0, vy: 0, shedDelay: 0 };
                this.roofs.set(node, roof);
            }
            const wx = x / scale - ox;
            const wy = y / scale - oy;
            const vx = roof.positioned && !roof.offscreen ? (wx - roof.wx) * scale / dt : 0;
            const vy = roof.positioned && !roof.offscreen ? (wy - roof.wy) * scale / dt : 0;
            roof.x = x;
            roof.y = y;
            roof.width = width;
            roof.wx = wx;
            roof.wy = wy;
            roof.visible = true;
            roof.offscreen = false;
            roof.positioned = true;
            roof.shedDelay -= dt;
            const speed = Math.hypot(vx, vy);
            const jolt = Math.hypot(vx - roof.vx, vy - roof.vy);
            if (roof.shedDelay <= 0 && (speed > 240 || jolt > 270)) {
                this.drop(roof, clamp((speed + jolt) / 2200, 0.16, 0.62), clamp(vx || roof.vx, -350, 350));
                roof.shedDelay = 0.15;
            }
            roof.vx = vx;
            roof.vy = vy;
            const start = this.bucket(x);
            const end = this.bucket(x + width);
            for (let i = start; i <= end; i++) this.buckets[i].push(roof);
        }
        this.roofs.forEach((roof, node) => {
            if (roof.visible) return;
            if (graph?.getNodeById(node.id) !== node) {
                if (!roof.offscreen) this.drop(roof, 1, 0, true);
                this.roofs.delete(node);
            } else if (!roof.offscreen) {
                roof.offscreen = true;
                roof.vx = roof.vy = 0;
            } else if (this.roofs.size >= 192) this.roofs.delete(node);
        });
    }

    bucket(x) {
        return clamp(Math.floor(x * hitColumns / this.width), 0, hitColumns - 1);
    }

    step(dt) {
        this.time += dt;
        this.credit += dt * clamp(this.width * this.height / 43000, 13, 25) * this.snowfallRate;
        while (this.credit >= 1) {
            this.credit--;
            if (this.count >= this.fallLimit) continue;
            const depth = Math.random();
            this.spawn(Math.random() * this.width, -4, 0, 58 + depth * 82,
                0.75 + depth * 1.9, depth > 0.26 ? 1.25 + depth : 0);
        }
        const snowScale = clamp(this.scale ?? 1, 0.45, 1.6);
        this.roofs.forEach(roof => {
            if (!roof.visible) return;
            roof.pack.settle(dt, true);
            for (let edge = 0; edge < 2; edge++) {
                const amount = roof.pack.overflow[edge];
                if (amount < 1.8) continue;
                const drift = edge ? 1 : -1;
                this.spawn(roof.x + roof.width * edge + 2 * drift, roof.y, 12 * drift, 28, 2.6, amount, roof);
                roof.pack.overflow[edge] = 0;
            }
        });
        const { accumulate, windFactor } = this;
        if (accumulate) this.floor.settle(dt, false);
        const wind = Math.sin(this.time * 0.54) * 27 * windFactor;
        const flutter = windFactor ? 10 : 0;
        for (let i = this.count - 1; i >= 0; i--) {
            const flake = this.particles[i];
            const previousY = flake.y;
            flake.x += (flake.vx + wind + Math.sin(this.time * 2 + flake.seed) * flutter) * dt;
            flake.y += flake.vy * dt;
            if (flake.source) flake.vy += dt * 260;
            let target;
            let hit = accumulate ? this.height - this.floor.depth[this.floor.column(flake.x / this.width)] : this.height;
            if (accumulate && flake.mass) for (const roof of this.buckets[this.bucket(flake.x)]) {
                if (roof === flake.source || flake.x < roof.x || flake.x >= roof.x + roof.width) continue;
                const relative = (flake.x - roof.x) / roof.width;
                const top = roof.y - roof.pack.depth[roof.pack.column(relative)] * snowScale;
                if (top >= previousY && top <= flake.y && top < hit) {
                    hit = top;
                    target = roof;
                }
            }
            if (flake.y < hit && flake.x > -20 && flake.x < this.width + 20) continue;
            if (target) target.pack.add((flake.x - target.x) / target.width, flake.mass);
            else if (accumulate && flake.y >= hit && flake.x >= 0 && flake.x <= this.width) {
                this.floor.add(flake.x / this.width, flake.mass);
            }
            this.particles[i] = this.particles[--this.count];
            this.particles[this.count] = flake;
            flake.source = null;
        }
    }

    paint(ctx) {
        const { width, height } = this;
        ctx.clearRect(0, 0, width, height);
        ctx.fillStyle = "rgba(227,242,255,.86)";
        this.roofs.forEach(roof => {
            if (roof.visible) this.paintBank(ctx, roof.pack, roof.x, roof.y, roof.width, clamp(this.scale, 0.45, 1.6));
        });
        if (this.accumulate) this.paintBank(ctx, this.floor, 0, height, width, 1);
        ctx.fillStyle = "rgba(242,249,255,.90)";
        ctx.beginPath();
        for (let i = 0; i < this.count; i++) {
            const { x, y, r, source } = this.particles[i];
            if (!source && r >= 2.27) continue;
            ctx.moveTo(x + r, y);
            ctx.arc(x, y, r, 0, Math.PI * 2);
        }
        ctx.fill();
        this.paintCrystals(ctx);
    }

    paintCrystals(ctx) {
        ctx.strokeStyle = "rgba(242,249,255,.96)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        for (let i = 0; i < this.count; i++) {
            const { x, y, r, source } = this.particles[i];
            if (source || r < 2.27) continue;
            const arm = r * 1.32;
            const dx = arm * 0.866;
            const dy = arm * 0.5;
            ctx.moveTo(x, y - arm);
            ctx.lineTo(x, y + arm);
            ctx.moveTo(x - dx, y - dy);
            ctx.lineTo(x + dx, y + dy);
            ctx.moveTo(x - dx, y + dy);
            ctx.lineTo(x + dx, y - dy);
        }
        ctx.stroke();
    }

    paintBank(ctx, pack, x, y, width, scale) {
        const step = width / pack.last;
        ctx.beginPath();
        ctx.moveTo(x, y);
        for (let i = 0; i <= pack.last; i++) ctx.lineTo(x + i * step, y - pack.depth[i] * scale);
        ctx.lineTo(x + width, y);
        ctx.fill();
    }
}
