// 积雪模型参考小唐 Xiaotang Xmas 的 SnowBank.cs，已按画布坐标和固定容量重新实现。
export const clamp = (value, min, max) => Math.min(max, Math.max(min, value));

export class Snowpack {
    constructor(columns, limit, initial = 0) {
        this.depth = new Float32Array(columns);
        this.depth.fill(initial);
        this.limit = limit;
        this.overflow = new Float32Array(2);
        this.last = columns - 1;
    }

    column(position) {
        return clamp(Math.floor(position * this.depth.length), 0, this.last);
    }

    add(position, amount) {
        const column = this.column(position);
        const next = this.depth[column] + amount;
        this.depth[column] = Math.min(this.limit, next);
        if (next > this.limit) {
            if (column === 0) this.overflow[0] += next - this.limit;
            else if (column === this.last) this.overflow[1] += next - this.limit;
        }
    }

    settle(dt, openEdges) {
        const cells = this.depth;
        const packing = dt * 0.035;
        for (let i = 1; i <= this.last; i++) {
            const delta = cells[i - 1] - cells[i];
            const slide = Math.max(0, Math.abs(delta) - 1.8) * Math.min(0.4, dt * 5) * Math.sign(delta);
            cells[i - 1] -= slide;
            cells[i] += slide;
        }
        for (let i = 0; i <= this.last; i++) cells[i] -= cells[i] * cells[i] / this.limit * packing;
        if (!openEdges) return;
        for (let side = 0; side < 2; side++) {
            const column = side * this.last;
            const spill = Math.max(0, cells[column] - this.limit * 0.45) * dt * 2;
            cells[column] -= spill;
            this.overflow[side] += spill;
        }
    }

    take(column, amount) {
        const removed = Math.min(this.depth[column], amount);
        this.depth[column] -= removed;
        return removed;
    }

    resizeLimit(limit) {
        if (limit < this.limit) {
            for (let i = 0; i <= this.last; i++) this.depth[i] = Math.min(this.depth[i], limit);
            this.overflow.fill(0);
        }
        this.limit = limit;
    }
}
