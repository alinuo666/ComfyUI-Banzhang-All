# -*- coding: utf-8 -*-
"""H3 视频 VAE 作用域无损编码加速与显存水位清理。

仅在 `with EncoderSession(vae).patch():` 作用域内生效，退出即恢复原生方法；
不打任何全局猴子补丁，遇到未知 VAE 或数值校验超差自动回退原生路径。
"""

from collections import OrderedDict
from contextlib import contextmanager
import hashlib
import inspect
import torch


def _tensor_digest(t):
    a = t.detach().to("cpu").contiguous()
    h = hashlib.sha256(str((tuple(a.shape), str(a.dtype))).encode())
    h.update(memoryview(a.reshape(-1).view(torch.uint8).numpy()).cast("B"))
    return h.hexdigest()


def _h3_vae_model(vae):
    m = getattr(vae, "first_stage_model", None)
    if (m is None
            or type(m).__name__ != "MiniMaxH3VideoVAE"
            or type(m).__module__ != "comfy.ldm.minimax.vae"):
        return None
    return m


def _native_h3_model(vae):
    """严格核验底层确为官方 MiniMaxH3VideoVAE 且算法签名一致。"""
    m = _h3_vae_model(vae)
    if m is None:
        return None
    geom = (
        getattr(m, "clip_length", None),
        getattr(m, "token_drop", None),
        getattr(m, "vae_ratio_t", None),
        getattr(m, "vae_ratio", None),
    )
    if geom != (17, 3, 4, 16):
        return None
    try:
        temporal = inspect.getsource(m.encode_temporal)
        spatial = inspect.getsource(m.tiled_encode)
        compact = "".join(temporal.split())
        if list(inspect.signature(m.encode_temporal).parameters) != ["x", "device"]:
            return None
        need_t = (
            "i*self.clip_length:(i+1)*self.clip_length",
            "self._adaptive_encode(self._normalize_pixels(clip_x))",
            "torch.cat(z_list,dim=2)",
            "z[:,:,:-self.token_drop]",
            "pad_frames",
        )
        if not all(s in compact for s in need_t):
            return None
        need_s = (
            "self.split_tiles",
            "self._encode_moments",
            "self.blend",
            "latent_y_overlap",
            "latent_x_overlap",
        )
        if not all(s in spatial for s in need_s):
            return None
        if any(n in vars(m) for n in ("tiled_encode", "encode_temporal", "_encode_moments")):
            return None
    except (OSError, TypeError, AttributeError, ValueError):
        return None
    return m


def _close_enough(a, b):
    """保守数值一致性守卫：兼容 bf16/fp16 卷积微小误差，拦截实质偏差。"""
    if a.shape != b.shape:
        return False
    aa, bb = a.float(), b.float()
    delta = (aa - bb).abs()
    rms = delta.square().mean().sqrt()
    ref_rms = bb.square().mean().sqrt().clamp_min(1.0)
    return bool(torch.isfinite(delta).all()
                and float(delta.max().item()) <= 0.03125
                and float(rms.item()) <= 0.003 * float(ref_rms.item()))


@contextmanager
def _temporary_methods(obj, **methods):
    old = {k: (k in vars(obj), vars(obj).get(k)) for k in methods}
    try:
        for k, fn in methods.items():
            setattr(obj, k, fn)
        yield
    finally:
        for k, (present, value) in old.items():
            if present:
                setattr(obj, k, value)
            elif hasattr(obj, k):
                delattr(obj, k)


class _UnexpectedTileOrder(Exception):
    pass


class EncoderSession:
    """H3 视频 VAE 编码加速会话（tile 批处理 + 短尾免补齐 + 等块缓存复用）。"""

    def __init__(self, vae, batch=2, trim=True, reuse=True, interrupt=None):
        self.model = _native_h3_model(vae)
        self.batch = max(1, int(batch))
        self.trim = bool(trim)
        self.reuse = bool(reuse)
        self.interrupt = interrupt if callable(interrupt) else (lambda: None)
        self.checked = set()
        self.trim_checked = False
        self.blocks = OrderedDict()
        self.block_bytes = 0
        self.batch_calls = 0
        self.native_calls = 0
        self.trimmed = 0
        self.hits = 0

    def _encode_group(self, encode, tiles):
        self.interrupt()
        if len(tiles) > self.batch and self.batch > 1:
            out = []
            pos = 0
            while pos < len(tiles):
                group = tiles[pos:pos + self.batch]
                out.extend(self._encode_group(encode, group))
                pos += len(group)
            return out
        if len(tiles) == 1 or self.batch == 1:
            self.native_calls += len(tiles)
            return [encode(t) for t in tiles]

        key = (tuple(tiles[0].shape), str(tiles[0].dtype), len(tiles))
        oom = False
        unsupported = False
        try:
            result = encode(torch.cat(tiles, dim=0)).split(tiles[0].shape[0], dim=0)
        except torch.cuda.OutOfMemoryError:
            oom = True
        except NotImplementedError:
            unsupported = True
        except RuntimeError as exc:
            msg = str(exc).lower()
            fatal = ("illegal memory", "device-side assert", "launch failure")
            compat = ("cudnn_status_not_supported", "only supports batch size 1",
                      "batch size must be 1")
            if any(k in msg for k in fatal) or not any(k in msg for k in compat):
                raise
            unsupported = True

        if unsupported:
            self.batch = 1
            return self._encode_group(encode, tiles)
        if oom:
            self.batch = max(1, self.batch // 2)
            try:
                import comfy.model_management as mm
                mm.soft_empty_cache()
            except Exception:
                pass
            return self._encode_group(encode, tiles)
        if len(result) != len(tiles):
            raise RuntimeError("FaceFix VAE 加速：批处理输出分块数异常")

        if key not in self.checked:
            ref = encode(tiles[0])
            self.native_calls += 1
            if not _close_enough(result[0], ref):
                del result, ref
                self.batch = 1
                return self._encode_group(encode, tiles)
            self.checked.add(key)
            del ref

        self.batch_calls += 1
        return list(result)

    def _spatial(self, m, x, native_spatial, native_moments):
        yi, yl, _ = m.split_tiles(x.shape[-2])
        xi, xl, _ = m.split_tiles(x.shape[-1])
        if self.batch == 1 or not x.is_cuda:
            self.native_calls += len(yi) * len(xi)
            return native_spatial(x)

        views = [x[..., y:y + h, w:w + k]
                 for y, h in zip(yi, yl) for w, k in zip(xi, xl)]
        pending = []
        cursor = 0

        def provide(tile):
            nonlocal cursor, pending
            if (cursor >= len(views)
                    or tile.data_ptr() != views[cursor].data_ptr()
                    or tile.shape != views[cursor].shape
                    or tile.stride() != views[cursor].stride()):
                raise _UnexpectedTileOrder()
            if not pending:
                group = [views[cursor]]
                for v in views[cursor + 1:cursor + self.batch]:
                    if v.shape != group[0].shape:
                        break
                    group.append(v)
                pending = self._encode_group(native_moments, group)
            cursor += 1
            return pending.pop(0)

        try:
            with _temporary_methods(m, _encode_moments=provide):
                result = native_spatial(x)
            if cursor != len(views) or pending:
                raise _UnexpectedTileOrder()
            return result
        except _UnexpectedTileOrder:
            self.batch = 1
            pending.clear()
        return native_spatial(x)

    def _temporal(self, m, x, device, native_temporal):
        if x.ndim != 5 or x.shape[2] % 17 != 5:
            return native_temporal(x, device)
        parts = []
        for start in range(0, x.shape[2], 17):
            self.interrupt()
            raw = x[:, :, start:start + 17]
            short = raw.shape[2] == 5
            key = None
            if self.reuse and raw.device.type == "cpu":
                key = (_tensor_digest(raw), str(device), self.batch, self.trim)
                cached = self.blocks.get(key)
                if cached is not None:
                    self.blocks.move_to_end(key)
                    self.hits += 1
                    parts.append(cached.to(device))
                    continue
            clip = raw.to(device)

            def full():
                padded = (torch.cat((clip, clip[:, :, -1:].expand(
                    -1, -1, 17 - clip.shape[2], -1, -1)), dim=2) if short else clip)
                res = m._adaptive_encode(m._normalize_pixels(padded))
                return res[:, :, :2].contiguous() if short else res

            if short and self.trim:
                result = m._adaptive_encode(m._normalize_pixels(clip))
                if not self.trim_checked:
                    ref = full()
                    if not _close_enough(result, ref):
                        self.trim = False
                        result = ref
                    self.trim_checked = True
                    del ref
                else:
                    self.trimmed += 12
            else:
                result = full()

            if key is not None:
                key = (key[0], str(device), self.batch, self.trim)
                cpu = result.detach().cpu().contiguous().clone()
                size = cpu.numel() * cpu.element_size()
                if size <= (128 << 20):
                    old = self.blocks.pop(key, None)
                    if old is not None:
                        self.block_bytes -= old.numel() * old.element_size()
                    self.blocks[key] = cpu
                    self.block_bytes += size
                    while self.block_bytes > (128 << 20):
                        _, old = self.blocks.popitem(last=False)
                        self.block_bytes -= old.numel() * old.element_size()
            parts.append(result)
        return torch.cat(parts, dim=2)

    @contextmanager
    def patch(self):
        m = self.model
        if m is None or (self.batch == 1 and not self.trim and not self.reuse):
            yield
            return
        temporal = m.encode_temporal
        spatial = m.tiled_encode
        moments = m._encode_moments
        with _temporary_methods(
            m,
            tiled_encode=lambda x: self._spatial(m, x, spatial, moments),
            encode_temporal=lambda x, device: self._temporal(m, x, device, temporal),
        ):
            yield

    def summary(self):
        if self.model is None:
            return ""
        return (
            "VAE 加速统计：批处理 %d 次、单块 %d 次、省补帧 %d 帧、缓存命中 %d 块"
            % (self.batch_calls, self.native_calls, self.trimmed, self.hits)
        )

    def finish(self):
        self.blocks.clear()
        self.block_bytes = 0


def cleanup_aimdo():
    """在单次采样作业完成后清理 ComfyUI AIMDO 显存水位与预取队列，防碎片累积。"""
    try:
        import comfy.memory_management as memory_management
        if not getattr(memory_management, "aimdo_enabled", False):
            return
    except ImportError:
        return
    try:
        import comfy.model_prefetch as model_prefetch
        model_prefetch.cleanup_prefetch_queues()
    except Exception:
        pass
    try:
        import comfy.model_management as mm
        mm.reset_cast_buffers()
    except Exception:
        pass
    try:
        import comfy_aimdo.model_vbar as model_vbar
        model_vbar.vbars_reset_watermark_limits()
    except Exception:
        pass
