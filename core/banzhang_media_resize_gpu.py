"""RTX 缩放和原生视频的 CUDA 流水线。压缩包可在主机，解码后的画面留在显卡。"""

from contextlib import ExitStack, contextmanager
from dataclasses import replace
from fractions import Fraction
from itertools import chain, islice
from pathlib import Path
import io
import shutil
import subprocess
import tempfile

import av
import torch
import torch.nn.functional as F

import folder_paths
from comfy import model_management
from comfy.utils import ProgressBar
from comfy_api.latest import VideoFromComponents, VideoFromFile, VideoFromList

from .. import banzhang_nvidia_vfx_engine as vfx
from ..banzhang_ffmpeg import find_ffmpeg
from .banzhang_compare_gpu import _EncodeMemory, _batch_limit, _file_frames, _rgb, _stream_source


_VIDEO_CLOCK = Fraction(1, 90000)
_BATCH_PIXELS = 8 * 1024 * 1024


def video_dimensions(video):
    if isinstance(video, VideoFromList):
        dimensions = [video_dimensions(clip) for clip in video.videos]
        if any(size != dimensions[0] for size in dimensions):
            raise ValueError("拼接视频各段尺寸不同，请先逐段缩放到同一尺寸。")
        return dimensions[0]
    if isinstance(video, VideoFromFile):
        crop = getattr(video, "_VideoFromFile__crop", None)
        if crop is not None:
            # 原生裁剪输出已规范化。其 get_dimensions 会用 CPU 解码一帧来检查旋转。
            return crop[2:]
    elif not isinstance(video, VideoFromComponents):
        raise ValueError("GPU 缩放需要原生文件视频、拼接视频或由图像创建的视频。")
    return video.get_dimensions()


def _cuda_resize(images, size):
    old_h, old_w = images.shape[1:3]
    if (old_h, old_w) == size:
        return images
    samples = images.movedim(-1, 1)
    if samples.dtype in (torch.float16, torch.bfloat16):
        samples = samples.float()
    return F.interpolate(samples, size=size, mode="bicubic", align_corners=False,
                         antialias=size[0] < old_h or size[1] < old_w).clamp_(0, 1).movedim(1, -1)


def _batch_size(source, target):
    pixels = max(source[0], target[0]) * max(source[1], target[1])
    return max(1, min(8, _BATCH_PIXELS // pixels))


@contextmanager
def _scaler(source, target, device):
    enlarge = target != source and all(b >= a for a, b in zip(source, target))
    if not enlarge:
        yield lambda frames: _cuda_resize(frames, target)
        return

    vfx.require_sdk()
    effect_height, effect_width = ((value + 7) // 8 * 8 for value in target)
    with vfx.nvvfx.VideoSuperRes(
        quality=vfx.nvvfx.QualityLevel.HIGHBITRATE_MEDIUM, strength=1.0,
        device=device.index, image_encoding=vfx.nvvfx.ImageEncoding.RGB10A2,
    ) as effect:
        effect.output_width, effect.output_height = effect_width, effect_height
        effect.load()

        def upscale(frames):
            packed = vfx.pack_rgb10a2(frames[..., :3].float())
            output = torch.empty((len(frames), effect_height, effect_width, 3),
                                 device=device, dtype=torch.float32)
            for index, frame in enumerate(packed):
                vfx.copy_effect_output(effect.run(frame).image, output[index], "RGB10A2")
            output = _cuda_resize(output, target)
            if frames.shape[-1] > 3:
                output = torch.cat((output, _cuda_resize(frames[..., 3:], target)), dim=-1)
            return output

        yield upscale


def resize_images(images, size, device, *, alpha=False):
    source = tuple(images.shape[1:3])
    if source == size:
        return images
    if not len(images) or images.shape[-1] not in ((1,) if alpha else (3, 4)):
        raise ValueError("图像缩放需要至少一帧 RGB 或 RGBA 图像。")
    chunk = _batch_size(source, size)
    output = torch.empty((len(images), *size, images.shape[-1]), device=device, dtype=images.dtype)
    progress = ProgressBar(len(images))
    with torch.cuda.device(device), ExitStack() as stack:
        run = (lambda frames: _cuda_resize(frames, size)) if alpha else stack.enter_context(_scaler(source, size, device))
        for index in range(0, len(images), chunk):
            model_management.throw_exception_if_processing_interrupted()
            frames = images[index:index + chunk].to(device=device)
            output[index:index + len(frames)].copy_(run(frames))
            progress.update_absolute(index + len(frames))
    return output


class _VideoEncoder:
    """向 NVENC 提交可注册显存，不经主机像素缓冲。"""

    def __init__(self, stack, path, size, fps, device, first_frame, depth):
        self.height, self.width = size
        self.ten_bit = depth > 8
        self.format = "p010le" if self.ten_bit else "nv12"
        codec = "hevc_nvenc" if self.ten_bit or max(size) > 4096 else "h264_nvenc"
        pitch = (self.width + 31) // 32 * 32
        byte_pitch = pitch * (2 if self.ten_bit else 1)
        owner = _EncodeMemory((1, self.height * 3 // 2, byte_pitch))
        storage = torch.as_tensor(owner, device=device)[0]
        self.storage = storage.view(torch.uint16) if self.ten_bit else storage
        ctx_options = {"preset": "p4", "tune": "ll", "rc": "constqp", "qp": "15",
                       "bf": "0", "zerolatency": "1", "delay": "0", "g": str(max(1, round(fps * 2)))}
        self.file = stack.enter_context(av.open(str(path), "w", format="mp4",
                                                options={"video_track_timescale": "90000"}))
        self.stream = self.file.add_stream(codec, rate=fps, options=ctx_options)
        self.stream.width, self.stream.height = self.width, self.height
        self.stream.pix_fmt = "cuda"
        ctx = self.stream.codec_context
        ctx.time_base = _VIDEO_CLOCK
        matrix = first_frame.colorspace
        ctx.colorspace = matrix if matrix in (1, 5, 6, 9) else 6
        ctx.color_primaries = first_frame.color_primaries
        ctx.color_trc = first_frame.color_trc
        ctx.color_range = 1
        self.kr, self.kb = {1: (0.2126, 0.0722), 9: (0.2627, 0.0593)}.get(matrix, (0.299, 0.114))

    def write(self, rgb, pts):
        r, g, b = rgb.unbind(-1)
        kr, kb = self.kr, self.kb
        y = kr * r + (1 - kr - kb) * g + kb * b
        uv = torch.stack(((b - y) / (2 * (1 - kb)), (r - y) / (2 * (1 - kr))))
        uv = F.avg_pool2d(uv, 2).movedim(0, -1)
        y_out = self.storage[:self.height, :self.width]
        uv_out = self.storage[self.height:, :self.width].unflatten(-1, (self.width // 2, 2))
        levels = 4 if self.ten_bit else 1
        shift = 64 if self.ten_bit else 1
        y_out.copy_(y.mul_(219 * levels).add_(16 * levels).round_().mul_(shift))
        uv_out.copy_(uv.mul_(224 * levels).add_(128 * levels).round_().mul_(shift))
        frame = av.VideoFrame.from_dlpack((y_out, uv_out), format=self.format, width=self.width,
                                          height=self.height, current_ctx=True)
        frame.pts, frame.time_base = pts, _VIDEO_CLOCK
        packets = self.stream.encode(frame)
        if not packets:
            raise RuntimeError("NVENC 未按零延迟模式返回数据，无法安全复用编码显存。")
        self.file.mux(packets)

    def finish(self):
        self.file.mux(self.stream.encode())


def _copy_audio(source, video_path, output, start, duration):
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("找不到 FFmpeg，无法直拷音轨。")
    if isinstance(source, io.BytesIO):
        source_path = output.with_name("source.mkv")
        source_path.write_bytes(source.getbuffer())
    else:
        source_path = source
    args = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(video_path)]
    if start:
        args += ["-ss", f"{float(start):.9f}"]
    if duration:
        args += ["-t", f"{float(duration):.9f}"]
    args += ["-i", str(source_path), "-map", "0:v:0", "-map", "1:a?", "-map_metadata", "1",
             "-map_metadata:s:v:0", "-1", "-map_chapters", "-1", "-c", "copy",
             "-avoid_negative_ts", "disabled"]
    if output.suffix == ".mp4":
        args += ["-video_track_timescale", "90000"]
    args.append(str(output))
    with tempfile.TemporaryFile() as errors, subprocess.Popen(
        args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=errors,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as process:
        try:
            while process.poll() is None:
                model_management.throw_exception_if_processing_interrupted()
                try:
                    process.wait(timeout=0.25)
                except subprocess.TimeoutExpired:
                    continue
            if process.returncode:
                errors.seek(0)
                detail = errors.read(2048).decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"视频音轨直拷失败：{detail}")
        finally:
            if process.poll() is None:
                process.kill()
    if isinstance(source, io.BytesIO):
        source_path.unlink()


def _timestamp(frame):
    return None if frame.pts is None else Fraction(frame.pts * frame.time_base)


def _encode_file(stack, video, raw_file, size, device):
    source = video.get_stream_source()
    with av.open(_stream_source(source)) as headers:
        raw_duration = Fraction(headers.duration or 0, av.time_base)
        source_clock = Fraction(headers.start_time or 0, av.time_base)
        # AAC 等常见音轨保存在 MP4，兼容原生保存节点的直拷。
        mp4_audio = all(stream.codec_context and stream.codec_context.name in
                        ("aac", "mp3", "ac3", "eac3", "alac", "opus") for stream in headers.streams.audio)
    depth = video.get_bit_depth()
    chroma = video.get_chroma_subsampling()
    height, width = size
    if width % 2 or height % 2 or width < 160 or height < 64:
        raise ValueError("当前 GPU 视频编码要求宽、高为偶数，且宽至少 160、高至少 64 像素。")
    if depth > 10 or chroma not in (None, "420"):
        raise ValueError(f"当前 GPU 视频缩放支持 8/10 位 4:2:0，源视频为 {depth} 位 {chroma or '未知色度'}。")

    start = Fraction(str(getattr(video, "_VideoFromFile__start_time", 0)))
    duration = Fraction(str(getattr(video, "_VideoFromFile__duration", 0)))
    if start < 0:
        if not raw_duration:
            raise ValueError("无法从视频容器读取总时长，GPU 缩放无法确定倒数裁剪的位置。")
        start = max(0, raw_duration + start)
    crop = getattr(video, "_VideoFromFile__crop", None)
    frames, fps, count, _ = _file_frames(stack, source, device, start + source_clock, duration, crop)
    first = next(frames, None)
    if first is None:
        raise ValueError("视频没有可以缩放的画面。")
    first_rgb = _rgb(first, device)
    source_size = tuple(first_rgb.shape[:2])
    chunk = min(_batch_size(source_size, size), _batch_limit(source_size[1], source_size[0]))
    encoder = _VideoEncoder(stack, raw_file, size, fps, device, first[0], depth)
    process = stack.enter_context(_scaler(source_size, size, device))
    origin = _timestamp(first[0])
    estimated = count or round((duration or max(0, raw_duration - start)) * fps)
    progress = ProgressBar(estimated) if estimated else None
    pending = chain((first,), frames)
    last_pts, processed = -1, 0
    while group := list(islice(pending, chunk)):
        model_management.throw_exception_if_processing_interrupted()
        rgb = process(torch.stack([first_rgb if raw is first else _rgb(raw, device) for raw in group]))
        for frame_pixels, (frame, _) in zip(rgb, group):
            stamp = _timestamp(frame)
            elapsed = stamp - origin if stamp is not None and origin is not None else Fraction(processed) / fps
            pts = max(last_pts + 1, round(elapsed / _VIDEO_CLOCK))
            encoder.write(frame_pixels, pts)
            last_pts, processed = pts, processed + 1
        if progress:
            progress.update_absolute(processed, total=max(processed, progress.total))
    encoder.finish()
    if start and origin is not None:
        audio_start = max(0, origin - source_clock)
        duration = max(0, start + duration - audio_start) if duration else 0
        start = audio_start
    return source, start, duration, ".mp4" if mp4_audio else ".mkv"


def resize_video(video, size, device):
    if isinstance(video, VideoFromComponents):
        components = video.get_components()
        images = resize_images(components.images, size, device)
        alpha = components.alpha
        if alpha is not None:
            alpha = resize_images(alpha.reshape(*alpha.shape[:3], 1), size, device, alpha=True)
            alpha = alpha if components.alpha.ndim == 4 else alpha.squeeze(-1)
        return VideoFromComponents(replace(components, images=images, alpha=alpha),
                                   bit_depth=video.get_bit_depth(), color_space=video.get_color_space(),
                                   chroma_subsampling=video.get_chroma_subsampling())
    if isinstance(video, VideoFromList):
        clips = [clip if video_dimensions(clip) == size[::-1] else resize_video(clip, size, device)
                 for clip in video.videos]
        return VideoFromList(clips, complete_audio=video.complete_audio)
    if not isinstance(video, VideoFromFile):
        raise ValueError("GPU 缩放需要原生文件视频、拼接视频或由图像创建的视频。")

    root = Path(folder_paths.get_temp_directory()).resolve()
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(dir=root, prefix="bz_resize_"))
    raw_file = directory / "video.mp4"
    try:
        with torch.cuda.device(device), ExitStack() as stack:
            source, start, duration, suffix = _encode_file(stack, video, raw_file, size, device)
        output = directory / f"result{suffix}"
        _copy_audio(source, raw_file, output, start, duration)
        raw_file.unlink()
        return VideoFromFile(str(output))
    except BaseException:
        if directory.resolve().parent == root:
            shutil.rmtree(directory, ignore_errors=True)
        raise
