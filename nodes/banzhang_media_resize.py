"""图像和原生视频共用的空间缩放节点。"""

import torch


MAX_SIZE = 16384
SCALE_MODE = "按倍数缩放"
SIZE_MODE = "指定输出尺寸"


def _target_size(source_size, width, height, scale):
    source_height, source_width = source_size
    if scale is not None:
        width = max(1, int(source_width * scale + 0.5))
        height = max(1, int(source_height * scale + 0.5))
    elif not width:
        width = max(1, (source_width * height + source_height // 2) // source_height)
    elif not height:
        height = max(1, (source_height * width + source_width // 2) // source_width)
    if max(width, height) > MAX_SIZE:
        raise ValueError(f"计算后的尺寸为 {width} × {height}，宽和高最多支持 {MAX_SIZE} 像素。")
    return height, width


class Banzhang_MediaResize:
    DESCRIPTION = (
        "按倍数或指定尺寸缩放图像和视频。放大使用 RTX 超分，缩小使用 CUDA 抗锯齿。\n"
        "指定尺寸时，宽、高的一项填 0 可按原比例推算，两项都填 0 时直通。\n"
        "文件视频由 NVIDIA 显卡流式解码、缩放和编码，音轨直拷。"
    )
    CATEGORY = "👨‍🏫班长/图像处理"
    FUNCTION = "resize"
    RETURN_TYPES = ("IMAGE", "VIDEO")
    RETURN_NAMES = ("images", "video")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "optional": {
                "resize_mode": ([SCALE_MODE, SIZE_MODE], {"default": SCALE_MODE,
                    "tooltip": "按倍数缩放按比例计算宽高；指定输出尺寸直接输入宽高。"}),
                "scale": ("FLOAT", {"default": 1.0, "min": 0.01, "max": MAX_SIZE, "step": 0.01,
                                    "tooltip": "0.5 为长宽各减半，2 为长宽各翻倍，1 保持原尺寸。"}),
                "width": ("INT", {"default": 0, "min": 0, "max": MAX_SIZE, "step": 1,
                                  "tooltip": "目标宽度（像素）。填 0 时按原比例计算。"}),
                "height": ("INT", {"default": 0, "min": 0, "max": MAX_SIZE, "step": 1,
                                   "tooltip": "目标高度（像素）。填 0 时按原比例计算。"}),
                "images": ("IMAGE", {"tooltip": "接单张图像或一批图像，对应图像输出。"}),
                "video": ("VIDEO", {"tooltip": "接原生视频对象，对应带音轨的视频输出。"}),
            },
        }

    @torch.no_grad()
    def resize(self, width=0, height=0, images=None, video=None, resize_mode=SIZE_MODE, scale=1.0):
        if images is None and video is None:
            raise ValueError("请至少连接一个输入端口：图像或视频。")
        # 旧 API 工作流没有尺寸模式字段，继续按原宽高执行。
        if resize_mode == SCALE_MODE:
            if not 0.01 <= scale <= MAX_SIZE:
                raise ValueError(f"缩放倍数必须在 0.01 到 {MAX_SIZE} 之间。")
            if scale == 1.0:
                return images, video
        else:
            scale = None
            if width == height == 0:
                return images, video

        image_size = tuple(images.shape[1:3]) if images is not None else None
        image_target = _target_size(image_size, width, height, scale) if image_size else None
        video_size = None
        if video is not None:
            from ..core.banzhang_media_resize_gpu import video_dimensions

            video_size = video_dimensions(video)[::-1]
        video_target = _target_size(video_size, width, height, scale) if video_size else None
        if image_target == image_size and video_target == video_size:
            return images, video

        from ..banzhang_nvidia_vfx_engine import get_effect_device
        from ..core.banzhang_media_resize_gpu import resize_images, resize_video

        _, device_index = get_effect_device()
        device = torch.device("cuda", device_index)
        if image_target != image_size:
            images = resize_images(images, image_target, device)
        if video_target != video_size:
            video = resize_video(video, video_target, device)
        return images, video


NODE_CLASS_MAPPINGS = {"Banzhang_MediaResize": Banzhang_MediaResize}
NODE_DISPLAY_NAME_MAPPINGS = {"Banzhang_MediaResize": "📐 班长·图像视频缩放"}
