"""读取工作室上传的参考图；只允许访问专用 input 子目录。"""
from pathlib import Path
import json

SUBDIR = 'bz_h3_multiswap'


def options(raw):
    try:
        data = json.loads(raw or '{}')
    except (TypeError, ValueError) as exc:
        raise ValueError('人物绑定数据损坏，请清空绑定并重新识别。') from exc
    if not isinstance(data, dict):
        raise ValueError('人物绑定数据格式错误。')
    uploads = data.get('uploads', {})
    if not isinstance(uploads, dict) or any(k not in ('1', '2', '3') or not isinstance(v, str) for k, v in uploads.items()):
        raise ValueError('参考图上传记录无效。')
    return data


def load_reference(name):
    import folder_paths
    import numpy as np
    import torch
    from PIL import Image, ImageOps
    if not name or '/' in name or '\\' in name or name in ('.', '..'):
        raise ValueError('参考图文件名无效，请重新上传。')
    root = (Path(folder_paths.get_input_directory()) / SUBDIR).resolve()
    file = (root / name).resolve()
    if file.parent != root or not file.is_file():
        raise ValueError('参考图文件不存在或路径无效，请重新上传。')
    try:
        with Image.open(file) as image:
            if getattr(image, 'n_frames', 1) != 1:
                raise ValueError('请选择单张静态参考图。')
            rgb = ImageOps.exif_transpose(image).convert('RGB')
            return torch.from_numpy(np.array(rgb, dtype=np.float32) / 255.0).unsqueeze(0)
    except OSError as exc:
        raise ValueError('无法读取参考图片，请上传有效的 JPG、PNG 或 WebP。') from exc
