"""Carry SAM masks between segments on identical source frames."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from . import session


class ShotOverlap:
    def __init__(self, manifest, selection, identity, uid):
        from folder_paths import get_temp_directory

        self.index = manifest["current_index"]
        self.segments = manifest["segments"]
        self.shared = None
        if manifest.get("cache_dir"):
            from tempfile import gettempdir
            root = (Path(gettempdir()) / "banzhang_shot_cache").resolve()
            shared = Path(manifest["cache_dir"]).resolve()
            if shared.is_relative_to(root) and shared != root:
                self.shared = shared
        key = session.digest([
            manifest["job_id"], manifest["slicer_node_id"], self.segments, uid,
            selection.get("source_key"), selection.get("frames"), identity,
        ])
        self.selection_key = session.digest(selection)
        self.root = Path(get_temp_directory()) / "bz_h3_multiswap" / "overlap" / key
        self.bank_dir = (self.shared / "reentry" / key) if self.shared else self.root

    def load_bank(self):
        if self.index <= 1:
            return {}
        path = self.bank_dir / "people.npz"
        if not path.is_file():
            return {}
        with np.load(path, allow_pickle=False) as data:
            return {slot: data[slot] for slot in data}

    def save_bank(self, bank):
        if bank and self.index < len(self.segments):
            self._write(self.bank_dir / "people.npz", bank)

    def preserve_prefix(self, video, count):
        if self.shared is None:
            return
        path = self.shared / f"original_prefix_{self.index:04d}.npz"
        if not count:
            path.unlink(missing_ok=True)
            return
        frames = video[:count]
        if frames.dtype != torch.uint8:
            frames = frames.mul(255).round_().byte()
        self._write(path, {"frames": frames.numpy(), "selection": self.selection_key}, compressed=False)

    def _path(self, index):
        return self.root / f"{index}.npz"

    @staticmethod
    def _window(left, right):
        if right["hard_cut_before"] or left["shot_index"] != right["shot_index"]:
            return range(0)
        return range(max(left["start"], right["start"]), min(left["end"], right["end"]))

    @staticmethod
    def load_prev_tail_from_manifest(manifest, h: int, w: int):
        """同镜头一镜到底续段时，读取上段已生成成片的末尾重叠帧（硬切或缺失返回 (None, None)）。"""
        if not isinstance(manifest, dict):
            return None, None
        segments = manifest.get("segments") or []
        cur_idx = int(manifest.get("current_index", 0) or 0)
        if cur_idx < 2 or cur_idx > len(segments):
            return None, None
        prev_seg = segments[cur_idx - 2]
        cur_seg = segments[cur_idx - 1]
        if cur_seg.get("hard_cut_before") or prev_seg.get("shot_index") != cur_seg.get("shot_index"):
            return None, None
        ov = int(cur_seg.get("overlap_prev", 0) or 0)
        if ov <= 0 or not manifest.get("cache_dir"):
            return None, None
        from tempfile import gettempdir
        root = (Path(gettempdir()) / "banzhang_shot_cache").resolve()
        cache_dir = Path(manifest["cache_dir"]).resolve()
        if not cache_dir.is_relative_to(root) or cache_dir == root:
            return None, None
        prev_idx = int(prev_seg.get("index", cur_idx - 1))
        prev_path = cache_dir / f"seg_{prev_idx:04d}.npy"
        if not prev_path.is_file():
            return None, None
        try:
            arr = np.load(prev_path, mmap_mode="r", allow_pickle=False)
            if arr.ndim != 4 or arr.shape[0] < ov or arr.shape[1] != int(h) or arr.shape[2] != int(w) or arr.shape[3] < 3:
                return None, None
            tail_np = np.array(arr[-ov:, :, :, :3], copy=True)
            tail = torch.from_numpy(tail_np).float().div_(255.0).clamp_(0.0, 1.0)
            return tail, prev_idx
        except Exception:
            return None, None

    def load(self, video, expected):
        if self.index <= 1 or not expected:
            return {}
        previous, current = self.segments[self.index - 2:self.index]
        window = self._window(previous, current)
        path = self._path(self.index)
        if not window or not path.is_file():
            return {}
        seeds = {}
        with np.load(path, allow_pickle=False) as data:
            for slot in expected:
                if slot not in data:
                    return {}
                frame = int(data[f"frame_{slot}"])
                if frame not in window:
                    return {}
                i = frame - current["start"]
                mask = data[slot]
                if mask.shape != tuple(video.shape[1:3]) or data[f"hash_{slot}"].item() != session.tensor_digest(video[i:i + 1]):
                    return {}
                seeds[slot] = [(i, mask)]
        return seeds

    def save(self, video, masks):
        if self.index >= len(self.segments):
            return
        current, following = self.segments[self.index - 1:self.index + 1]
        window = self._window(current, following)
        if not window:
            return
        path = self._path(self.index + 1)
        data = {}
        for slot, track in masks.items():
            for frame in window:
                i = frame - current["start"]
                mask = track[i] > 0.5
                if mask.any():
                    data[slot] = mask
                    data[f"frame_{slot}"] = frame
                    data[f"hash_{slot}"] = session.tensor_digest(video[i:i + 1])
                    break
            else:
                path.unlink(missing_ok=True)
                return
        self._write(path, data)

    @staticmethod
    def _write(path, data, compressed=True):
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as tmp:
            temp_path = Path(tmp.name)
        try:
            save = np.savez_compressed if compressed else np.savez
            save(temp_path, **data)
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)
