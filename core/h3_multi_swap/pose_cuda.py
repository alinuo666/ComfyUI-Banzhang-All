"""Isolated NVIDIA GPU process for fixed-batch whole-body SimCC."""

import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pose_roi import MEAN, STD, roi_affine

runtime = Path(sys.prefix) / "Lib" / "bzms_pose_ort"
if runtime.is_dir():
    sys.path.insert(0, str(runtime))
import onnxruntime as ort


class CudaWholebody:
    def __init__(self, checkpoint, device_id):
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("ONNX Runtime CUDAExecutionProvider is unavailable.")
        self.device_id = device_id
        self.device = torch.device("cuda", device_id)
        self.stream = torch.cuda.current_stream(self.device)
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.add_free_dimension_override_by_name("batch", 1)
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        self.session = ort.InferenceSession(checkpoint, sess_options=options, providers=[
            ("CUDAExecutionProvider", {
                "device_id": device_id,
                "user_compute_stream": str(self.stream.cuda_stream),
                "arena_extend_strategy": "kSameAsRequested",
                "cudnn_conv_algo_search": "HEURISTIC",
                "cudnn_conv_use_max_workspace": "0",
                "use_tf32": "0",
            }),
        ])
        self.session.disable_fallback()
        if "CUDAExecutionProvider" not in self.session.get_providers():
            raise RuntimeError("ONNX skeleton session did not initialize in strict CUDA mode.")
        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        self.height, self.width = model_input.shape[-2:]
        self.mean = torch.tensor(MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=self.device).view(1, 3, 1, 1)
        self.y, self.x = torch.meshgrid(torch.arange(self.height, device=self.device, dtype=torch.float32),
                                       torch.arange(self.width, device=self.device, dtype=torch.float32), indexing="ij")
        self.outputs = [torch.empty((1, 133, 2 * size), device=self.device, dtype=torch.float32)
                        for size in (self.width, self.height)]
        self.io = self.session.io_binding()
        for output, tensor in zip(self.session.get_outputs(), self.outputs):
            self.io.bind_output(output.name, "cuda", self.device_id, np.float32, tuple(tensor.shape), tensor.data_ptr())

    def predict(self, rgb, boxes):
        frame = torch.from_numpy(rgb).to(self.device, torch.float32).permute(2, 0, 1).unsqueeze(0)
        h, w = rgb.shape[:2]
        people = []
        for box in boxes:
            affine = roi_affine(box, self.width, self.height)
            scale = 1 / affine[0, 0]
            offset_x, offset_y = -affine[0, 2] * scale, -affine[1, 2] * scale
            # OpenCV linear remap samples at 1/32-pixel steps.
            x = (self.x * scale + offset_x).mul(32).round().div(32)
            y = (self.y * scale + offset_y).mul(32).round().div(32)
            grid = torch.stack((x * (2 / max(w - 1, 1)) - 1, y * (2 / max(h - 1, 1)) - 1), -1)[None]
            patch = F.grid_sample(frame, grid, align_corners=True).add(0.5001).floor_()
            batch = ((patch - self.mean) / self.std).contiguous()
            self.io.bind_input(self.input_name, "cuda", self.device_id, np.float32, tuple(batch.shape), batch.data_ptr())
            self.session.run_with_iobinding(self.io)
            sx, px = self.outputs[0][0].max(dim=-1)
            sy, py = self.outputs[1][0].max(dim=-1)
            people.append(torch.stack((px * (0.5 * scale) + offset_x, py * (0.5 * scale) + offset_y,
                                       torch.minimum(sx, sy)), dim=-1))
        return torch.stack(people).cpu().numpy()


def main():
    checkpoint, device, height, width = sys.argv[1:]
    height, width = int(height), int(width)
    worker = CudaWholebody(checkpoint, int(device))
    incoming, outgoing = sys.stdin.buffer, sys.stdout.buffer
    outgoing.write(b"ready\n")
    outgoing.flush()
    for line in incoming:
        boxes = json.loads(line)
        pixels = bytearray(incoming.read(height * width * 3))
        rgb = np.frombuffer(pixels, dtype=np.uint8).reshape(height, width, 3)
        outgoing.write(worker.predict(rgb, boxes).tobytes())
        outgoing.flush()


if __name__ == "__main__":
    main()
