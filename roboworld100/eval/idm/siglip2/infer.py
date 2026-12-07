"""One frozen SigLIP2 vision encoder and deterministic endpoint regression head."""

import numpy as np

from roboworld100.third_party import ensure_third_party_import

from ..contracts import e0_layout, extract_views
from .model import build_model


def architecture(platform):
    views = {"flexiv": 4, "umi_single": 2, "ego": 27}.get(platform, 6)
    dim = {"umi_single": 10, "ego": 57}.get(platform, 20)
    return dict(
        horizon=1,
        num_views=views,
        action_dim=dim,
        gripper_indices=() if dim == 57 else tuple(range(9, dim, 10)),
    )


def normalization(platform, contract):
    if isinstance(contract.get("normalization"), dict):
        stats = contract["normalization"]
        low, scale = stats["low"], stats["scale"]
    elif platform == "ego":
        low, scale = contract["center"], contract["scale"]
    elif platform == "flexiv":
        low, scale = contract["q01"], contract["scale"]
    else:
        i = 1 if platform == "tianji" else 0
        low, scale = contract["low"][i], contract["scale"][i]
    low, scale = np.asarray(low, np.float32), np.asarray(scale, np.float32)
    if (
        low.shape != (architecture(platform)["action_dim"],)
        or scale.shape != low.shape
        or not np.isfinite([low, scale]).all()
        or (scale <= 0).any()
    ):
        raise ValueError("Invalid frozen endpoint normalization")
    return low, scale


class FeatureEncoder:
    def __init__(self, platform, settings):
        ensure_third_party_import("groot-dreams", "gr00t")

        import torch
        from gr00t.model.action_head.siglip import SiglipModel
        from transformers import AutoProcessor

        self.platform = platform
        encoder = settings["encoder"]
        processor_args = {"use_fast": False} if platform == "simulation" else {}
        self.processor = AutoProcessor.from_pretrained(
            encoder, local_files_only=True, **processor_args
        ).image_processor
        self.encoder = (
            SiglipModel.from_pretrained(encoder, torch_dtype=torch.bfloat16, local_files_only=True)
            .vision_model.cuda()
            .eval()
            .requires_grad_(False)
        )
        if platform == "ego":
            from ultralytics import YOLO

            from ...paired_io import file_hash

            if file_hash(settings["detector"]) != settings["detector_sha256"]:
                raise ValueError("Frozen hand detector checksum mismatch")
            self.detector = YOLO(settings["detector"])
            if self.detector.names != {0: "left", 1: "right"}:
                raise ValueError("Unexpected hand detector class order")

    def __call__(self, frames):
        import torch
        from PIL import Image

        detections = [None] * len(frames)
        if self.platform == "ego":
            outputs = self.detector.predict(
                source=[np.ascontiguousarray(f[:, :, ::-1]) for f in frames],
                conf=0.3,
                device=0,
                imgsz=640,
                verbose=False,
                half=False,
            )
            detections = [b.boxes.data.cpu().numpy() for b in outputs]
        images = [
            Image.fromarray(view)
            for frame, boxes in zip(frames, detections, strict=True)
            for view in extract_views(self.platform, frame, boxes)
        ]
        pixels = (
            self.processor(images=images, return_tensors="pt")["pixel_values"].cuda().bfloat16()
        )
        with torch.inference_mode():
            features = self.encoder(pixels)["last_hidden_state"]
        return features.to(torch.float16).reshape(len(frames), -1, 256, 1024)


class Siglip2IDM:
    def __init__(self, platform, settings):
        import torch

        self.platform = platform
        payload = torch.load(settings["checkpoint"], map_location="cpu", weights_only=False)
        contract = payload["contract"]
        self.low, self.scale = normalization(platform, contract)
        self.gripper_scale = self.scale[9] if platform == "umi_single" else self.scale[9::10]
        self.head = build_model(**architecture(platform))
        self.head.load_state_dict(payload["model"], strict=True)
        self.head.cuda().eval().requires_grad_(False)
        self.encode = FeatureEncoder(platform, settings)

    def predict(self, frames, windows, seed):
        import torch

        result = []
        with torch.inference_mode():
            for i in range(0, len(windows), 8):
                ids, inverse = np.unique(windows[i : i + 8].flatten(), return_inverse=True)
                features = self.encode([frames[int(j)] for j in ids])[inverse.tolist()]
                features = features.reshape(-1, 2, *features.shape[1:])
                x = e0_layout(features) if self.platform == "ego" else features.flatten(1, 2)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y = self.head.predict(x).float().cpu().numpy()[:, 0]
                result.append(
                    self.low + self.scale * (y if self.platform == "ego" else (y + 1) * 0.5)
                )
        return np.concatenate(result)
