"""Strict temporal, spatial and physical-unit contracts for fixed IDM models."""

from functools import lru_cache

import numpy as np

PROFILES = {
    "simulation": dict(fps=25, sampled_fps=15, gap=8, stride=4, canvas=(544, 640)),
    "astribot": dict(fps=30, gap=16, stride=16, canvas=(544, 640)),
    "umi_single": dict(fps=15, gap=8, stride=4, canvas=(224, 224)),
    "aloha": dict(fps=30, gap=16, stride=16, canvas=(544, 640)),
    "tianji": dict(fps=10, gap=5, stride=5, canvas=(352, 640)),
    "flexiv": dict(fps=30, gap=16, stride=16, canvas=(256, 640)),
    "finger": dict(fps=15, gap=12, stride=4, canvas=(528, 640)),
    "gripper": dict(fps=15, gap=12, stride=4, canvas=(256, 640)),
    "ego": dict(fps=15, gap=8, stride=4, canvas=(528, 640)),
}


def aligned_content(gt, pred, device, pair):
    """Remove only recorded bottom/right model padding, never resize/truncate."""
    canvas = PROFILES[device]["canvas"]
    raw_shape = pair.get("stored_shape")
    if raw_shape is None:
        if device in ("finger", "gripper", "ego"):
            raise ValueError("stored_shape provenance required for padded device")
        raw_shape = [*canvas, 3]
    if len(raw_shape) == 4:
        raw_shape = raw_shape[1:]
    native = tuple(map(int, raw_shape))
    allowed = {
        "simulation": [(544, 640, 3)],
        "astribot": [(544, 640, 3)],
        "umi_single": [(224, 224, 3)],
        "aloha": [(544, 640, 3)],
        "tianji": [(352, 640, 3)],
        "flexiv": [(256, 640, 3)],
        "finger": [(520, 640, 3)],
        "gripper": [(256, 630, 3), (256, 640, 3)],
        "ego": [(520, 640, 3)],
    }
    if native not in allowed[device]:
        raise ValueError(f"unknown native {device} geometry {native}")
    if "resolution" in pair and tuple(pair["resolution"]) != canvas:
        raise ValueError("unexpected model resolution")
    output = []
    for name, frame in [("gt", gt), ("pred", pred)]:
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[-1] != 3:
            raise ValueError(f"{name} must be uint8 RGB")
        if frame.shape not in (native, (*canvas, 3)):
            raise ValueError(
                f"{name} shape{frame.shape} is neither native nor declared model canvas"
            )
        output.append(np.ascontiguousarray(frame[: native[0], : native[1]]))
    if output[0].shape != output[1].shape:
        raise ValueError("paired content shape mismatch")
    return tuple(output)


def crop_hands(rgb, detections):
    import cv2

    x = np.asarray(rgb)
    d = np.asarray(detections).reshape(-1, 6)
    if x.dtype != np.uint8 or x.shape != (520, 640, 3):
        raise ValueError("canonical RGB640x520 required")
    crops = []
    boxes = []
    detected = []
    scores = []
    for side in [0, 1]:
        candidates = d[
            (d[:, 5] == side)
            & (d[:, 4] >= 0.3)
            & np.isfinite(d).all(1)
            & (d[:, 2] > d[:, 0])
            & (d[:, 3] > d[:, 1])
        ]
        if len(candidates):
            best = candidates[np.argmax(candidates[:, 4])]
            cx, cy = (best[:2] + best[2:4]) / 2
            size = max(64, int(np.ceil(max(best[2] - best[0], best[3] - best[1]) * 1.5)))
            size = min(size, 1280)
            left = int(np.floor(cx - size / 2))
            top = int(np.floor(cy - size / 2))
            right = left + size
            bottom = top + size
            pad = [max(0, -top), max(0, bottom - 520), max(0, -left), max(0, right - 640)]
            full = cv2.copyMakeBorder(x, *pad, cv2.BORDER_REPLICATE)
            crop = full[top + pad[0] : bottom + pad[0], left + pad[2] : right + pad[2]]
            assert crop.shape[:2] == (size, size)
            box = [left, top, right, bottom]
            score = float(best[4])
            found = True
        else:
            crop = x
            box = [0, 0, 640, 520]
            score = 0.0
            found = False
        crops.append(cv2.resize(crop, (256, 256), interpolation=cv2.INTER_LINEAR))
        boxes.append(box)
        detected.append(found)
        scores.append(score)
    return np.stack(crops), dict(boxes=boxes, detected=detected, scores=scores)


def sampled_frames(platform, count, fps, segments=None, timestamps_ns=None):
    """Yield native indices on the IDM clock, restarting at every reconstruction cut."""
    from ..paired_io import segments_for

    if fps != PROFILES[platform]["fps"]:
        raise ValueError(f"Unexpected {platform} FPS {fps}")
    times = None
    if timestamps_ns is not None:
        times = np.asarray(timestamps_ns)
        if times.shape != (count,) or times.dtype.kind not in "iu":
            raise ValueError("Expected one integer nanosecond timestamp per frame")
    for lo, hi in segments_for(count, segments):
        ids = np.arange(lo, hi)
        if platform == "simulation":
            if times is None:
                ticks = np.arange((hi - lo - 1) * 15 // 25 + 1)
                ids = lo + (ticks * 25 + 7) // 15
            else:
                native = (times[lo:hi] - times[lo]).astype(np.float64) * 1e-9
                if np.any(np.diff(native) <= 0):
                    raise ValueError("Nonmonotone native frame clock")
                query = np.arange(int(np.floor((native[-1] + 1e-9) * 15)) + 1) / 15
                right = np.minimum(np.searchsorted(native, query), len(native) - 1)
                left = np.maximum(right - 1, 0)
                ids = lo + np.unique(
                    np.where(abs(native[left] - query) <= abs(native[right] - query), left, right)
                )
        yield ids


def endpoint_windows(platform, count, fps, segments=None, timestamps_ns=None):
    """Native input endpoints, including Simulation's 15 Hz gap and stride."""
    profile = PROFILES[platform]
    windows = []
    for ids in sampled_frames(platform, count, fps, segments, timestamps_ns):
        gap = profile["gap"]
        for i in range(0, len(ids) - gap, profile["stride"]):
            windows.append((ids[i], ids[i + gap]))
    if not windows:
        raise ValueError("No complete within-segment IDM window")
    return np.asarray(windows, dtype=np.int64)


def extract_views(platform, frame, detections=None):
    if platform in ("aloha", "astribot"):
        return [frame[2:362], frame[362:542, :320], frame[362:542, 320:]]
    if platform == "simulation":
        return [frame[2:362, 80:560], frame[362:542, 40:280], frame[362:542, 360:600]]
    if platform == "tianji":
        return [frame[2:182, :320], frame[182:350, :320], frame[182:350, 320:]]
    if platform == "umi_single":
        return [frame]
    if platform == "ego":
        if detections is None:
            raise ValueError("Ego requires frozen RGB hand detections")
        hands, _ = crop_hands(frame, detections)
        return [frame, *hands]
    rows = 2 if platform == "finger" else 1
    if platform not in ("finger", "gripper", "flexiv"):
        raise ValueError(platform)
    return [view for row in np.split(frame, rows, axis=0) for view in np.split(row, 2, axis=1)]


def e0_layout(endpoints):
    """Expand [B,2,3,...] endpoints to the frozen 27-image time-major E0 layout."""
    if endpoints.shape[1:3] != (2, 3):
        raise ValueError("Expected two endpoints with full, left, right images")
    return endpoints[:, [0, 0, 0, 0, 1, 1, 1, 1, 1]].reshape(
        len(endpoints), 27, *endpoints.shape[3:]
    )


def independent_gripper(source_id):
    """Exclude the 40 original model-selection captures by their stable basename."""
    return str(source_id).rsplit("/", 1)[-1] not in selection_sources()


@lru_cache(maxsize=1)
def selection_sources():
    import json

    from roboworld100.catalog import get_repo_root

    return frozenset(
        json.loads((get_repo_root() / "configs/eval/gripper_selection_sources.json").read_text())
    )
