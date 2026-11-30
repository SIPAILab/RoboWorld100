import json
from urllib.parse import urlsplit

import numpy as np
import pytest

from roboworld100.data.contracts import ego_action_57d
from roboworld100.data.ego_reconstruction.assets import ASSET_MANIFEST
from roboworld100.data.ego_reconstruction.geometry import DoubleSphereCamera, build_virtual_crop
from roboworld100.data.ego_reconstruction.optimization import fit_world_hand_pose_from_crops
from roboworld100.data.ego_reconstruction.sync import synchronize_topics
from roboworld100.data.ego_reconstruction.tracking import BBoxSource, clean_bbox_sequence


def camera():
    return DoubleSphereCamera(300, 310, 320, 240, 0.35, 0.52, 640, 480)


def test_reconstruction_asset_sources():
    assets = json.loads(ASSET_MANIFEST.read_text())["assets"]
    assert {"detector", "hggt", "mano-right"} <= {asset["name"] for asset in assets}
    for asset in assets:
        source = asset["source"]
        assert source.startswith("https://") and urlsplit(source).hostname, asset["name"]
        if asset["name"] == "detector":
            assert source == (
                "https://huggingface.co/spaces/rolpotamias/WiLoR/"
                "resolve/main/pretrained_models/detector.pt"
            )


def test_double_sphere_and_virtual_crop():
    cam = camera()
    xyz = np.array([[0.1, -0.2, 0.8], [0, 0, 1], [-0.3, 0.3, 0.9]])
    uv, valid = cam.project(xyz)
    rays, ok = cam.unproject(uv)
    assert valid.all() and ok.all()
    np.testing.assert_allclose(rays, xyz / np.linalg.norm(xyz, axis=1, keepdims=True), atol=1e-10)
    box = [180, 140, 410, 330]
    crop = build_virtual_crop(cam, box)
    assert crop.image_size == 518 and crop.padding == 1.2
    pts = np.array([[180, 140], [410, 140], [410, 330], [180, 330], [295, 235]])
    projected, ok = crop.raw_pixels_to_crop(pts)
    assert ok.all()
    np.testing.assert_allclose(projected[-1], [258.5, 258.5], atol=1e-9)
    np.testing.assert_allclose(np.max(abs(projected - 258.5)), 258.5 / 1.2)
    recovered, ok = crop.crop_pixels_to_raw(projected)
    assert ok.all()
    np.testing.assert_allclose(recovered, pts, atol=1e-8)


def test_six_camera_one_millisecond_matching():
    anchor = np.array([0, 66_000_000, 132_000_000])
    topics = {str(i): anchor + i * 200_000 for i in range(6)}
    topics["2"][1] += 600_001
    result = synchronize_topics(anchor, topics)
    for cam, indices in result.items():
        np.testing.assert_array_equal(indices, [0, -1, 2] if cam == "2" else [0, 1, 2])


def test_short_detection_gaps_only():
    box = np.array([10, 10, 30, 30])
    boxes, tags = clean_bbox_sequence([box, None, None, box + 3, None, None, None, box])
    np.testing.assert_allclose(boxes[1], box + 1)
    np.testing.assert_allclose(boxes[2], box + 2)
    assert tags[1:3] == [BBoxSource.REPAIRED] * 2
    assert boxes[4:7] == [None] * 3


def test_multiview_rigid_fit_outlier_rejection_and_actions():
    rng = np.random.default_rng(12)
    local = rng.normal(size=(21, 3)) * 0.03
    local -= local[0].copy()
    cam = camera()
    crops = [build_virtual_crop(cam, [140, 60, 500, 420]) for _ in range(4)]
    extrinsics = np.tile(np.eye(4), (4, 1, 1))
    extrinsics[:, 0, 3] = [-0.15, -0.05, 0.05, 0.15]
    results = []
    for t in range(2):
        world = local + [0.025 * t, 0, 1]
        pixels = []
        for transform, crop in zip(extrinsics, crops):
            uv, _ = cam.project(world - transform[:3, 3])
            pixels.append(crop.raw_pixels_to_crop(uv)[0])
        pixels = np.stack(pixels)
        pixels[-1] += [50, -35]
        result = fit_world_hand_pose_from_crops(pixels, crops, extrinsics, local)
        assert result.success
        np.testing.assert_array_equal(result.inlier_views, [True, True, True, False])
        assert result.view_residuals[-1] > 20
        np.testing.assert_allclose(result.joints_world, world, atol=1e-8)
        results.append(result)
    mask = np.zeros((4, 21), bool)
    mask[0] = True
    assert not fit_world_hand_pose_from_crops(
        pixels, crops, extrinsics, local, pixel_valid=mask
    ).success

    def both(field):
        return np.repeat(np.stack([getattr(r, field) for r in results])[:, None], 2, axis=1)

    a = ego_action_57d(
        timestamp_ns=np.array([0, 66_666_667]),
        transform_world_ego=np.tile(np.eye(4), (2, 1, 1)),
        synchronized_vio=[True, True],
        hand_valid=np.ones((2, 2), bool),
        hand_root_position_world=both("translation_world_hand"),
        hand_root_rotation_world=both("rotation_world_hand"),
        hand_joints_world=both("joints_world"),
    )
    assert a.shape == (1, 57)
    for start in (9, 33):
        np.testing.assert_allclose(a[0, start : start + 3], [0.025, 0, 0], atol=1e-7)
        np.testing.assert_allclose(
            a[0, start + 9 : start + 24], local[[4, 8, 12, 16, 20]].ravel(), atol=1e-7
        )


def test_external_hggt_checkout_and_required_checkpoint_components(monkeypatch):
    import sys
    import tempfile
    from pathlib import Path
    from types import SimpleNamespace

    from roboworld100.data.ego_reconstruction.models import HGGTPredictor

    # An importable stand-in exercises the external checkout layout on CPU.
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        package = root / "hggt" / "hggt" / "models"
        package.mkdir(parents=True)
        (package.parent / "__init__.py").touch()
        (package / "__init__.py").touch()
        (package / "hggt.py").write_text(
            "from types import SimpleNamespace\n"
            "class HGGT:\n"
            "    def __init__(self, **kwargs): self.options = kwargs\n"
            "    def load_state_dict(self, state, strict): return SimpleNamespace(missing_keys=[])\n"
            "    def eval(self): return self\n"
            "    def to(self, device): return self\n"
        )
        checkpoint = root / "checkpoint"
        checkpoint.touch()
        state = {prefix + ".weight": 1 for prefix in ("aggregator", "camera_head", "mano_head")}
        monkeypatch.setenv("ROBOWORLD100_THIRD_PARTY_ROOT", str(root))
        monkeypatch.setitem(
            sys.modules, "torch", SimpleNamespace(load=lambda *args, **kwargs: state)
        )
        monkeypatch.setattr(sys, "path", sys.path.copy())
        for key in ("hggt", "hggt.models", "hggt.models.hggt"):
            monkeypatch.delitem(sys.modules, key, raising=False)
        try:
            model = HGGTPredictor.from_checkpoint(checkpoint, device="cpu")
            assert model.model.options["img_size"] == 518
            del state["mano_head.weight"]
            with pytest.raises(ValueError, match="mano_head"):
                HGGTPredictor.from_checkpoint(checkpoint, device="cpu")
        finally:
            for key in ("hggt.models.hggt", "hggt.models", "hggt"):
                sys.modules.pop(key, None)
