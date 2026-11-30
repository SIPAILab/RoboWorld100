"""Portable, fixed Astribot FK for offline dataset labels. Requires numpy/scipy.

Input order: chassis x,y,yaw; torso 4 rad; left 7 rad; left opening mm;
right 7 rad; right opening mm; head 2 rad. No visual or learned input.
The model reproduces the reference recording convention, not physical metrology.
"""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


class AstribotFK:
    def __init__(self, model_path=None):
        path = Path(model_path) if model_path else Path(__file__).with_name("fk_model.json")
        self.model = json.loads(path.read_text())
        self.chains = {
            side: [
                (np.asarray(j["origin"], dtype=np.float64), j["state_index"], np.asarray(j["axis"]))
                for j in self.model["chains"][side]
            ]
            for side in ["left", "right"]
        }

    def forward(self, state):
        q = np.asarray(state, dtype=np.float64)
        if q.ndim != 2 or q.shape[1] != 25 or not np.isfinite(q).all():
            raise ValueError("state must be finite [N,25]")
        n = len(q)
        base = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
        c = np.cos(q[:, 2])
        s = np.sin(q[:, 2])
        base[:, 0, 0] = c
        base[:, 0, 1] = -s
        base[:, 1, 0] = s
        base[:, 1, 1] = c
        base[:, :2, 3] = q[:, :2]
        poses = []
        for side in ["left", "right"]:
            out = base.copy()
            for origin, index, axis in self.chains[side]:
                out = out @ origin
                if index is not None:
                    # Rodrigues formula, independent of the fitting implementation.
                    x, y, z = axis
                    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
                    a = q[:, index]
                    rot = (
                        np.eye(3)
                        + np.sin(a)[:, None, None] * k
                        + (1 - np.cos(a))[:, None, None] * (k @ k)
                    )
                    out[:, :3, :3] = out[:, :3, :3] @ rot
            poses.append(out)
        return np.stack(poses, axis=1)

    def fields(self, state, gap=16):
        q = np.asarray(state, dtype=np.float64)
        t = self.forward(q)
        n = len(q)
        if not isinstance(gap, int) or gap < 1 or gap >= n:
            raise ValueError("gap must be an integer in [1,N)")
        pose = np.concatenate(
            [
                t[:, :, :3, 3],
                Rotation.from_matrix(t[:, :, :3, :3].reshape(-1, 3, 3)).as_quat().reshape(n, 2, 4),
            ],
            axis=-1,
        )
        grip = q[:, [14, 22]] / 1000.0
        r0 = t[:-gap, :, :3, :3]
        r1 = t[gap:, :, :3, :3]
        rt = np.swapaxes(r0, -1, -2)
        dr = rt @ r1
        dp = (rt @ (t[gap:, :, :3, 3] - t[:-gap, :, :3, 3])[..., None])[..., 0]
        end = (
            np.concatenate([dp, dr[:, :, :, 0], dr[:, :, :, 1], grip[gap:, :, None]], axis=-1)
            .reshape(-1, 20)
            .astype(np.float32)
        )
        cols = list(range(2, 14)) + list(range(15, 22))
        delta = (np.diff(q[:, cols], axis=0) + np.pi) % (2 * np.pi) - np.pi
        cut = np.zeros(n, bool)
        cut[1:] = (np.abs(delta) > 0.5).any(1) | (
            np.linalg.norm(np.diff(q[:, :2], axis=0), axis=1) > 0.1
        )
        cs = np.cumsum(cut.astype(int))
        wv = (cs[gap:] - cs[:-gap]) == 0
        end[~wv] = np.nan
        bounds = self.model["validated_joint_range"]
        lo = np.asarray(bounds["min"])
        hi = np.asarray(bounds["max"])
        outside = np.maximum(lo - q, 0) + np.maximum(q - hi, 0)
        range_flag = (outside[:, cols] > 0.05).any(1) | (outside[:, :2] > 0.005).any(1)
        return dict(
            pose_fk_row=pose,
            gripper_from_state_opening_m=grip,
            endpoint20_fk_row=end,
            window_start=np.arange(n - gap),
            window_end=np.arange(gap, n),
            window_numeric_valid=wv,
            cut_before=cut,
            outside_reference_joint_range=range_flag,
            gripper_negative=grip < 0,
        )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("state_npy", type=Path)
    p.add_argument("output_npz", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--gap", type=int, default=16)
    a = p.parse_args()
    fields = AstribotFK(a.model).fields(np.load(a.state_npy, allow_pickle=False), a.gap)
    with a.output_npz.open("xb") as f:
        np.savez_compressed(f, **fields)
