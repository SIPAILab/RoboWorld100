import numpy as np
import pytest

from roboworld100.data.contracts import (
    compose_mosaic,
    ego_action_57d,
    flexiv_relative_tcp,
    relative_pose_9d,
    tianji_action_16d,
    validate_episode,
)
from roboworld100.data.ego_reconstruction.geometry import axis_angle_to_matrix


def solid(height, width, value):
    return np.full((height, width, 3), value, np.uint8)


@pytest.mark.parametrize("platform", ["aloha", "astribot"])
def test_three_view_layout(platform):
    front = solid(360, 640, 11)
    front[:4] = np.arange(4)[:, None, None]
    image = compose_mosaic(platform, front, solid(180, 320, 22), solid(180, 320, 33))
    assert image.shape == (544, 640, 3)
    np.testing.assert_array_equal(image[:4, 0, 0], [2, 1, 0, 1])
    np.testing.assert_array_equal(image[362, [319, 320], 0], [22, 33])


def test_other_mosaics():
    tile = solid(180, 320, 0)
    views = [tile + i for i in range(4)]
    views[3][-13:, :, 0] = np.arange(13)[:, None]
    image = compose_mosaic("tianji", *views)
    assert image.shape == (352, 640, 3)
    np.testing.assert_array_equal(image[[2, 2, 182, 182], [0, 320, 0, 320], 0], [0, 1, 2, 3])
    assert image[349, -1, 0] == 0
    assert image[350, -1, 0] == image[348, -1, 0]
    wrist = solid(1296, 1600, 8)
    wrist[:8] = wrist[-8:] = 255
    flexiv = compose_mosaic("flexiv", wrist, wrist + 1)
    assert flexiv.shape == (256, 640, 3)
    assert (flexiv[:, :320] == 8).all() and (flexiv[:, 320:] == 9).all()
    sim = compose_mosaic("simulation", *[v + 1 for v in views[:3]])
    assert sim.shape == (544, 640, 3)
    np.testing.assert_array_equal(sim[[2, 2, 362, 362], [79, 80, 40, 360], 0], [0, 1, 2, 3])
    assert not sim[-2:].any()


def transform(rotvec, pos):
    out = np.eye(4)
    out[:3, :3] = axis_angle_to_matrix(rotvec)
    out[:3, 3] = pos
    return out


def test_relative_pose_start_frame_and_columns():
    a = transform([0, 0, np.pi / 2], [1, 2, 3])
    delta = transform([0.2, -0.4, 0.6], [1, 0, 2])
    b = a @ delta
    g = transform([0.7, 0.4, -0.3], [-5, 7, 1])
    x = relative_pose_9d(a, b)
    np.testing.assert_allclose(x, relative_pose_9d(g @ a, g @ b), atol=1e-12)
    np.testing.assert_allclose(x, np.r_[delta[:3, 3], delta[:3, 0], delta[:3, 1]], atol=1e-12)
    np.testing.assert_allclose(x[3:].reshape(2, 3) @ x[3:].reshape(2, 3).T, np.eye(2), atol=1e-12)


def test_flexiv_distinct_tcp_and_absolute_targets():
    state = np.zeros(30)
    state[16:23] = [1, 2, 0, 2**-0.5, 0, 0, 2**-0.5]
    state[23:30] = [-1, 0, 1, 1, 0, 0, 0]
    action = [1, 4, 0, -1, 0, 0, 0, 0.25, -1, 3, 1, 0, 0, 1, 0, 0.75]
    expected = [2, 0, 0, 2**-0.5, 0, 0, -(2**-0.5), 0.25, 0, 3, 0, 0, 0, 1, 0, 0.75]
    np.testing.assert_allclose(flexiv_relative_tcp(state, action), expected, atol=1e-12)


def test_tianji_exact_order():
    rows = np.arange(90).reshape(3, 30)
    np.testing.assert_array_equal(
        tianji_action_16d(rows), rows[:, [*range(7), 28, *range(7, 14), 29]]
    )


def test_ego_equations_endpoint_wrist_coordinates():
    cameras = np.stack([np.eye(4), transform([0, 0, 0.4], [0.3, 0.2, 0])])
    roots = np.array([[[1, 0, 0], [0, 2, 0]], [[1, 3, 0], [4, 2, 0]]], float)
    rotations = axis_angle_to_matrix(
        np.array([[[0, 0, 0.2], [0, 0, -0.4]], [[0, 0.6, 0], [0.3, 0, 0]]])
    )
    local = np.arange(2 * 21 * 3).reshape(2, 21, 3) / 100
    joints = local[None] @ rotations.swapaxes(-1, -2) + roots[:, :, None, :]
    actions = ego_action_57d(
        timestamp_ns=np.array([0, 66_666_667]),
        transform_world_ego=cameras,
        synchronized_vio=[True, True],
        hand_valid=np.ones((2, 2), bool),
        hand_root_position_world=roots,
        hand_root_rotation_world=rotations,
        hand_joints_world=joints,
    )
    expected = [cameras[1, :3, 3], cameras[1, :3, 0], cameras[1, :3, 1]]
    for side in (1, 0):
        r0, r1 = rotations[:, side]
        rot = r0.T @ r1
        expected.extend(
            [
                r0.T @ (roots[1, side] - roots[0, side]),
                rot[:, 0],
                rot[:, 1],
                local[side, [4, 8, 12, 16, 20]].ravel(),
            ]
        )
    np.testing.assert_allclose(actions, [np.concatenate(expected)], atol=1e-6)


@pytest.mark.parametrize(
    "actions,times", [([[1], [2]], [0, 1]), ([[1]], [1, 1]), ([[np.nan]], [0, 1])]
)
def test_invalid_transition_contract(actions, times):
    with pytest.raises(ValueError):
        validate_episode(np.zeros((2, 1, 1, 3), np.uint8), actions, times, 1)


def test_model_canvas_preserves_acquisition_mosaic_and_reflects_bottom_right():
    from roboworld100.data.contracts import model_canvas

    for platform, h, w, final_h in [
        ("finger", 520, 640, 528),
        ("ego", 520, 640, 528),
        ("gripper", 256, 630, 256),
    ]:
        video = np.arange(h * w * 3, dtype=np.uint8).reshape(1, h, w, 3)
        result = model_canvas(platform, video)
        assert result.shape == (1, final_h, 640, 3)
        np.testing.assert_array_equal(result[:, :h, :w], video)
        if w < 640:
            np.testing.assert_array_equal(result[:, :, w], video[:, :, w - 2])
        if h < final_h:
            np.testing.assert_array_equal(result[:, h], video[:, h - 2])


def test_flexiv_480x640_letterbox_and_shape_validation():
    left = solid(480, 640, 42)
    right = solid(480, 640, 84)
    mosaic = compose_mosaic("flexiv", left, right)
    assert mosaic.shape == (256, 640, 3)
    assert not mosaic[:8].any() and not mosaic[-8:].any()
    assert (mosaic[8:248, :320] == 42).all() and (mosaic[8:248, 320:] == 84).all()
    with pytest.raises(ValueError, match="1296x1600 or 480x640"):
        compose_mosaic("flexiv", solid(1296, 1600, 1), solid(480, 640, 1))
    with pytest.raises(ValueError, match="1296x1600 or 480x640"):
        compose_mosaic("flexiv", solid(360, 640, 1), solid(360, 640, 1))
