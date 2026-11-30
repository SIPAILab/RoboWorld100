from ._das import DasAdapter


class FingerAdapter(DasAdapter):
    platform = "finger"
    tolerance_ns = 40_000_000
    topics = {
        "cam1_image": "/robot0/sensor/camera1/compressed",
        "cam4_image": "/robot0/sensor/camera4/compressed",
        "finger1_image": "/robot1/sensor/camera0/compressed",
        "finger2_image": "/robot2/sensor/camera0/compressed",
        "left_pose": "/robot1/finger/eef_pose",
        "right_pose": "/robot2/finger/eef_pose",
        "left_gripper": "/robot1/sensor/magnetic_encoder",
        "right_gripper": "/robot2/sensor/magnetic_encoder",
    }
