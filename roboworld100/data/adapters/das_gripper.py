from ._das import DasAdapter


class GripperAdapter(DasAdapter):
    platform = "gripper"
    topics = {
        "left_image": "/robot0/sensor/camera0/compressed",
        "right_image": "/robot1/sensor/camera0/compressed",
        "left_pose": "/robot0/vio/eef_pose",
        "right_pose": "/robot1/vio/eef_pose",
        "left_gripper": "/robot0/sensor/magnetic_encoder",
        "right_gripper": "/robot1/sensor/magnetic_encoder",
    }
