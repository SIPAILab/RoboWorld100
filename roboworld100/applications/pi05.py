"""Shared lazy imports for the LeRobot Pi0.5 runtime."""


def load_pi05_api():
    try:
        from lerobot.policies.factory import make_pre_post_processors
    except ImportError:
        from lerobot.policies import make_pre_post_processors
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    return PI05Config, PI05Policy, make_pre_post_processors
