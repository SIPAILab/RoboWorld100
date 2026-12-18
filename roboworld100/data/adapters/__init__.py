"""Platform registry and aliases in benchmark order."""

from .ego import EgoAdapter
from .mcap import FingerAdapter, GripperAdapter
from .platforms import (
    AlohaAdapter,
    AstribotAdapter,
    FlexivAdapter,
    SimulationAdapter,
    TianjiAdapter,
    UmiAdapter,
)

__all__ = ["ADAPTERS", "get_adapter", "list_adapters"]

ADAPTERS = {
    adapter.platform: adapter
    for adapter in (
        AlohaAdapter(),
        TianjiAdapter(),
        SimulationAdapter(),
        FlexivAdapter(),
        AstribotAdapter(),
        GripperAdapter(),
        FingerAdapter(),
        UmiAdapter(),
        EgoAdapter(),
    )
}
_ALIASES = {
    "arx_(sim.)": "simulation",
    "arx_simulator": "simulation",
    "simulator": "simulation",
    "astribot_t1": "astribot",
    "das_gripper": "gripper",
    "das_finger": "finger",
    "das_ego": "ego",
    "umi": "umi_single",
}


def get_adapter(platform):
    key = platform.strip().lower().replace(" ", "_").replace("-", "_")
    return ADAPTERS[_ALIASES.get(key, key)]


def list_adapters():
    return tuple(ADAPTERS)
