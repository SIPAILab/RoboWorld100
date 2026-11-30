from .aloha import AlohaAdapter
from .astribot import AstribotAdapter
from .das_finger import FingerAdapter
from .das_gripper import GripperAdapter
from .ego import EgoAdapter
from .flexiv import FlexivAdapter
from .simulation import SimulationAdapter
from .tianji import TianjiAdapter
from .umi_single import UmiAdapter

_ADAPTERS = {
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
    "simulator": "simulation",
    "astribot_t1": "astribot",
    "das_gripper": "gripper",
    "das_finger": "finger",
    "das_ego": "ego",
    "umi": "umi_single",
}


def get_adapter(platform):
    key = platform.strip().lower().replace(" ", "_").replace("-", "_")
    return _ADAPTERS[_ALIASES.get(key, key)]


def list_adapters():
    return tuple(_ADAPTERS)
