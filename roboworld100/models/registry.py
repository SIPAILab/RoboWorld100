"""Names accepted by both command-line entry points."""

from .base import ModelAdapter

_MODELS = {
    name: ModelAdapter(name, package)
    for name, package in (
        ("cosmos3_nano", "cosmos3"),
        ("cosmos3_edge", "cosmos3"),
        ("dreamdojo_2b", "dreamdojo"),
        ("gigaworld_1", "gigaworld"),
    )
}


def list_models():
    return tuple(_MODELS)


def get_model_adapter(name):
    return _MODELS[name]
