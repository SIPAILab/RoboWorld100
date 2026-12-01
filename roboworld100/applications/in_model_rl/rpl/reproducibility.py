from pathlib import Path

from omegaconf import DictConfig, OmegaConf


def load_experiment_config(path: Path, _parents=()) -> DictConfig:
    """Load one explicit YAML recipe with an optional relative ``extends``."""
    path = path.expanduser().resolve()
    if path in _parents:
        raise ValueError(f"Configuration inheritance cycle at {path}")
    child = OmegaConf.load(path)
    parent_ref = OmegaConf.select(child, "extends", default=None)
    if parent_ref is None:
        return child
    del child["extends"]
    parent = load_experiment_config(path.parent / str(parent_ref), (*_parents, path))
    return OmegaConf.merge(parent, child)
