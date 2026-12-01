"""Episode-local detector; thresholds are task-specific calibration inputs."""

import math
from dataclasses import asdict, dataclass


@dataclass
class ConsecutiveDetector:
    threshold: float = 0.92578125
    required: int = 2
    minimum_raw_step: int = 25
    streak: int = 0
    last_raw: int = 0
    last_probability: float = 0.0
    fired: bool = False

    def __post_init__(self):
        if not math.isfinite(self.threshold) or not 0 <= self.threshold <= 1:
            raise ValueError("invalid threshold")
        if type(self.required) is not int or self.required < 1 or self.minimum_raw_step < 0:
            raise ValueError("invalid detector window")

    def update(self, probability, raw):
        probability = float(probability)
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("invalid probability")
        if type(raw) is not int or raw != self.last_raw + 5:
            raise ValueError("expected a new execute-five chunk")
        self.last_raw, self.last_probability = raw, probability
        self.streak = (
            self.streak + 1 if raw >= self.minimum_raw_step and probability > self.threshold else 0
        )
        detected = self.streak >= self.required
        self.fired = self.fired or detected
        return detected

    def state_dict(self):
        return asdict(self)

    @classmethod
    def from_state(cls, state):
        obj = cls(**state)
        if obj.last_raw < 0 or obj.last_raw % 5 or not 0 <= obj.streak <= obj.last_raw // 5:
            raise ValueError("invalid detector snapshot")
        return obj
