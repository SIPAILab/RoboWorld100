"""Current recorded bimanual command at 10 Hz."""

from ..contracts import tianji_action_16d
from .base import PlatformDataAdapter


class TianjiAdapter(PlatformDataAdapter):
    platform, action_dim, fps = "tianji", 16, 10

    def actions(self, fields, config):
        return tianji_action_16d(fields["command"])[:-1]
