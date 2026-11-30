"""Next measured full-body state with left-eye and wrist views."""

from .base import NextStateAdapter


class AstribotAdapter(NextStateAdapter):
    platform, action_dim, fps = "astribot", 25, 30
