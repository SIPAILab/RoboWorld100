"""Next measured six joints and one gripper per arm."""

from .base import NextStateAdapter


class AlohaAdapter(NextStateAdapter):
    platform, action_dim, fps = "aloha", 14, 30
