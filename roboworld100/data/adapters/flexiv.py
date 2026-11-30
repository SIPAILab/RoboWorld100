"""Each row's absolute target expressed in its measured TCP frame."""

import numpy as np

from ..contracts import flexiv_relative_tcp
from .base import PlatformDataAdapter


class FlexivAdapter(PlatformDataAdapter):
    platform, action_dim, fps = "flexiv", 16, 30

    # Native task-profile exclusions, indexed before split sampling.
    _excluded = {
        "cup_tea_add": ({55, 114, 153}, {51}),
        "plug_ethernet_into_dock": ({112}, set()),
        "stack_building_blocks": ({3}, set()),
        "stack_hanoi_disks": ({60, 75, 77, 84, 98, 148, 165}, {24}),
    }

    def eligible_pools(self, sources, pools):
        first = sources[0]
        tasks = first.record.get("tasks", [])
        slug = first.path.name.removeprefix("20260826_").removesuffix("_lerobot")
        severe, invalid_train = self._excluded.get(
            slug, self._excluded.get(next(iter(tasks), ""), (set(), set()))
        )
        indices = {src.episode_id: src.record["episode_index"] for src in sources}
        return {
            split: [
                key
                for key in ids
                if indices[key] not in (severe | invalid_train if split == "train" else severe)
            ]
            for split, ids in pools.items()
        }

    def actions(self, fields, config):
        if "action_is_valid" in fields and not np.all(np.asarray(fields["action_is_valid"]) > 0):
            raise ValueError("invalid Flexiv action row")
        return flexiv_relative_tcp(fields["state"], fields["command"])[:-1]

    def convert(self, source, config):
        from .readers import shard

        for episode in super().convert(source, config):
            episode.metadata["source_path"] = str(
                shard(source.path, "data", source.record, "data", "parquet").resolve()
            )
            episode.metadata["source_episode_index"] = int(source.record["episode_index"])
            yield episode
