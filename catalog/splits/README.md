# Episode splits

Each task–platform entry in the catalog has a budget of 125 distinct source episodes. Assign 100 episodes to `train`, 20 to `eval` for standard prediction, and five to `long_rollout` for extended trajectories. Compare models on identical held-out episode IDs for every task they share. The catalog records these budgets. This directory specifies how to publish actual assignments.

Freeze the assignment at the source-episode level before extracting frames or windows. All views, overlapping clips, reconstructed segments, augmentations and alternate exports of one episode inherit its split. Use stable, dataset-qualified source IDs so the same recording cannot re-enter under a different local filename or task label. Across manifests, a source episode may belong to only one split. Use training episodes for fitting weights and normalization statistics. Keep both held-out splits out of training and model selection.

## Manifest format

Use one JSON object per task–platform entry. The `task_id` is the catalog's three-character string, and `platform` must match its canonical platform. Each split contains source-episode identifiers as strings. In addition to the schema checks, enforce pairwise disjointness of the arrays and check the source identities across manifests.

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "object",
  "additionalProperties": false,
  "required": ["task_id", "platform", "train", "eval", "long_rollout"],
  "properties": {
    "task_id": {"type": "string", "pattern": "^(00[1-9]|0[1-9][0-9]|10[0-4])$"},
    "platform": {"enum": ["ALOHA", "Tianji", "Simulation", "Flexiv", "Astribot", "Gripper", "Finger", "UMI Single", "Ego"]},
    "train": {"$ref": "#/$defs/episodes", "minItems": 100, "maxItems": 100},
    "eval": {"$ref": "#/$defs/episodes", "minItems": 20, "maxItems": 20},
    "long_rollout": {"$ref": "#/$defs/episodes", "minItems": 5, "maxItems": 5}
  },
  "$defs": {
    "episodes": {"type": "array", "uniqueItems": true, "items": {"type": "string", "minLength": 1}}
  }
}
```
