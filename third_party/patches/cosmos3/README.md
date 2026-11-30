# Cosmos3 compatibility

The base is commit `300faa14daab3910be9d303c31708a0a1d6e4371`. Apply `runtime.patch` at the checkout root and `vfm.patch` with Git's directory prefix set to the framework's data package. The setup script applies both.

Review of the 22-file overlay retained the Edge model and native processor, local snapshot dispatch, DCP conversion and model-only saves, exact canvas sizes, normalization and sampler/sample-weight propagation. Domain assignments and the additional benchmark canvas sizes come from the working training sources. The release supplies the multi-task dataset, action specifications and experiment recipe. Single-task experiments, legacy dataset readers and registrations, checkpoint pruning, iteration timing and machine-specific cache discovery are omitted.

## Overlay review

| Files reviewed in the base-to-HEAD diff | Release disposition |
| --- | --- |
| DCP checkpointer | Model-only saves. Epoch cadence uses the native save interval. |
| Config registry and VLM defaults | The adapter registers its experiment and supplies the tokenizer snapshot explicitly. |
| Four single-platform experiment configs | The shared recipe supplies the selected tier, task profile and optimizer. |
| Edge model config | Kept the native architecture with a portable tokenizer setting. |
| Action normalization | Kept the small-denominator behavior for constant training coordinates. |
| Dataset registry, DROID reader, DAS and UMI readers | The prepared dataset and native action specifications live in the adapter. |
| Action transforms and their test | Kept exact canvas handling. The release tests cover the benchmark geometries. |
| Joint dataloader | Kept epoch sampler installation and sharding support. |
| Three processor files | Kept Edge snapshot detection, processor construction and the expected pixel order. |
| DCP converter | The release exposes vision-only conversion through --vision-only. Existing conversion defaults are preserved. |
| Trainer and checkpoint lookup | Omitted timing synchronization and machine-specific lookup behavior. |
