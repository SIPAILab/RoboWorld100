# World-model adapters

Run the setup script with an external destination, then provide the model weights separately. Each model uses its native dependencies. Set ROBOWORLD100_THIRD_PARTY_ROOT to the checkout parent when using a custom destination.

    scripts/setup_third_party.sh --component cosmos-framework --dest "$ROBOWORLD100_THIRD_PARTY_ROOT"
    python scripts/train_world_model.py --model cosmos3_nano --platform finger --data-root prepared/finger --output-dir runs/nano
    python scripts/rollout_world_model.py --model cosmos3_nano --platform finger --checkpoint "$CHECKPOINT" --split evaluation --data-root prepared/finger --output-dir pairs/nano

Training launches eight local ranks. A torchrun environment can supply the ranks directly. Rollout uses one GPU. Add --dry-run to inspect the recipe without loading a checkpoint. Native setup and execution require the dependencies of the selected upstream checkout.

## Inputs

Pass a native multi-task manifest, a directory containing manifest.json, or a directory of Phase 1 task exports. For Phase 1, name each task directory with its catalog ID or provide a YAML prompts mapping from directory name to instruction. Each task export contains episodes.json and training-derived normalization_stats.json. Keep the training manifest and its episode files available during rollout. A new output directory for each split keeps prediction receipts together.

Flexiv control rendering verifies relative actions against the original parquet episode. Older Phase 1 exports can supply source_path and source_episode_index in a YAML episode_metadata mapping keyed by task directory and then episode directory. Finger requires its recorded per-episode cameras.

## Assets

Supply --config with the selected model YAML or a YAML mapping of the following overrides under assets. Relative paths resolve from the invocation directory.

| Model | Keys under assets | Checkpoint passed to rollout |
| --- | --- | --- |
| Cosmos3 | repo, tokenizer, vae, base_checkpoint | Model-only DCP directory containing .metadata |
| DreamDojo | repo, root, embeddings | Epoch checkpoint containing the model DCP subdirectory |
| GigaWorld-1 | repo, model, scene | Final checkpoint directory or weights file in its training package |

Cosmos3 expects the native DCP base, Wan2.2 VAE, and either the Qwen tokenizer directory for Nano or the native Edge tokenizer snapshot. DreamDojo's asset root contains Wan2.1/Wan2.1_VAE.pth and DreamDojo/2B_pretrain/iter_000140000. Prepare its native Reason1 embeddings once per prompt set using the external DreamDojo environment:

    torchrun --standalone --nproc-per-node=1 --module roboworld100.models.dreamdojo.prepare_text --manifest prepared/manifest.json --reason-checkpoint "$REASON_CHECKPOINT" --output "$EMBEDDINGS"

GigaWorld-1 model and scene point to the Stage-1 Nano Diffusers base and the published scene LoRA/partial-weight directories, respectively. Its final training package includes the control statistics and manifest digest needed for generation. The lossless raw.npz pairs (named per source for GigaWorld) contain RGB uint8 gt and pred arrays on the same frame timeline.
