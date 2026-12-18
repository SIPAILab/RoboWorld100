"""Train the selected Cosmos generator using its native FSDP trainer."""

import os
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

from .budget import training_plan
from .contracts import SEED, ego_exposure_plan, exposure_plan, validate_profile


def register_config(args, plan, profile):
    from cosmos_framework.utils.lazy_config import LazyCall as L
    from hydra.core.config_store import ConfigStore

    from ._recipe import recipe
    from .dataset import PreparedDeviceDataset, install_domains
    from .loss_weight import install_loss_weight

    config = recipe(args.model == "edge")
    config["job"].update(
        project="roboworld100", group=args.model, name=profile["platform"], wandb_mode="disabled"
    )
    model = config["model"]["config"]
    model["parallelism"].update(
        data_parallel_shard_degree=8,
        data_parallel_replicate_degree=1,
        context_parallel_shard_degree=1,
        cfg_parallel_shard_degree=1,
    )
    model["max_num_tokens_after_packing"] = -1
    model["rectified_flow_training_config"]["loss_scale"] = 10.0
    model["compile"]["enabled"] = False
    model["activation_checkpointing"]["mode"] = "full"
    model["tokenizer"].update(encode_exact_durations=[33], vae_path=str(args.vae))
    if args.model == "edge":
        model["vlm_config"]["tokenizer"]["tokenizer_type"] = str(args.edge_tokenizer)
    else:
        model["vlm_config"]["tokenizer"].update(
            pretrained_model_name=str(args.nano_tokenizer), config_variant="hf"
        )
    config["trainer"].update(
        max_iter=plan["max_iter"],
        grad_accum_iter=1,
        seed=SEED,
        run_validation=False,
        run_validation_on_start=False,
    )
    config["checkpoint"].update(
        load_path=str(args.base_checkpoint),
        save_iter=plan["steps_per_epoch"],
        load_training_state=False,
        dcp_async_mode_enabled=False,
    )
    config["scheduler"]["cycle_lengths"] = [plan["max_iter"]]
    loader = config["dataloader_train"]
    loader.update(dataset_name="roboworld100", max_samples_per_batch=1, max_sequence_length=None)
    loader["dataloader"].update(
        batch_size=1,
        num_workers=2,
        prefetch_factor=2,
        persistent_workers=True,
        in_order=True,
        sampler=None,
        shuffle=False,
    )
    loader["dataloader"]["datasets"] = {
        "prepared": {
            "ratio": 1,
            "dataset": L(PreparedDeviceDataset)(
                manifest_path=str(args.manifest),
                tokenizer_config="${model.config.vlm_config.tokenizer}",
                max_action_dim="${model.config.max_action_dim}",
                cfg_dropout_rate=0.1,
                world_size=8,
            ),
        }
    }
    config["dataloader_val"] = None
    install_domains()
    install_loss_weight()
    name = f"roboworld100_{args.model}"
    ConfigStore.instance().store(group="experiment", package="_global_", name=name, node=config)
    return config


def configure(args, settings, manifest, data):
    from ..base import ROOT

    assets = settings.get("assets", {})
    repo = Path(
        assets.get(
            "repo",
            os.getenv("COSMOS_REPO", ROOT.parent / "roboworld100-upstreams/cosmos-framework"),
        )
    ).resolve()
    model = args.model.removeprefix("cosmos3_")
    base = repo / "examples/checkpoints" / ("Cosmos3-Nano" if model == "nano" else "Cosmos3-Edge")
    native = SimpleNamespace(
        model=model,
        manifest=manifest,
        repo=repo,
        base_checkpoint=Path(assets.get("base_checkpoint", base)).resolve(),
        vae=Path(
            assets.get("vae", repo / "pretrained/tokenizers/video/wan2pt2/Wan2.2_VAE.pth")
        ).resolve(),
        nano_tokenizer=Path(
            assets.get("tokenizer", os.getenv("COSMOS_NANO_TOKENIZER_DIR", base))
        ).resolve(),
        edge_tokenizer=Path(
            assets.get("tokenizer", os.getenv("COSMOS_EDGE_TOKENIZER_DIR", base))
        ).resolve(),
    )
    sys.path.insert(0, str(repo))
    os.chdir(repo)  # Native architecture JSON paths are checkout-relative.
    os.environ["IMAGINAIRE_OUTPUT_ROOT"] = str(args.output_dir)
    tasks = data["tasks"]
    profile = validate_profile(tasks[0])
    if any(validate_profile(t) != profile for t in tasks):
        raise ValueError("Cosmos multi-task runs require a shared platform profile")
    epochs = settings.get("epochs", {})
    plan = training_plan(
        tasks,
        profile,
        ego_exposure_plan if args.platform == "ego" else exposure_plan,
        epochs=data.get("training_epochs", epochs.get(args.platform, epochs.get("default"))),
    )
    register_config(native, plan, profile)
    from tempfile import NamedTemporaryFile

    toml = args.output_dir / "experiment.toml"
    with NamedTemporaryFile("w", dir=toml.parent, delete=False) as f:
        f.write(
            f'[job]\ntask="vfm"\nexperiment="roboworld100_{model}"\nproject="roboworld100"\ngroup="{model}"\nname="{args.platform}"\nwandb_mode="disabled"\n'
        )
    os.replace(f.name, toml)
    return toml, plan


def run(args, settings, manifest, data):
    if int(os.environ.get("WORLD_SIZE", "0")) != 8:
        raise ValueError("Cosmos training requires eight ranks")
    toml, plan = configure(args, settings, manifest, data)
    os.environ["COSMOS_CHECKPOINT_MODEL_ONLY"] = "1"
    sys.argv = ["cosmos_framework.scripts.train", "--sft-toml", str(toml)]
    runpy.run_module("cosmos_framework.scripts.train", run_name="__main__")
