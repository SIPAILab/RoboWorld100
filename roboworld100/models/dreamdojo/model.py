import random
from pathlib import Path

import numpy as np
import torch
from cosmos_predict2._src.imaginaire.utils.callback import Callback
from cosmos_predict2._src.predict2.action.models.action_conditioned_video2world_rectified_flow_model import (
    ActionVideo2WorldModelRectifiedFlow,
)


class DreamDojoModel(ActionVideo2WorldModelRectifiedFlow):
    def training_step(self, data_batch, iteration):
        # Native ActionConditionedConditioner forwards batch['action'] directly,
        # overriding ReMapkey's dtype; match the native network at this boundary.
        for key in ["action", "padding_mask", "t5_text_embeddings"]:
            data_batch[key] = data_batch[key].to(**self.tensor_kwargs)
        output, loss = super().training_step(data_batch, iteration)
        if data_batch["sample_weight"].numel() != 1:
            raise ValueError("Expected per-rank microbatch one")
        if not torch.isfinite(loss):
            raise FloatingPointError("Native RF loss is non-finite")
        output["unweighted_loss"] = loss.detach()
        return output, loss * data_batch["sample_weight"].reshape(())


class TrainingCallback(Callback):
    """Preserve the benchmark gradient clip and the per-rank checkpoint RNG."""

    def __init__(self, steps_per_epoch):
        super().__init__()
        self.steps_per_epoch = steps_per_epoch

    def on_before_optimizer_step(self, model_ddp, optimizer, scheduler, grad_scaler, iteration=0):
        model_ddp.clip_grad_norm_(0.1, error_if_nonfinite=True, foreach=True)

    def on_save_checkpoint_end(self, model, iteration=0):
        directory = (
            Path(self.config.job.path_local) / "checkpoints" / f"iter_{iteration:09d}" / "rng"
        )
        directory.mkdir(parents=True, exist_ok=True)
        rank = torch.distributed.get_rank()
        torch.save(
            dict(
                python=random.getstate(),
                numpy=np.random.get_state(),
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(),
                next_step=iteration,
                sampler_seed=20260920,
                steps_per_epoch=self.steps_per_epoch,
            ),
            directory / f"rank{rank}.pt",
        )
        torch.distributed.barrier()
