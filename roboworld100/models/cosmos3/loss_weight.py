"""Process-local scalar loss weighting; valid only for one sample per rank."""

from __future__ import annotations

import functools


def weighted_training_step(original):
    @functools.wraps(original)
    def run(self, data_batch, iteration):
        import torch

        batch = dict(data_batch)
        value = batch.pop("sample_loss_weight")
        while isinstance(value, (list, tuple)):
            if len(value) != 1:
                raise ValueError("exact-tail weighting requires microbatch1")
            value = value[0]
        if not isinstance(value, torch.Tensor) or value.numel() != 1:
            raise ValueError("expected one scalar sample_loss_weight")
        if not torch.isfinite(value).all() or (value < 0).any():
            raise ValueError("invalid sample_loss_weight")
        # Every rank runs the same forward/backward graph, including padded ranks.
        output, loss = original(self, batch, iteration)
        weight = value.reshape(()).to(device=loss.device, dtype=loss.dtype)
        weighted = loss * weight
        output["sample_loss_weight"] = weight.detach()
        output["weighted_training_loss"] = weighted.detach()
        return output, weighted

    run._paper_exact_tail = True
    return run


def install_loss_weight():
    from cosmos_framework.model.vfm.omni_mot_model import OmniMoTModel

    if not getattr(OmniMoTModel.training_step, "_paper_exact_tail", False):
        OmniMoTModel.training_step = weighted_training_step(OmniMoTModel.training_step)
