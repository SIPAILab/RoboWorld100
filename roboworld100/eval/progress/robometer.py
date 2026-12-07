"""Frozen Robometer-4B head inference on causal, full-canvas RGB prefixes."""

import numpy as np

from roboworld100.third_party import ensure_third_party_import

from .curve_metrics import endpoint_indices, prefix_indices, segmented_score


def extract_prefix_outputs(output, length, discrete=True):
    """Read the last actual time step. Discrete A-head values are always logits."""
    import torch

    logits = output.progress_logits["A"][0].detach().cpu().float()
    if discrete:
        if length == 1 and logits.ndim == 1:
            logits = logits.unsqueeze(0)
        if logits.ndim != 2 or logits.shape[1] < 2:
            raise ValueError("Expected frame by progress-bin logits")
        centers = torch.linspace(0, 1, logits.shape[-1], dtype=torch.float32)
        progress = (torch.softmax(logits, dim=-1) * centers).sum(-1)
    else:
        progress = logits.flatten()
    success = output.success_logits["A"][0].sigmoid().detach().cpu().float().flatten()
    for values in (progress, success):
        if (
            values.shape != (length,)
            or not torch.isfinite(values).all()
            or ((values < 0) | (values > 1)).any()
        ):
            raise ValueError("Invalid Robometer prefix output")
    return float(progress[-1]), float(success[-1])


class Robometer:
    def __init__(self, checkpoint, device="cuda"):
        ensure_third_party_import("robometer", "robometer")

        import torch
        from robometer.utils.save import load_model_from_hf
        from robometer.utils.setup_utils import setup_batch_collator

        self.device = torch.device(device)
        cfg, tok, processor, self.model = load_model_from_hf(
            model_path=str(checkpoint), device=self.device
        )
        self.model.eval().requires_grad_(False)
        self.collate = setup_batch_collator(processor, tok, cfg, is_eval=True)
        self.discrete = cfg.loss.progress_loss_type.lower() == "discrete"

    def __call__(self, frames, prompt, identity):
        import torch
        from robometer.data.dataset_types import ProgressSample, Trajectory
        from robometer.evals.eval_server import forward_model

        trajectory = Trajectory(
            frames=frames,
            frames_shape=tuple(frames.shape),
            task=prompt,
            id=identity,
            metadata={"subsequence_length": len(frames)},
            video_embeddings=None,
        )
        inputs = self.collate([ProgressSample(trajectory=trajectory, sample_type="progress")])[
            "progress_inputs"
        ]
        inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with (
            torch.inference_mode(),
            torch.autocast(
                self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
            ),
        ):
            output, _ = forward_model(self.model, inputs, sample_type="progress")
            return extract_prefix_outputs(output, len(frames), self.discrete)


def evaluate_progress(gt, pred, row, bounds, score_prefix):
    curves = []
    for lo, hi in bounds:
        points = endpoint_indices(hi - lo, row["fps"])
        curve = {
            "start": lo,
            "end": hi,
            "times": [i / row["fps"] for i in points],
            "frame_indices": points,
        }
        for key, video in (("gt", gt), ("pred", pred)):
            scores = [
                score_prefix(
                    video[np.asarray(prefix_indices(i)) + lo],
                    row["prompt"],
                    f"{row['source_id']}/{lo}/{key}/{i}",
                )
                for i in points
            ]
            curve[key], curve[key + "_success"] = map(list, zip(*scores))
        curves.append(curve)
    metrics = {}
    for field, suffix in (("progress", ""), ("success", "_success")):
        metrics[field + "_similarity_score"] = segmented_score(
            [(c["times"], c["gt" + suffix], c["pred" + suffix]) for c in curves]
        )
    return metrics, curves
