from types import SimpleNamespace

import numpy as np
import pytest

from roboworld100.eval.progress.curve_metrics import (
    curve_mae,
    endpoint_indices,
    prefix_indices,
    segmented_score,
)
from roboworld100.eval.progress.robometer import evaluate_progress, extract_prefix_outputs


def test_causal_grid_and_unequal_final_interval():
    assert endpoint_indices(54, 10) == [0, 20, 40, 53]
    for i in range(54):
        assert prefix_indices(i) == np.rint(np.linspace(0, i, min(8, i + 1))).astype(int).tolist()
    assert 100 * (1 - curve_mae([0, 2, 4, 5], [0] * 4, [0, 0, 0, 1])) == 90


def test_segment_weight_and_prompt_full_canvas():
    gt = np.zeros((8, 7, 11, 3), np.uint8)
    pred = gt.copy()
    pred[2:] = 255

    def score(frames, prompt, identity):
        assert frames.shape[1:] == (7, 11, 3) and prompt == "Open the drawer."
        return float(frames[-1, 0, 0, 0] / 255), 0.5

    row = dict(fps=1, source_id="capture", prompt="Open the drawer.")
    result, curves = evaluate_progress(gt, pred, row, [(0, 2), (2, 8)], score)
    assert result["progress_similarity_score"] == pytest.approx(100 / 6)
    assert result["success_similarity_score"] == 100
    assert curves[1]["times"] == [0, 2, 4, 5]
    assert segmented_score([([0], [1], [0]), ([0, 1], [1, 1], [1, 1])]) == 100


def test_raw_logits_summing_to_one_get_softmax_and_last_endpoint():
    import torch

    logits = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    output = SimpleNamespace(
        progress_logits={"A": logits}, success_logits={"A": torch.tensor([[-2.0, 0.0]])}
    )
    p, s = extract_prefix_outputs(output, 2)
    assert p == pytest.approx(np.e / (1 + np.e)) and s == 0.5
    output.progress_logits["A"] = torch.tensor([[0.125, 0.625]])
    assert extract_prefix_outputs(output, 2, discrete=False) == (0.625, 0.5)
