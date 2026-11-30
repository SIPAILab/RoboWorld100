"""Train one deterministic regression head on capture-level training features."""

from pathlib import Path

from .dataset import EndpointDataset
from .infer import FeatureEncoder, architecture
from .model import build_model


def train(platform, data_root, output_dir, *, steps=None, seed=42):
    import torch
    from torch.utils.data import DataLoader

    torch.manual_seed(seed)
    encoder = None

    def encode(frames):
        from ...runner import asset, configuration

        nonlocal encoder
        if encoder is None:
            options = configuration()["idm"]
            settings = {"encoder": asset(options["encoder"])}
            if platform == "ego":
                detector = options["platforms"]["ego"]
                settings.update(
                    detector=asset(detector["detector"]),
                    detector_sha256=detector["detector_sha256"],
                )
            encoder = FeatureEncoder(platform, settings)
        return encoder(frames).cpu().numpy()

    dataset = EndpointDataset(data_root, platform, encode)
    model = build_model(**architecture(platform)).cuda().train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-4, betas=(0.95, 0.999), weight_decay=1e-5
    )
    loader = DataLoader(dataset, batch_size=8, shuffle=True)
    steps = steps or {"ego": 6000, "flexiv": 10000, "simulation": 20000, "umi_single": 20000}.get(
        platform, 40000
    )
    iterator = iter(loader)
    for _ in range(steps):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        x, target, mask = [v.cuda() for v in batch]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            predicted = model.predict(x)[:, 0].float()
            if platform == "ego":
                error = torch.nn.functional.smooth_l1_loss(predicted, target, reduction="none")
                edges = (0, 3, 9, 12, 18, 33, 36, 42, 57)
                loss = torch.stack(
                    [
                        (error[:, a:b] * mask[:, a:b]).sum() / mask[:, a:b].sum().clamp_min(1)
                        for a, b in zip(edges, edges[1:])
                    ]
                ).mean()
            else:
                error = (predicted - target).square()
                pose = mask.clone()
                pose[:, 9::10] = 0
                grip = mask - pose
                loss = 0.9 * (error * pose).sum() / pose.sum().clamp_min(1) + 0.1 * (
                    error * grip
                ).sum() / grip.sum().clamp_min(1)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    contract = dict(
        platform=platform,
        normalization=dict(low=dataset.low.tolist(), scale=dataset.scale.tolist()),
    )
    torch.save(
        dict(model=model.state_dict(), contract=contract, step=steps), output / "final_model.pt"
    )
