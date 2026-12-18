"""Runtime budgets are independent of immutable preparation manifests."""

from .contracts import canonical_platform


def epochs_for_device(platform):
    return (
        2 if canonical_platform(platform) in {"das_finger", "das_gripper", "umi", "das_umi"} else 5
    )


def training_plan(tasks, profile, exposure, epochs=None):
    plan = exposure(
        tasks, epochs=epochs_for_device(profile["platform"]) if epochs is None else epochs
    )
    plan["checkpoint_iterations"] = [
        plan["steps_per_epoch"] * epoch for epoch in range(1, plan["epochs"] + 1)
    ]
    return plan


def learning_rates(step, total_steps):
    if total_steps < 1 or not 0 <= step <= total_steps:
        raise ValueError("step outside the schedule")
    lr = 1e-4 * 0.4 * (1 - step / total_steps)
    return lr, 5 * lr
