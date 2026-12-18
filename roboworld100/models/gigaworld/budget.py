"""Training duration only; frozen manifest epochs remain data provenance."""

from .contracts import steps_per_epoch

DEVICE_EPOCHS = {
    "ALOHA": 5,
    "Tianji": 5,
    "Flexiv": 5,
    "Finger": 2,
    "Gripper": 2,
    "Astribot": 5,
    "UMI": 2,
    "Simulator": 5,
}
BUDGET_REVISION = "giga_device_epochs_r2"


class TrainingBudget:
    def __init__(self, platform, windows, world, requested_epochs=None, *, source_epochs=5):
        if platform not in DEVICE_EPOCHS:
            raise ValueError("unsupported Giga budget platform")
        self.platform = platform
        self.windows = windows
        self.source_epochs = source_epochs
        self.epochs = DEVICE_EPOCHS[platform] if requested_epochs is None else requested_epochs
        if type(self.epochs) is not int or self.epochs < 1:
            raise ValueError("expected positive integer epochs")
        self.steps_per_epoch = steps_per_epoch(windows, world)
        self.total_updates = self.epochs * self.steps_per_epoch

    def contract_fields(self):
        return dict(
            epochs=self.epochs,
            windows=self.windows,
            train_updates=self.total_updates,
            steps_per_epoch=self.steps_per_epoch,
            source_manifest_epochs=self.source_epochs,
            budget_revision=BUDGET_REVISION,
        )

    def checkpoint_name(self, step, smoke=False):
        if not 1 <= step <= self.total_updates:
            raise ValueError("checkpoint outside device epoch budget")
        return "final" if step == self.total_updates and not smoke else f"step-{step}"

    def should_checkpoint(self, step, until):
        if not 1 <= step <= until <= self.total_updates:
            raise ValueError("checkpoint range outside device epoch budget")
        return step % self.steps_per_epoch == 0 or step == until

    def completion_record(self, step, output, manifest_sha):
        if step != self.total_updates:
            raise ValueError("final export requires every device epoch")
        return dict(
            self.contract_fields(),
            passed=True,
            model="giga",
            device=self.platform,
            steps=step,
            checkpoint_path=str(output / "checkpoints/final"),
            manifest_sha256=manifest_sha,
            clips_seen=self.epochs * self.windows,
            export_paths=[
                "checkpoints/final",
                "control_stats.json",
                "input_manifest.json",
                "training_contract.json",
                "runtime_sha256.json",
                "_runtime",
                "training_metrics.jsonl",
                "training_complete.json",
            ],
        )
