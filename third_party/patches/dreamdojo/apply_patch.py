"""Apply the two DreamDojo adapter changes to a pristine source checkout."""

import argparse
from pathlib import Path

MODEL = "cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow.py"
PROCESSOR = "cosmos_predict2/_src/reason1/tokenizer/processor.py"


def replace_once(source, anchor, replacement):
    if source.count(anchor) != 1:
        raise ValueError(f"Expected one DreamDojo patch anchor: {anchor[:80]}")
    return source.replace(anchor, replacement, 1)


def guarded_block(source, start, stop, header, trailer=""):
    block = source[source.index(start) : source.index(stop, source.index(start))]
    indented = "\n".join("    " + line for line in block.splitlines())
    return replace_once(source, block, header + indented + trailer)


def apply(root):
    model, processor = root / MODEL, root / PROCESSOR
    source = replace_once(model.read_text(), "from external.lam.model import LAM\n", "")
    source = replace_once(
        source,
        "    use_lora: bool = False",
        "    enable_lam: bool = True\n    use_lora: bool = False",
    )
    source = guarded_block(
        source,
        "        self.lam = LAM(",
        "\n\n        # 7. training states",
        "        self.lam = None\n        if config.enable_lam:\n"
        "            from external.lam.model import LAM\n",
    )
    source = guarded_block(
        source,
        "        lam_video = rearrange(",
        "\n\n        # Get the input data",
        "        if self.lam is not None:\n",
        '\n        elif torch.count_nonzero(data_batch["action"][:, :, -32:]):'
        '\n            raise ValueError("Disabled LAM requires zero latent-action slots")',
    )
    other = replace_once(
        processor.read_text(),
        "        cache_dir = get_checkpoint_path(s3_uri)",
        "        cache_dir = cache_dir or get_checkpoint_path(s3_uri)",
    )
    model.write_text(source)
    processor.write_text(other)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    apply(parser.parse_args().checkout)
