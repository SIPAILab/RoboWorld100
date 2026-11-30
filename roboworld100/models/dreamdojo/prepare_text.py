"""Cache native Reason1 full-concatenation embeddings for all task prompts."""

import argparse
import json
from pathlib import Path


def prepare(reason_checkpoint, prompts, output):
    import torch
    from cosmos_oss.init import init_environment
    from cosmos_predict2._src.predict2.text_encoders.text_encoder import (
        TextEncoder,
        TextEncoderConfig,
    )

    init_environment()
    config = TextEncoderConfig(
        compute_online=True,
        embedding_concat_strategy="full_concat",
        ckpt_path=str(reason_checkpoint),
    )
    config.model_config.tokenizer.cache_dir = str(reason_checkpoint)
    encoder = TextEncoder(config)
    # Native loader is intentionally permissive. Verify the published checkpoint covers the instantiated model.
    from safetensors import safe_open

    keys = set()
    for pth in (reason_checkpoint).glob("*.safetensors"):
        with safe_open(str(pth), framework="pt") as f:
            keys.update(f.keys())
    required = {n for n, _ in encoder.model.named_parameters()}
    missing = sorted(required - keys)
    if missing:
        raise RuntimeError("Reason1 checkpoint missing learned parameters: " + str(missing[:20]))
    original = encoder.model.tokenizer.apply_chat_template
    lengths = []

    def observed(*a, **kw):
        out = original(*a, **kw)
        lengths.append(min(512, len(out["input_ids"])))
        return out

    encoder.model.tokenizer.apply_chat_template = observed
    prompts = dict(prompts)
    prompts["empty"] = ""
    result = {}
    for key, prompt in prompts.items():
        lengths.clear()
        with torch.inference_mode():
            embedding = encoder.compute_text_embeddings_online(
                {"ai_caption": [prompt]}, "ai_caption"
            )[0].cpu()
        if embedding.shape != (512, 100352) or not torch.isfinite(embedding).all():
            raise ValueError("Native text embedding mismatch")
        mask = torch.arange(512) < lengths[0]
        result[key] = {"prompt": prompt, "embedding": embedding, "mask": mask}
        print(
            json.dumps(
                {"embedding": key, "shape": list(embedding.shape), "valid_tokens": lengths[0]}
            ),
            flush=True,
        )
    torch.save(result, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--reason-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tasks = json.loads(args.manifest.read_text())["tasks"]
    prepare(args.reason_checkpoint, {t["task_id"]: t["prompt"] for t in tasks}, args.output)
