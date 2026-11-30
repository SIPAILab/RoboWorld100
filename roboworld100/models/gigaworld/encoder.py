"""Native independent-window VAE capture, lazily persisted on first access."""

from functools import wraps

import torch
from PIL import Image

from .cache import AtomicWindowCache
from .contracts import validate_initial_history, window_key
from .data import video_window
from .native import configuration, make_pipe

STATIC = [
    "indices_hidden_states",
    "indices_latents_history_short",
    "indices_latents_history_mid",
    "indices_latents_history_long",
    "latents_history_mid",
    "latents_history_long",
]
VARYING = ["control_latents", "latents_history_short"]
TEXT = ["prompt_embeds", "negative_prompt_embeds"]


class Captured(Exception):
    pass


class WindowEncoder:
    def __init__(self, model, renderer, output, manifest_sha, runtime_sha, control_sha):
        self.pipe = make_pipe(model)
        self.renderer = renderer
        self.cache = AtomicWindowCache(output / "cache")
        self.identity = dict(
            manifest_sha=manifest_sha, runtime_sha=runtime_sha, control_sha=control_sha
        )
        self.shared = {}
        self.text = {}
        self.current = {}
        self.args = configuration()
        original = self.pipe._get_t5_prompt_embeds
        memo = {}

        @wraps(original)
        def prompt_cache(prompt, **kwargs):
            key = (
                tuple(prompt) if isinstance(prompt, list) else prompt,
                tuple(sorted(kwargs.items())),
            )
            if key not in memo:
                memo[key] = original(prompt=prompt, **kwargs)
            return memo[key]

        self.pipe._get_t5_prompt_embeds = prompt_cache
        self.pipe.stage1_sample = self.capture
        self.mean = torch.tensor(
            self.pipe.vae.config.latents_mean, device="cuda", dtype=self.pipe.vae.dtype
        ).reshape(1, 16, 1, 1, 1)
        self.invstd = 1 / torch.tensor(
            self.pipe.vae.config.latents_std, device="cuda", dtype=self.pipe.vae.dtype
        ).reshape(1, 16, 1, 1, 1)

    def capture(self, **kwargs):
        self.current = {k: kwargs[k].detach().cpu().clone() for k in STATIC + VARYING + TEXT}
        raise Captured()

    @torch.no_grad()
    def native_call(self, rgb, controls, task):
        h, w = task["resolution"]
        self.current = {}
        try:
            self.pipe(
                prompt=task["prompt"],
                negative_prompt=self.args.data_config.negative_prompt,
                image=Image.fromarray(rgb[0]),
                control_video=[Image.fromarray(f) for f in controls],
                num_frames=33,
                height=h,
                width=w,
                num_inference_steps=20,
                guidance_scale=5.0,
                use_dynamic_shifting=True,
                time_shift_type="exponential",
                history_sizes=[16, 2, 1],
                latent_window_size=9,
                is_keep_x0=True,
                use_kv_cache=False,
                use_dmd=False,
                generator=torch.Generator(device="cuda").manual_seed(42),
                output_type="np",
            )
        except Captured:
            pass
        if set(self.current) != set(STATIC + VARYING + TEXT):
            raise ValueError("native capture did not reach first-window sampler")
        if self.current["control_latents"].shape != (1, 16, 9, h // 8, w // 8):
            raise ValueError("wrong native control latent shape")
        if self.current["latents_history_short"].shape != (1, 16, 2, h // 8, w // 8):
            raise ValueError("wrong native first-image short history")
        validate_initial_history(self.current)
        return self.current

    @torch.no_grad()
    def get(self, task, row, episode_index, start):
        h, w = task["resolution"]
        geometry = (h, w)
        task_key = task["task_id"]
        key = window_key(
            **self.identity,
            task_id=task_key,
            source_id=str(row["source_id"]),
            start=start,
            frames=33,
        )
        captured = None
        rgb = None

        def capture_current():
            nonlocal captured, rgb
            if captured is None:
                rgb = video_window(row, task, start, start + 33)
                frames = self.renderer.frames(task_key, episode_index, start)
                captured = self.native_call(rgb, frames, task)
                if geometry not in self.shared:
                    frozen = self.native_call(rgb, frames[:1].repeat(33, axis=0), task)
                    for name in STATIC + TEXT + ["latents_history_short"]:
                        if not torch.equal(captured[name], frozen[name]):
                            raise ValueError("control intervention changed history or text")
                    self.shared[geometry] = {name: captured[name] for name in STATIC}
                for name in STATIC:
                    if not torch.equal(captured[name], self.shared[geometry][name]):
                        raise ValueError("native shared geometry tensors changed")
                if task_key in self.text:
                    for name in TEXT:
                        if not torch.equal(self.text[task_key][name], captured[name]):
                            raise ValueError("task prompt changed")
                else:
                    self.text[task_key] = {name: captured[name] for name in TEXT}
            return captured

        if geometry not in self.shared or task_key not in self.text:
            capture_current()

        def encode(path):
            sample = capture_current()
            pixels = self.pipe.video_processor.preprocess_video(
                [Image.fromarray(f) for f in rgb], height=h, width=w
            ).to("cuda", self.pipe.vae.dtype)
            target = (
                self.pipe.vae.encode(pixels).latent_dist.sample(
                    generator=torch.Generator(device="cuda").manual_seed(1800)
                )
                - self.mean
            ) * self.invstd
            if target.shape != sample["control_latents"].shape or not torch.isfinite(target).all():
                raise ValueError("invalid target latent")
            torch.save(
                dict(
                    key=key, target=target.float().cpu(), **{name: sample[name] for name in VARYING}
                ),
                path,
            )

        path, created = self.cache.get_or_create(key, encode)
        sample = torch.load(path, map_location="cpu", weights_only=True)
        if sample.pop("key") != key:
            raise ValueError("cache key mismatch")
        tensors = dict(sample, **self.shared[geometry], **self.text[task_key])
        return {name: value.cuda() for name, value in tensors.items()}, created
