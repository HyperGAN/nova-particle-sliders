"""CUDA-resident Nova renderer using Anima's native component interfaces."""
from collections import OrderedDict
from importlib.metadata import distribution, version
import json
import math
from pathlib import Path
from sys import float_info

import numpy as np
import torch

from lumen_studio.backends.anima import TurboRuntime
from lumen_studio.core_source import verify_core
from lumen_studio.particles import Mixer

from .checkpoint import ORANGE, spec
from .prepare import verify


PROFILE = "nova-am-v30-flow-euler-shift3"


def validate_step_gains(gains, steps):
    """Return one finite nonnegative multiplier per native denoising step."""
    if not isinstance(gains, (tuple, list)) or len(gains) != steps:
        raise ValueError("Nova requires one step gain per denoising step")
    if any(type(value) not in (int, float) or not 0 <= value <= float_info.max
           for value in gains):
        raise ValueError("Nova step gains must be finite and nonnegative")
    return tuple(map(float, gains))


def verify_runtime():
    info = spec()
    if version("particlegan") == "0.16.2":
        from .paired import verify_paired_runtime
        verify_paired_runtime()
    elif version("particlegan") == info["particle_gan"]:
        verify_core()
    else:
        raise RuntimeError(f"Nova requires the pinned ParticleGAN {info['particle_gan']} runtime")
    origin = json.loads(distribution("diffusers").read_text("direct_url.json") or "{}")
    if origin.get("vcs_info", {}).get("commit_id") != info["diffusers_revision"]:
        raise RuntimeError("Nova requires the exact Anima-capable Diffusers revision")


class NovaRuntime(TurboRuntime):
    """Reuse Anima's text encoding, native velocity and VAE coordinate contract."""

    def __init__(self, model_dir, device="cuda:0", *, checkpointing=False):
        from diffusers import (
            AnimaAutoBlocks, AnimaTextConditioner, AutoencoderKLQwenImage, CosmosTransformer3DModel,
            FlowMatchEulerDiscreteScheduler,
        )
        from transformers import AutoTokenizer, Qwen3Model, T5TokenizerFast

        verify_runtime()
        self.model_dir = Path(model_dir)
        self.lock = verify(self.model_dir)
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("Nova pretrained model loading requires a CUDA device")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("Nova expects CUDA with BF16 support")
        self.dtype = torch.bfloat16
        info = spec(self.lock["version_id"])
        self.identity = {
            "model": f"{info['model']} {info['release']}",
            "civitai_version": self.lock["version_id"],
            "base_sha256": self.lock["source_sha256"],
            "transformer_layers": self.lock["transformer_blocks"],
            "prepared_files": dict(self.lock["files"]),
            "native_profile": ("nova-orange-am-v60-flow-euler-shift3" if info["version_id"] == ORANGE else PROFILE),
        }
        self.pipe = AnimaAutoBlocks().init_pipeline()
        modules = {}
        for name, cls in (("transformer", CosmosTransformer3DModel), ("text_encoder", Qwen3Model),
                          ("text_conditioner", AnimaTextConditioner), ("vae", AutoencoderKLQwenImage)):
            module, loading = cls.from_pretrained(
                self.model_dir / name, local_files_only=True, torch_dtype=self.dtype,
                low_cpu_mem_usage=True, device_map={"": str(self.device)}, output_loading_info=True,
            )
            if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
                raise ValueError(f"Nova {name} failed strict native weight loading")
            module.eval().requires_grad_(False)
            if any(p.device != self.device or p.requires_grad for p in module.parameters()):
                raise RuntimeError(f"Nova {name} is not wholly CUDA resident and frozen")
            modules[name] = module
        self.pipe.update_components(
            **modules,
            tokenizer=AutoTokenizer.from_pretrained(self.model_dir / "tokenizer", local_files_only=True),
            t5_tokenizer=T5TokenizerFast.from_pretrained(self.model_dir / "t5_tokenizer", local_files_only=True),
            scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(self.model_dir / "scheduler", local_files_only=True),
        )
        self.transformer = modules["transformer"]
        if len(self.transformer.transformer_blocks) != self.lock["transformer_blocks"]:
            raise ValueError("Nova transformer did not instantiate all expected blocks")
        if checkpointing:
            self.transformer.enable_gradient_checkpointing()
        self.mixer = Mixer(self.transformer)
        self.embeddings = OrderedDict()
        self.embedding_limit = 256
        self.scale = self.pipe.vae_scale_factor
        self.channels = self.transformer.config.in_channels

    def scheduler(self, steps):
        if type(steps) is not int or not 1 <= steps <= 100:
            raise ValueError("Nova sampling requires 1–100 steps")
        scheduler = self.pipe.scheduler.from_config(self.pipe.scheduler.config)
        scheduler.set_timesteps(sigmas=np.linspace(1., 1. / steps, steps), device=self.device)
        scheduler.set_begin_index(0)
        return scheduler

    @torch.no_grad()
    def render(self, prompt, seed, width=512, height=512, steps=24, guidance=5.0,
               progress=None, cancelled=None, *, step_gains=None, schedule_receipt=None, observe=None):
        if type(guidance) not in (int, float) or not math.isfinite(guidance) or guidance < 1.:
            raise ValueError("Nova guidance must be finite and at least 1")
        per_step = None
        if step_gains is not None:
            gains = validate_step_gains(step_gains, steps)
            strengths = self.mixer.strengths.copy()
            per_step = [{name: strength * gain for name, strength in strengths.items()}
                        for gain in gains]
            if any(not math.isfinite(strength) for step in per_step for strength in step.values()):
                raise ValueError("Nova effective strengths must be finite")
        embedding = self.encode(prompt)
        negative = self.encode("") if guidance > 1. else None
        latent = self.noise(seed, width, height)
        scheduler = self.scheduler(steps)
        for index, timestep in enumerate(scheduler.timesteps):
            if cancelled and cancelled():
                from lumen_studio.runtime import Cancelled
                raise Cancelled("Generation cancelled")
            if per_step is None:
                predicted = self.predict(latent, timestep, embedding)
            else:
                with self.mixer.scales(per_step[index]):
                    predicted = self.predict(latent, timestep, embedding)
            if observe is not None:
                observe(index, latent, timestep, embedding, predicted)
            if negative is not None:
                # This is the same conditional-only adapter contract as Anima.
                with self.mixer.scales({}):
                    unconditioned = self.predict(latent, timestep, negative)
                predicted = unconditioned + (predicted - unconditioned) * guidance
            latent = self.step(scheduler, predicted, timestep, latent)
            if progress:
                progress((index + 1) / steps)
        image = self.decode(latent)
        if per_step is not None and schedule_receipt is not None:
            schedule_receipt({
                "sigmas": scheduler.sigmas.tolist(),
                "step_gains": list(gains),
                "effective_strengths": per_step,
            })
        return image

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
