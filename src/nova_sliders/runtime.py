"""CUDA-resident Nova renderer using Anima's native component interfaces."""
from collections import OrderedDict
from importlib.metadata import distribution, version
import json
import math
from pathlib import Path

import numpy as np
import torch

from lumen_studio.backends.anima import TurboRuntime
from lumen_studio.particles import Mixer

from .checkpoint import spec
from .prepare import verify


PROFILE = "nova-am-v30-flow-euler-shift3"


def verify_runtime():
    info = spec()
    if version("particlegan") != info["particle_gan"]:
        raise RuntimeError("Nova requires the pinned ParticleGAN 0.10.1 runtime")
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
        self.identity = {
            "model": "Nova Reality AM v3.0:2.9B",
            "civitai_version": self.lock["version_id"],
            "base_sha256": self.lock["source_sha256"],
            "transformer_layers": self.lock["transformer_blocks"],
            "prepared_files": dict(self.lock["files"]),
            "native_profile": PROFILE,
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
               progress=None, cancelled=None):
        if type(guidance) not in (int, float) or not math.isfinite(guidance) or guidance < 1.:
            raise ValueError("Nova guidance must be finite and at least 1")
        embedding = self.encode(prompt)
        negative = self.encode("") if guidance > 1. else None
        latent = self.noise(seed, width, height)
        scheduler = self.scheduler(steps)
        for index, timestep in enumerate(scheduler.timesteps):
            if cancelled and cancelled():
                from lumen_studio.runtime import Cancelled
                raise Cancelled("Generation cancelled")
            predicted = self.predict(latent, timestep, embedding)
            if negative is not None:
                # This is the same conditional-only adapter contract as Anima.
                with self.mixer.scales({}):
                    unconditioned = self.predict(latent, timestep, negative)
                predicted = unconditioned + (predicted - unconditioned) * guidance
            latent = self.step(scheduler, predicted, timestep, latent)
            if progress:
                progress((index + 1) / steps)
        return self.decode(latent)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
