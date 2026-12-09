"""The native Cosmos attention adapter for both Nova Anima checkpoints."""
from contextlib import contextmanager
from dataclasses import replace
from importlib.metadata import version

from torch import nn

from lumen_studio.response_binding import AnimaRuntimeResponseAdapter
from particle_sliders.backends import FrozenResponseAdapter, bind_native_gradient_checkpointing
from lumen_studio.particles import ParticleAdapter, V2_ARCHITECTURE, V2_FORMAT
from particle_sliders.anima_v2 import Cycle28Branch, PG_VERSION, PROFILE, shared_particles
from particle_sliders.anima_v2_game import AnimaV2Game


class NovaCycle28Adapter(ParticleAdapter):
    """Use the Anima RAW format and mixer with the portable cycle28 branches."""

    def __init__(self, transformer):
        nn.Module.__init__(self)
        self.architecture = V2_ARCHITECTURE
        self.format = V2_FORMAT
        self.scale = 1.
        self.particles = shared_particles()
        targets = tuple("." + part for part in self.architecture["targets"])
        projections = [(name, module) for name, module in transformer.named_modules()
                       if isinstance(module, nn.Linear) and ("." + name).endswith(targets)]
        if not projections:
            raise ValueError("No native Nova attention projections found")
        self.names = [name for name, _ in projections]
        self.branches = nn.ModuleList(
            Cycle28Branch(layer.in_features, layer.out_features) for _, layer in projections
        )


def verify_paired_runtime():
    if version("particlegan") != PG_VERSION:
        raise ValueError(f"{PROFILE} requires ParticleGAN {PG_VERSION}")

def image_field(row):
    if row.target.shape != row.neutral.shape or row.target.ndim != 5 or row.target.shape[2] != 1:
        raise ValueError("Nova image training requires matching single-frame native response fields")
    return replace(row, target=row.target.squeeze(2), neutral=row.neutral.squeeze(2))


class NovaImageGame(AnimaV2Game):
    """Keep product evaluation in the original Cosmos NCTHW coordinates."""

    def evaluate(self, index, *, seed=0):
        return super().evaluate(index, seed=seed).unsqueeze(2)


class PairedNovaResponse(AnimaRuntimeResponseAdapter):
    """Expose the actual branch tree and single trainable bank to the paired engine."""

    def __init__(self, runtime, adapter, name):
        self.runtime, self.adapter, self.name = runtime, adapter, name
        self.particles = adapter.particles

        @contextmanager
        def scaled(value):
            previous = adapter.scale
            with runtime.mixer.scales({name: value}):
                try:
                    adapter.scale = float(value)
                    yield
                finally:
                    adapter.scale = previous

        adapter.scaled = scaled
        FrozenResponseAdapter.__init__(self, adapter, decoder=runtime.decode, model_identity=runtime.identity)
        bind_native_gradient_checkpointing(runtime.transformer, adapter)

    def generated(self, prepared):
        if prepared.target.ndim == 5:
            return super().generated(prepared)
        native = replace(prepared, target=prepared.target.unsqueeze(2), neutral=prepared.neutral.unsqueeze(2))
        return super().generated(native).squeeze(2)
