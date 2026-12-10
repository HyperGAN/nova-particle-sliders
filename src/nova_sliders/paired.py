"""The native Cosmos attention adapters for both Nova Anima checkpoints.

Fresh fits train the joint2 leaderboard winner (``particle-joint2-r16-v1``):
shared-net rank-16 branches with one shared width-384 mixing net and the
256 × 4 bank. Archived ``anima-2b-v2`` (cycle28) RAWs still load.
"""
from contextlib import contextmanager
from dataclasses import replace
from importlib.metadata import version

from torch import nn

from lumen_studio.response_binding import AnimaRuntimeResponseAdapter
from particle_sliders.backends import FrozenResponseAdapter, bind_native_gradient_checkpointing
from lumen_studio.particles import ParticleAdapter, V2_ARCHITECTURE, V2_FORMAT
from particle_sliders import anima_v2, joint2
from particle_sliders.anima_v2 import Cycle28Branch, PROFILE as CYCLE28_PROFILE
from particle_sliders.anima_v2_game import AnimaV2Game
from particle_sliders.joint2 import PG_VERSION, PROFILE, SharedNetBranch
from particle_sliders.joint2_game import Joint2Game

# Nova's own RAW format for the joint2 generator. The layout extends the Anima V2
# export geometry with the shared mixing net that replaces the per-branch width-96 MLPs.
JOINT2_FORMAT = "nova-joint2-shared-net-particles-v1"
JOINT2_ARCHITECTURE = dict(V2_ARCHITECTURE, branch_width=joint2.NET_WIDTH, generator=joint2.GENERATOR,
                           shared_net=True, formulation=PROFILE)


def _projections(transformer, architecture):
    targets = tuple("." + part for part in architecture["targets"])
    projections = [(name, module) for name, module in transformer.named_modules()
                   if isinstance(module, nn.Linear) and ("." + name).endswith(targets)]
    if not projections:
        raise ValueError("No native Nova attention projections found")
    return projections


class NovaJoint2Adapter(ParticleAdapter):
    """Use the Anima RAW export and mixer with joint2 shared-net branches."""

    def __init__(self, transformer):
        nn.Module.__init__(self)
        self.architecture = JOINT2_ARCHITECTURE
        self.format = JOINT2_FORMAT
        self.scale = 1.
        self.particles = joint2.shared_particles()
        # One shared mixing net for every branch, owned and saved here once.
        self.net = joint2.shared_net()
        projections = _projections(transformer, self.architecture)
        self.names = [name for name, _ in projections]
        self.branches = nn.ModuleList(
            SharedNetBranch(layer.in_features, layer.out_features, self.net) for _, layer in projections
        )


class NovaCycle28Adapter(ParticleAdapter):
    """Archived: the Anima RAW format and mixer with the portable cycle28 branches."""

    def __init__(self, transformer):
        nn.Module.__init__(self)
        self.architecture = V2_ARCHITECTURE
        self.format = V2_FORMAT
        self.scale = 1.
        self.particles = anima_v2.shared_particles()
        projections = _projections(transformer, self.architecture)
        self.names = [name for name, _ in projections]
        self.branches = nn.ModuleList(
            Cycle28Branch(layer.in_features, layer.out_features) for _, layer in projections
        )


def verify_paired_runtime(formulation=PROFILE):
    expected = {PROFILE: PG_VERSION, CYCLE28_PROFILE: anima_v2.PG_VERSION}[formulation]
    if version("particlegan") != expected:
        raise ValueError(f"{formulation} requires ParticleGAN {expected}")

def image_field(row):
    if row.target.shape != row.neutral.shape or row.target.ndim != 5 or row.target.shape[2] != 1:
        raise ValueError("Nova image training requires matching single-frame native response fields")
    return replace(row, target=row.target.squeeze(2), neutral=row.neutral.squeeze(2))


class _NativeEvaluation:
    """Keep product evaluation in the original Cosmos NCTHW coordinates."""

    def evaluate(self, index, *, seed=0):
        return super().evaluate(index, seed=seed).unsqueeze(2)


class NovaJoint2ImageGame(_NativeEvaluation, Joint2Game):
    """The stock joint2 game on Nova's single-frame native velocity fields."""


class NovaImageGame(_NativeEvaluation, AnimaV2Game):
    """Archived: the stock cycle28 game on Nova's single-frame native velocity fields."""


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
