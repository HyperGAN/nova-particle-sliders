"""Bind the stock ParticleGAN Unified v20 game to native Nova response pairs."""
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
import math
from pathlib import Path

import torch
from torch import nn

from lumen_studio.core_source import verify_core
from lumen_studio.engine_training import NativeFieldCritic
from lumen_studio.particles import ParticleAdapter
from lumen_studio.response_binding import AnimaRuntimeResponseAdapter
from particle_sliders.backends import PreparedResponse, ResponseRow
from particle_sliders.engine import ConditionalParticleGAN, PG_VERSION, _hash
from particle_sliders.restoration import native_cleanup
from particle_sliders.weight_policy import require_no_weight_ema
from particlegan import get_recipe
from particlegan import init as pg_init

from .checkpoint import digest
from .merge import RAW_PROFILE, V17_RAW_PROFILE, attach_raw_export


PRESET = "unified_v20"
if PG_VERSION == "0.16.0":  # The separate native-legacy installation.
    PRESET, RAW_PROFILE = "unified_v17", V17_RAW_PROFILE
# Literal stamps so the native-legacy (core 0.16.0) environment, which has no joint2 module, still imports.
JOINT2_PROFILE = "particle-joint2-r16-v1"  # fresh fits: the joint2 leaderboard winner
CYCLE28_PROFILE = "anima-2b-v2"  # archived paired fits


def base_rates():
    recipe = get_recipe(PRESET)
    return recipe.lr, recipe.lr * recipe.d_lr_mult, recipe.lr * recipe.prior_lr_mult


def rates_for_lr8():
    rates = base_rates()
    yield "center", rates, {}
    for axis, name in enumerate(("g", "d", "bank")):
        for factor, label in ((.5, "half"), (2., "double")):
            trial = list(rates)
            trial[axis] *= factor
            g, d, bank = trial
            yield f"{name}-{label}", tuple(trial), dict(lr=g, d_lr_mult=d / g, prior_lr_mult=bank / g)


def read_rows(index, runtime, *, spatial_shape=(64, 64)):
    """Admit only complete, matched, pinned teacher rows for the loaded Nova base."""
    identity = runtime.identity
    expected = (1, runtime.channels, 1, *spatial_shape)
    if (index["resolved_model"] != identity or index["count"] != len(index["fields"])
            or tuple(index["response_coordinates"]) != expected
            or index["bank_geometry"] != [128, 4] or index["new_updates"] != 0):
        raise ValueError("Nova teacher index differs from the active model or response geometry")
    rows, conditions = [], []
    for entry in index["fields"]:
        path = Path(entry["path"])
        if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
            raise ValueError(f"Nova teacher cache changed: {path.name}")
        cached = torch.load(path, map_location="cpu", weights_only=True)
        row = ResponseRow(**cached["row"])
        if (cached["model_identity"] != identity or row.guidance != 1.
                or row.scale != 1. or row.strength != 1. or row.schedule is not None
                or row.timestep is None or row.timestep.numel() != 1):
            raise ValueError("Nova requires a matched positive teacher at one native timestep")
        if any(t.shape != expected or t.dtype != torch.float32 or not torch.isfinite(t).all()
               for t in (row.latent, cached["target"], cached["neutral"])):
            raise ValueError("invalid Nova FP32 response field")
        features = cached["conditions"]
        if (features.ndim != 1 or features.numel() != row.neutral.shape[-1] + 4
                or features.dtype != torch.float32 or not torch.isfinite(features).all()):
            raise ValueError("invalid Nova response condition")
        native_row = replace(row, latent=row.latent.to(runtime.device))
        rows.append(PreparedResponse(native_row, cached["target"], cached["neutral"]))
        conditions.append(features)
    return tuple(rows), torch.stack(conditions)


class _OwnedInitializationParameters(nn.Module):
    def __init__(self, parameters):
        super().__init__()
        self.distributions = {}
        for index, (_, parameter, distribution) in enumerate(parameters):
            key = f"p{index}"
            self.register_parameter(key, parameter)
            self.distributions[key] = distribution


def _owned_distributions(module):
    return module.distributions


pg_init.register(_OwnedInitializationParameters, _owned_distributions)


def initialize_fresh(adapter, critic, seed):
    """Apply the Anima host's DOWN scale and routed-bank law to Nova-owned leaves."""
    policy = "nova-host-scale-down-qr-bank-r2"
    parameters = []
    for name, param in adapter.named_parameters():
        distribution = pg_init.KEEP
        if name == "particles":
            distribution = pg_init.R2Normal(0., 1.)
        elif name.endswith(".down.weight"):
            bound = 1. / math.sqrt(param.shape[1])
            distribution = pg_init.Uniform(-bound, bound)
        parameters.append((f"adapter.{name}", param, distribution))
    parameters.extend((f"critic.{name}", param, pg_init.KEEP) for name, param in critic.named_parameters())
    holder = _OwnedInitializationParameters(parameters)
    seeds = {
        f"p{i}": int.from_bytes(sha256(f"{policy}:{seed}:{name}".encode()).digest()[:8], "big") % (2**63)
        for i, (name, _, _) in enumerate(parameters)
    }
    before = {name: _hash(param) for name, param, spec in parameters if spec is pg_init.KEEP}
    pg_init.deterministic_orthogonal_(holder, strict=True, parameter_seeds=seeds)
    after = {name: _hash(param) for name, param, _ in parameters}
    if any(after[name] != value for name, value in before.items()):
        raise RuntimeError("Nova scoped initialization changed a KEEP parameter")
    if any(torch.count_nonzero(branch.up.weight) for branch in adapter.branches):
        raise RuntimeError("Nova adapter must start with zero output")
    return dict(policy=policy, seed=seed, parameters=after, parameter_seeds=seeds,
                initializer_sha256=digest(pg_init.__file__), zero_up=True, pretrained_initialized=False)


@contextmanager
def game_for(runtime, rows, conditions, *, overrides=None, initial=None, seed=0, total_steps=8,
             ema_decay=None, formulation=JOINT2_PROFILE):
    """Open one adapter/game on the borrowed native model and always remove owned hooks.

    Fresh fits train the joint2 winner; ``"anima-2b-v2"`` reopens archived cycle28 fits.
    """
    require_no_weight_ema(ema_decay)
    if formulation is None:
        verify_core()
    elif formulation in (JOINT2_PROFILE, CYCLE28_PROFILE):
        from particle_sliders.paired_profiles import paired_conditions, paired_profile
        from lumen_studio_scoped.training import ImageFieldRows
        from .paired import (NovaCycle28Adapter, NovaImageGame, NovaJoint2Adapter, NovaJoint2ImageGame,
                             PairedNovaResponse, image_field, verify_paired_runtime)
        verify_paired_runtime(formulation)
        paired = paired_profile(formulation)
        profile = paired.module
        adapter_type, paired_game = ((NovaJoint2Adapter, NovaJoint2ImageGame) if paired.shared_net
                                     else (NovaCycle28Adapter, NovaImageGame))
    else:
        raise ValueError(f"Unknown Nova formulation {formulation!r}")
    model = runtime.transformer
    if runtime.mixer.adapters:
        raise ValueError("Nova training requires exclusive use of the mixer")
    restore = native_cleanup(model)
    devices = [runtime.device.index or 0] if runtime.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        if formulation is None:
            adapter = ParticleAdapter(model).to(runtime.device)
            critic = NativeFieldCritic(runtime.channels, conditions.shape[1]).to(runtime.device)
            game_options = {}
        else:
            adapter = adapter_type(model).to(runtime.device)
            critic = paired.critic(runtime.channels).to(runtime.device)
            if not callable(getattr(rows, "identity", None)):
                rows = tuple(image_field(row) for row in rows)
                conditions = paired_conditions(rows)
            else:
                rows = ImageFieldRows(rows, paired=True)
                conditions = None
            game_options = dict(sigma=profile.SIGMA, response_scale=profile.RESPONSE_SCALE,
                                pg_source_profile=profile.PG_SOURCE_PROFILE)
        if initial is None and formulation is not None:
            report = profile.initialize_fresh(adapter, critic, seed=seed, cohort_id=formulation,
                                              source_identity=runtime.identity, particles=adapter.particles)
        elif initial is None:
            report = initialize_fresh(adapter, critic, seed)
        else:
            adapter.load_state_dict(initial["adapter"], strict=True)
            critic.load_state_dict(initial["critic"], strict=True)
            report = initial["initialization"]
    try:
        runtime.mixer.add("candlelit", adapter)
        backend_type = PairedNovaResponse if formulation is not None else AnimaRuntimeResponseAdapter
        backend = backend_type(runtime, adapter, "candlelit")
        game_type = paired_game if formulation is not None else ConditionalParticleGAN
        game = game_type(
            backend, rows, critic, conditions=conditions, particles=adapter.particles,
            preset=PRESET, batch_size=2, seed=seed, total_steps=total_steps,
            optimizer_dense_profile="recipe", recipe_overrides=overrides, **game_options,
        )
        if game.recipe.reg_every != 1 or game.recipe.ema_decay != 0.:
            raise RuntimeError("Nova requires a regularizer each update and no model-weight EMA")
        yield game, adapter, critic, report
    finally:
        try:
            runtime.mixer.close()
        finally:
            restore()
