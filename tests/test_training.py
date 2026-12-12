from copy import deepcopy
from dataclasses import asdict

import pytest
import torch
from torch import nn

from lumen_studio.particles import Mixer, ParticleAdapter
from particle_sliders.engine import _hash
from particlegan import get_recipe

from nova_sliders.checkpoint import digest
from nova_sliders.training import RAW_PROFILE, attach_raw_export, game_for, rates_for_lr8, read_rows


class TinyNova:
    def __init__(self):
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.channels = 2
        self.identity = {"model": "Tiny Nova CPU fixture"}
        self.transformer = nn.Module()
        self.transformer.to_q = nn.Linear(8, 8).requires_grad_(False).eval()
        self.mixer = Mixer(self.transformer)

    def predict(self, latent, timestep, embedding):
        features = latent.reshape(1, 4, 8) + embedding * timestep
        return self.transformer.to_q(features).reshape(latent.shape)

    def decode(self, latent):
        return latent


def teacher_rows(runtime, directory):
    fields = []
    for number in range(8):
        latent = torch.randn(1, 2, 1, 4, 4)
        neutral, positive = torch.randn(1, 4, 8), torch.randn(1, 4, 8)
        timestep = torch.tensor(.85)
        row = dict(neutral=neutral, positive=positive, negative=None, latent=latent, timestep=timestep,
                   scale=1., strength=1., guidance=1., schedule=None)
        path = directory / f"row-{number}.pt"
        torch.save(dict(row=row, model_identity=runtime.identity, conditions=torch.randn(12),
                        target=runtime.predict(latent, timestep, positive),
                        neutral=runtime.predict(latent, timestep, neutral)), path)
        fields.append(dict(path=path, bytes=path.stat().st_size, sha256=digest(path)))
    index = dict(resolved_model=runtime.identity, count=len(fields), fields=fields,
                 response_coordinates=[1, 2, 1, 4, 4], bank_geometry=[128, 4], new_updates=0)
    return read_rows(index, runtime, spatial_shape=(4, 4))


def test_live_unified_v20_updates_and_resumes_exactly(tmp_path):
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            runtime = TinyNova()
            rows, conditions = teacher_rows(runtime, tmp_path)
        verify_training(runtime, rows, conditions)
    finally:
        torch.set_num_threads(threads)


def verify_training(runtime, rows, conditions):
    base_hash = _hash(runtime.transformer.state_dict())
    center, *others = rates_for_lr8()
    assert center[0] == "center" and center[1] == pytest.approx((.014, .021, .0406))
    assert len(others) == 6
    with pytest.raises(ValueError, match="Weight EMA is disabled"):
        with game_for(runtime, rows, conditions, formulation=None, ema_decay=.95):
            pytest.fail("weight EMA was admitted")
    with game_for(runtime, rows, conditions, formulation=None, overrides=center[2]) as (game, adapter, critic, report):
        initial = dict(adapter={name: value.detach().clone() for name, value in adapter.state_dict().items()},
                       critic={name: value.detach().clone() for name, value in critic.state_dict().items()},
                       initialization=report)
        starting_network = _hash(game.state_dict()["network"])
        assert torch.equal(game.evaluate(0), rows[0].neutral)
        assert game.signature["pg_version"] == "0.18.0"
        assert game.signature["pg_source_profile"] == "release-0.18.0"
        reference = asdict(game.recipe)
        stock = get_recipe("unified_v20", batch_size=2, total_steps=8, num_particles=128, z_dim=4)
        assert reference == asdict(stock)
        assert game.recipe.ema_decay == 0.
        for step in range(1, 9):
            assert game.step()["step"] == step
            assert game.opt_d.record.calls == step
            if step == 4:
                halfway = game.state_dict()
        final = game.state_dict()
        raw = game.export_state_dict()
        assert _hash(raw["network"]) == _hash(final["network"]) != starting_network
    assert not runtime.mixer.adapters and not runtime.mixer.handles
    with game_for(runtime, rows, conditions, formulation=None, initial=initial) as (game, _, _, restored_initialization):
        assert restored_initialization == initial["initialization"]
        mismatched = deepcopy(halfway)
        mismatched["config"]["pg_source_profile"] = "different-source"
        unmodified = _hash(game.state_dict())
        with pytest.raises(ValueError, match="PG source/cohort mismatch"):
            game.load_state_dict(mismatched)
        assert _hash(game.state_dict()) == unmodified
        game.load_state_dict(halfway)
        assert _hash(game.state_dict()) == _hash(halfway)
        for step in range(5, 9):
            assert game.step()["step"] == step
        assert _hash(game.state_dict()) == _hash(final)
    for _, rates, overrides in others:
        with game_for(runtime, rows, conditions, formulation=None, overrides=overrides, initial=initial) as (game, _, _, _):
            recipe = game.recipe
            changed = {field for field, value in asdict(recipe).items() if value != reference[field]}
            assert changed <= {"lr", "d_lr_mult", "prior_lr_mult"}
            assert rates == pytest.approx((recipe.lr, recipe.lr * recipe.d_lr_mult, recipe.lr * recipe.prior_lr_mult))
            assert _hash(game.state_dict()["network"]) == starting_network
    assert not runtime.mixer.adapters and not runtime.mixer.handles
    assert _hash(runtime.transformer.state_dict()) == base_hash


@pytest.mark.parametrize("profile", [
    "nova-pg0101-empf-raw-velocity",
    "nova-pg0110-empf-raw-velocity",
    "nova-empf-raw-velocity",
    "nova-unified-v17-raw-velocity",
    RAW_PROFILE,
])
def test_raw_attachment_preserves_original_metadata_and_live_state(tmp_path, profile):
    runtime = TinyNova()
    adapter = ParticleAdapter(runtime.transformer)
    path = tmp_path / "raw.safetensors"
    normalization = dict(profile=profile, ema_decay=None)
    file_hash = adapter.export(path, model_identity=runtime.identity, normalization=normalization,
                               manifest_hash="c" * 64, step=192)
    metadata = attach_raw_export(runtime, path)
    assert metadata["normalization"] == normalization
    assert metadata["weights"] == "live" and metadata["step"] == 192
    assert digest(path) == file_hash
    assert _hash(runtime.mixer.adapters["candlelit"].state_dict()) == _hash(adapter.state_dict())
    runtime.mixer.close()


@pytest.mark.parametrize("problem", ["model", "profile", "decay", "missing-decay", "weights"])
def test_incompatible_raw_exports_do_not_attach(tmp_path, problem):
    runtime = TinyNova()
    adapter = ParticleAdapter(runtime.transformer)
    path = tmp_path / "raw.safetensors"
    normalization = dict(profile=RAW_PROFILE, ema_decay=None)
    identity = runtime.identity
    ema = None
    if problem == "model":
        identity = {"model": "Different tiny runtime"}
    elif problem == "profile":
        normalization["profile"] = "unsupported-raw-velocity"
    elif problem == "decay":
        normalization["ema_decay"] = .95
    elif problem == "missing-decay":
        del normalization["ema_decay"]
    else:
        ema = adapter.state_dict()
    adapter.export(path, model_identity=identity, normalization=normalization,
                   manifest_hash="c" * 64, step=192, ema=ema)
    with pytest.raises(ValueError, match="supported RAW adapter"):
        attach_raw_export(runtime, path)
    assert not runtime.mixer.adapters and not runtime.mixer.handles
