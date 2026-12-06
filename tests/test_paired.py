from copy import deepcopy
from unittest.mock import patch

import pytest
import torch

from lumen_studio.particles import V2_FORMAT
from particle_sliders.anima_v2 import PairedFormCritic, PROFILE, geometry, pair_condition
from particle_sliders.engine import _hash

from nova_sliders.merge import PAIRED_RAW_PROFILE, attach_raw_export
from nova_sliders.training import game_for
from nova_sliders.vibe import VibeHost
from nova_sliders.checkpoint import ORANGE, REALITY

from test_training import TinyNova, teacher_rows


@pytest.mark.parametrize("version_id,product", [(REALITY, "nova-reality-am-v3"), (ORANGE, "nova-orange-am-v6")])
def test_prepared_backbones_select_paired_vibe(version_id, product):
    with patch("nova_sliders.vibe.NovaRuntime") as rt:
        rt.return_value.lock = {"version_id": version_id}
        host = VibeHost("model")
        assert host.profile["product"] == product and host.training_formulation == PROFILE


def test_paired_updates_full_resume_and_raw(tmp_path):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20)
        runtime = TinyNova()
        rows, features = teacher_rows(runtime, tmp_path)
    base = _hash(runtime.transformer.state_dict())
    with game_for(runtime, rows, features, seed=4, total_steps=2) as (game, adapter, critic, report):
        assert isinstance(critic, PairedFormCritic)
        assert game.signature["pg_version"] == "0.16.2" and game.signature["formulation"] == geometry()
        assert game.sigma == .15 and game.response_scale == 1.
        assert torch.equal(game.conditions[:1], pair_condition(rows[0].target, rows[0].neutral))
        assert adapter.particles.shape == (256, 4) and adapter.branches[0].down.out_features == 16
        assert report["formulation"] == PROFILE and report["seed"] == 4
        assert torch.equal(game.evaluate(0), rows[0].neutral)
        game.step()
        checkpoint = deepcopy(game.state_dict())
        initial = dict(adapter=deepcopy(adapter.state_dict()), critic=deepcopy(critic.state_dict()),
                       initialization=report)
        game.step()
        trained = game.evaluate(0).detach().clone()
        final = _hash(game.state_dict())
        assert not torch.equal(trained, rows[0].neutral)
        raw = tmp_path / "trained.safetensors"
        adapter.export(raw, model_identity=runtime.identity,
                       normalization=dict(profile=PAIRED_RAW_PROFILE, geometry=geometry(), ema_decay=None),
                       manifest_hash="1"*64, step=2)
    with game_for(runtime, rows, features, initial=initial, seed=4, total_steps=2) as (game, *_):
        game.load_state_dict(checkpoint)
        game.step()
        assert _hash(game.state_dict()) == final
    receipt = attach_raw_export(runtime, raw)
    assert receipt["format"] == V2_FORMAT and receipt["weights"] == "live"
    row = rows[0].row
    with runtime.mixer.scales({"candlelit": 1.}):
        assert torch.equal(trained, runtime.predict(row.latent, row.timestep, row.neutral))
    runtime.mixer.close()
    assert _hash(runtime.transformer.state_dict()) == base
