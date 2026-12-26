from copy import deepcopy
from unittest.mock import patch

import pytest
import torch

from lumen_studio.particles import V2_FORMAT
from particle_sliders import anima_v2, joint2
from particle_sliders.joint2 import PROFILE, pair_condition
from particle_sliders.engine import _hash

from nova_sliders.merge import JOINT2_RAW_PROFILE, PAIRED_RAW_PROFILE, attach_raw_export
from nova_sliders.paired import JOINT2_FORMAT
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


# Fresh fits train joint2; archived anima-2b-v2 (cycle28) fits still train, resume and replay.
PROFILES = {
    joint2.PROFILE: (joint2, joint2.JointComparatorCritic, JOINT2_RAW_PROFILE, JOINT2_FORMAT),
    anima_v2.PROFILE: (anima_v2, anima_v2.PairedFormCritic, PAIRED_RAW_PROFILE, V2_FORMAT),
}


@pytest.mark.parametrize("formulation", list(PROFILES))
@pytest.mark.parametrize("lazy", [False, True])
def test_paired_updates_full_resume_and_raw(tmp_path, lazy, formulation):
    profile, critic_type, raw_profile, raw_format = PROFILES[formulation]
    geometry = profile.geometry
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20)
        runtime = TinyNova()
        rows, features = teacher_rows(runtime, tmp_path)
    class PinnedRows:
        response_shape = rows[0].target.shape

        def __len__(self):
            return len(rows)

        def __getitem__(self, index):
            return rows[index]

        def identity(self):
            return {"name": "pinned test fields"}

    source = PinnedRows() if lazy else rows
    base = _hash(runtime.transformer.state_dict())
    with game_for(runtime, source, features, seed=4, total_steps=2,
                  formulation=formulation) as (game, adapter, critic, report):
        assert isinstance(critic, critic_type)
        assert game.signature["pg_version"] == "0.18.1" and game.signature["formulation"] == geometry()
        assert game.sigma == .15 and game.response_scale == 1.
        # Large-field PG image probes require NCHW even though native Cosmos uses NCTHW.
        assert game.response_shape == (1, 2, 4, 4)
        assert game.rows[0].row.latent.ndim == 5
        assert game.backend.generated(game.rows[0]).shape == game.response_shape
        condition = game.rows.conditions(torch.tensor([0])) if lazy else game.conditions[:1]
        assert torch.equal(condition, pair_condition(rows[0].target, rows[0].neutral))
        assert adapter.particles.shape == (256, 4) and adapter.branches[0].down.out_features == 16
        assert report["formulation"] == formulation and report["seed"] == 4
        if formulation == PROFILE:
            assert len({id(branch.net) for branch in adapter.branches}) == 1 and adapter.net is adapter.branches[0].net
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
                       normalization=dict(profile=raw_profile, geometry=geometry(), ema_decay=None),
                       manifest_hash="1"*64, step=2)
    with game_for(runtime, source, features, initial=initial, seed=4, total_steps=2,
                  formulation=formulation) as (game, *_):
        game.load_state_dict(checkpoint)
        game.step()
        assert _hash(game.state_dict()) == final
    receipt = attach_raw_export(runtime, raw)
    assert receipt["format"] == raw_format and receipt["weights"] == "live"
    row = rows[0].row
    with runtime.mixer.scales({"candlelit": 1.}):
        assert torch.equal(trained, runtime.predict(row.latent, row.timestep, row.neutral))
    runtime.mixer.close()
    assert _hash(runtime.transformer.state_dict()) == base


def test_joint2_vibe_delivery_replays_calibrated_response_without_changing_full(tmp_path):
    from particle_sliders.export_v2 import EXPORT_V2, export_weights
    from particle_sliders_vibe import image_training, weight_export

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20)
        runtime = TinyNova()
        rows, features = teacher_rows(runtime, tmp_path)
    raw = tmp_path / "nova.safetensors"
    with game_for(runtime, rows, features, seed=4, total_steps=2, formulation=PROFILE) as (game, adapter, *_):
        game.step()
        full = _hash(game.state_dict())
        with export_weights(game, adapter=adapter) as proof:
            expected = game.evaluate(0)
            saved = image_training.export_raw(adapter, raw, model_identity=runtime.identity,
                normalization=dict(profile=JOINT2_RAW_PROFILE, geometry=joint2.geometry(),
                                   formulation=PROFILE, ema_decay=None), manifest_hash="1"*64, step=1)
        assert _hash(game.state_dict()) == full
    receipt = weight_export.bind(raw, proof)
    assert weight_export.verify(raw, receipt, policy=EXPORT_V2)["sha256"] == saved["sha256"]
    attach_raw_export(runtime, raw)
    row = rows[0].row
    try:
        for strength, field in ((0., rows[0].neutral), (1., expected)):
            with runtime.mixer.scales({"candlelit": strength}):
                assert torch.equal(runtime.predict(row.latent, row.timestep, row.neutral), field)
    finally:
        runtime.mixer.close()


def test_fresh_vibe_fit_recovers_the_screened_joint2_export_from_full(tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace
    from particle_sliders.export_v2 import EXPORT_V2, verify_receipt
    from particle_sliders_vibe import image_run, image_training, read_json, weight_export

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20)
        runtime = TinyNova()
        fields, _ = teacher_rows(runtime, tmp_path)
    runtime.lock = {"version_id": ORANGE}
    with patch("nova_sliders.vibe.NovaRuntime", return_value=runtime):
        run = SimpleNamespace(host=VibeHost("fixture"), root=tmp_path)
    shards = []
    for i, field in enumerate(fields):
        row = field.row
        record = dict(sample=row.latent, time=row.timestep, target=field.target, neutral=field.neutral)
        path = tmp_path / f"pair-{i}.pt"
        torch.save(dict(rows=[record], plain=row.neutral, treated=row.positive), path)
        shards.append(dict(shard=image_run.pin(path), count=1, response_shape=list(field.target.shape)))

    # Measure the attached adapter at each real screen boundary without a decoder or image judge.
    probe, screens = fields[0].row, {}
    def screen(run, reader, step, fingerprint):
        with torch.no_grad(), runtime.mixer.scales({"candlelit": 1.}):
            screens[step] = runtime.predict(probe.latent, probe.timestep, probe.neutral).clone()

    monkeypatch.setattr(image_training, "UPDATES", 4)
    monkeypatch.setattr(image_training, "HORIZON", 8)
    monkeypatch.setattr(image_training, "check_checkpoint", screen)
    raw = image_training.train(run, shards, None)
    assert set(screens) == {1, 2, 3, 4}
    path = Path(raw["path"])
    fit = tmp_path / "fit"
    assert read_json(fit / "manifest.json")["export_policy"] == EXPORT_V2
    proof = verify_receipt(path)
    assert read_json(fit / "finished.json")["export_v2"] == proof
    assert (proof["report"]["num_groups"], proof["validation_groups"]) == (6, 2)
    assert proof["status"] == "calibrated"
    assert image_training.train(run, shards, None) == raw

    # Interrupted publication must reproduce the same file from the uncalibrated FULL.
    screened = screens.pop(4)
    full = fit / "FULL.pt"
    before = _hash(torch.load(full, map_location="cpu", weights_only=False)["game"])
    (fit / "finished.json").unlink()
    weight_export.sidecar(path).unlink()
    path.unlink()
    assert image_training.train(run, shards, None) == raw
    assert _hash(torch.load(full, map_location="cpu", weights_only=False)["game"]) == before
    assert verify_receipt(path) == proof and torch.equal(screened, screens[4])
    attach_raw_export(runtime, path)
    try:
        for strength, expected in ((0., fields[0].neutral), (1., screened)):
            with runtime.mixer.scales({"candlelit": strength}):
                assert torch.equal(runtime.predict(probe.latent, probe.timestep, probe.neutral), expected)
    finally:
        runtime.mixer.close()


def test_stock_penalty_on_large_native_single_frame():
    from particle_sliders.backends import PreparedResponse, ResponseRow

    class TiledNova(TinyNova):
        def predict(self, latent, timestep, embedding):
            features = latent.reshape(1, -1, 8) + embedding * timestep
            return self.transformer.to_q(features).reshape_as(latent)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        runtime = TiledNova()
        rows = []
        for _ in range(2):
            # Above 8192 scalars the stock v17 penalty switches to its 4D image probe.
            latent = torch.randn(1, 2, 1, 72, 72)
            plain, positive = torch.randn(1, 1, 8), torch.randn(1, 1, 8)
            t = torch.tensor(.85)
            rows.append(PreparedResponse(ResponseRow(plain, positive, None, latent, timestep=t),
                                         runtime.predict(latent, t, positive), runtime.predict(latent, t, plain)))
    with game_for(runtime, rows, None, seed=13, total_steps=1) as (game, *_):
        assert torch.equal(game.evaluate(0), rows[0].neutral)
        assert game.step()["step"] == 1
        assert game.evaluate(0).shape == (1, 2, 1, 72, 72)
