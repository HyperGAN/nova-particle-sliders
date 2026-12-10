from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
import torch
from torch import nn

from lumen_studio.particles import Mixer, ParticleAdapter
from particle_sliders_vibe import (
    image_integrity, image_judge, image_run, image_training, image_workflow, read_json, write_json,
)
from nova_sliders import cli, vibe


class FixtureReader:
    writer = {"provider": "test", "model": "cpu"}
    config = {"name": "synthetic image fixture"}

    def decide(self, role, images, state, questions):
        with Image.open(BytesIO(images[0])) as image:
            effect, refused_structure, _ = image.getpixel((0, 0))
        if "effect" in questions:
            return {"effect": effect / 255}
        if "broken_structure" in questions and refused_structure:
            return None
        return {key: float(key == "matched") for key in questions}


@pytest.fixture
def native_vibe(tmp_path, monkeypatch):
    # Carry a real RAW through the product loader, and substitute tiny CPU images
    # for denoising. The installed image workflow runs search, both panels and export.
    block = nn.Module()
    block.to_q = nn.Linear(8, 8)
    mixer = Mixer(block)
    identity = {"model": "CPU fixture"}
    raw = tmp_path / "RAW448.safetensors"
    ParticleAdapter(block).export(
        raw,
        model_identity=identity,
        normalization={"profile": vibe.VibeHost.legacy_raw_profile, "ema_decay": None},
        manifest_hash="a" * 64,
        step=448,
    )
    for suffix in (".engine.json", ".scoped.json"):
        write_json(raw.with_suffix(suffix), {"sha256": image_run.pin(raw)["sha256"]})

    splits = ("search", "ranking", "confirmation")
    grid = {s: [{"id": s, "neutral": s, "seed": i}] for i, s in enumerate(splits)}
    directory = tmp_path / "run"
    args = ["--vibe", "soft evening light", "--model", "fixture", "--output", str(directory)]
    exported = directory / "slider" / "soft-evening-light.safetensors"

    def draw(prompt, seed, strength):
        return Image.new("RGB", (256, 256), (255 if strength > 0 else 0, 0, 0))

    native = SimpleNamespace(grid=grid, directory=directory, args=args, raw=raw, exported=exported, draw=draw)

    runtime = SimpleNamespace(
        transformer=block, identity=identity, device=torch.device("cpu"),
        lock={"version_id": vibe.ORANGE}, mixer=mixer,
    )

    def render(prompt, seed, **options):
        return native.draw(prompt, seed, mixer.strengths.get("candlelit", 0))

    runtime.render = render
    monkeypatch.setattr(vibe, "NovaRuntime", lambda model, checkpointing: runtime)

    monkeypatch.setattr(image_run, "author_grid", lambda *args, **options: grid)
    monkeypatch.setattr(image_workflow, "collect", lambda run: {"kept": {}})
    monkeypatch.setattr(image_workflow, "train", lambda run, shards, reader: image_run.pin(raw))
    monkeypatch.delenv("NANOGPT_API_KEY", raising=False)

    yield native

    assert not mixer.adapters and not mixer.handles


@pytest.mark.parametrize("outcome", ["zero_gain", "confirmation_refused", "passes"])
def test_public_vibe_requires_heldout_gain_before_export(native_vibe, outcome):
    def picture(prompt, seed, strength):
        effect = 255 if strength > 0 and outcome != "zero_gain" else 0
        refused = 255 if strength > 0 and outcome == "confirmation_refused" and prompt == "confirmation" else 0
        return Image.new("RGB", (256, 256), (effect, refused, 0))

    native_vibe.draw = picture
    if outcome == "passes":
        cli.main(native_vibe.args, provider=FixtureReader())
        result = read_json(native_vibe.directory / "result.json")
        assert result["ranking"]["score"] == result["confirmation"]["score"] == 1
        assert image_run.pin(native_vibe.exported)["sha256"] == image_run.pin(native_vibe.raw)["sha256"]
        assert read_json(native_vibe.exported.parent / "use.json")["alpha"] == 1 / 32
    else:
        reason = "No intact strength improved" if outcome == "zero_gain" else "failed confirmation"
        with pytest.raises(ValueError, match=reason):
            cli.main(native_vibe.args, provider=FixtureReader())
        assert not native_vibe.exported.parent.exists()
        if outcome == "confirmation_refused":
            assert read_json(native_vibe.directory / "ranking.json")["score"] == 1
            assert read_json(native_vibe.directory / "confirmation.json")["status"] == "unmeasured"


def test_public_vibe_resumes_checkpoint_screen(native_vibe, monkeypatch):
    first_seed = 19
    fallback_seed = first_seed + 104729
    native_vibe.grid["watched"] = [{"id": "watched", "neutral": "watched", "seed": first_seed}]
    watched_renders, screen_readings = [], []
    can_answer = False
    draw = native_vibe.draw
    check = image_integrity.check

    def picture(prompt, seed, strength):
        if prompt != "watched":
            return draw(prompt, seed, strength)
        assert seed in (first_seed, fallback_seed)
        seed_case = 1 if seed == first_seed else 2
        watched_renders.append((seed, strength))
        return Image.new("RGB", (256, 256), (0, int(128 * strength), seed_case))

    def judge(reader, raw_image):
        with Image.open(BytesIO(raw_image)) as image:
            _, level, seed_case = image.getpixel((0, 0))
        if not seed_case:
            return check(reader, raw_image)
        screen_readings.append((seed_case, level))
        if seed_case == 2 and level == 32:
            return {"status": "pass" if can_answer else "unmeasured"}
        return {"status": "pass" if seed_case == 2 and level == 0 else "fail"}

    def fit(run, shards, reader):
        image_training.check_checkpoint(run, reader, 112, "fixture")
        return image_run.pin(native_vibe.raw)

    native_vibe.draw = picture
    monkeypatch.setattr(image_workflow, "train", fit)
    monkeypatch.setattr(image_integrity, "check", judge)
    with pytest.raises(ValueError, match="Unmeasured native render"):
        cli.main(native_vibe.args, provider=FixtureReader())
    screen = native_vibe.directory / "fit/screens/112.json"
    assert read_json(screen)["status"] == "unmeasured"
    assert not native_vibe.exported.parent.exists()
    assert watched_renders == [
        (first_seed, 0), (fallback_seed, 0), (fallback_seed, 1.), (fallback_seed, .25), (fallback_seed, 1/32),
    ]

    screen_readings.clear()
    watched_renders.clear()
    can_answer = True
    cli.main(native_vibe.args, provider=FixtureReader())
    assert native_vibe.exported.is_file()
    assert read_json(screen)["status"] == "pass"
    assert screen_readings == [(2, 32)]
    assert not watched_renders


def test_public_vibe_resumes_only_unfinished_heldout_case(native_vibe, monkeypatch):
    native_vibe.grid["confirmation"] = [
        {"id": "z-confirmed", "neutral": "Confirmed scene", "seed": 19},
        {"id": "a-pending", "neutral": "Pending scene", "seed": 20},
    ]
    measure = image_judge.Reader.measure
    interrupted = True
    judged = []

    def judge(reader, off, on, baseline):
        on_request = read_json(Path(on["path"]).with_suffix(".json"))["request"]
        judged.append((on_request["prompt"], on_request["seed"], on_request["strength"]))
        if interrupted and on_request["prompt"] == "Pending scene":
            raise InterruptedError("judge connection interrupted")
        return measure(reader, off, on, baseline)

    monkeypatch.setattr(image_judge.Reader, "measure", judge)
    with pytest.raises(InterruptedError, match="judge connection interrupted"):
        cli.main(native_vibe.args, provider=FixtureReader())
    assert not native_vibe.exported.parent.exists()

    selection = native_vibe.directory / "qualification-selection.json"
    confirmed = native_vibe.directory / "confirmation.json"
    ranking = native_vibe.directory / "ranking.json"
    reservation = native_vibe.directory / "qualification/confirmation-cases.json"
    assert read_json(selection)["data"]["alpha"] == 1 / 32
    assert read_json(reservation)["data"]["order"] == ["z-confirmed", "a-pending"]
    assert list(read_json(confirmed)["rows"]) == ["z-confirmed"]
    pins = {path: path.read_bytes() for path in (selection, reservation, ranking)}

    def refuse_render(*args):
        pytest.fail("rerendered a reserved example")

    interrupted = False
    native_vibe.draw = refuse_render
    judged.clear()
    cli.main(native_vibe.args, provider=FixtureReader())
    assert judged == [("Pending scene", 20, 1 / 32)]
    assert all(path.read_bytes() == content for path, content in pins.items())
    assert read_json(confirmed)["status"] == "pass"
    assert image_run.pin(native_vibe.exported)["sha256"] == image_run.pin(native_vibe.raw)["sha256"]
