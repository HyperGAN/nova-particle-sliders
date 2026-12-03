from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image
import torch
from torch import nn

from lumen_studio.particles import Mixer, ParticleAdapter
from particle_sliders_vibe import (
    image_integrity, image_run, image_training, image_workflow, read_json, write_json,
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


@pytest.mark.parametrize("outcome", ["zero_gain", "confirmation_refused", "passes", "screen_retry"])
def test_public_vibe_requires_heldout_gain_before_export(tmp_path, monkeypatch, outcome):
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
        normalization={"profile": vibe.VibeHost.raw_profile, "ema_decay": None},
        manifest_hash="a" * 64,
        step=448,
    )
    for suffix in (".engine.json", ".scoped.json"):
        write_json(raw.with_suffix(suffix), {"sha256": image_run.pin(raw)["sha256"]})

    def picture(prompt, strength):
        effect = 255 if strength > 0 and outcome != "zero_gain" else 0
        refused = 255 if strength > 0 and outcome == "confirmation_refused" and prompt == "confirmation" else 0
        return Image.new("RGB", (256, 256), (effect, refused, 0))

    runtime = SimpleNamespace(
        transformer=block, identity=identity, device=torch.device("cpu"),
        lock={"version_id": vibe.ORANGE}, mixer=mixer,
    )

    watched_renders = []
    first_seed = 19

    def render(prompt, seed, **options):
        strength = mixer.strengths.get("candlelit", 0)
        if prompt == "watched":
            assert seed in (first_seed, first_seed + 104729)
            seed_case = 1 if seed == first_seed else 2
            watched_renders.append((seed, strength))
            return Image.new("RGB", (256, 256), (0, int(128 * strength), seed_case))
        return picture(prompt, strength)

    runtime.render = render
    monkeypatch.setattr(vibe, "NovaRuntime", lambda model, checkpointing: runtime)

    splits = ("search", "ranking", "confirmation")
    grid = {s: [{"id": s, "neutral": s, "seed": i}] for i, s in enumerate(splits)}
    monkeypatch.setattr(image_run, "author_grid", lambda *args: grid)
    monkeypatch.setattr(image_workflow, "collect", lambda run: {"kept": {}})

    def fit(run, shards, reader):
        if outcome == "screen_retry":
            image_training.check_checkpoint(run, reader, 112, "fixture")
        return image_run.pin(raw)

    monkeypatch.setattr(image_workflow, "train", fit)
    monkeypatch.delenv("NANOGPT_API_KEY", raising=False)
    directory = tmp_path / "run"
    args = ["--vibe", "soft evening light", "--model", "fixture", "--output", str(directory)]
    if outcome == "screen_retry":
        grid["watched"] = [{"id": "watched", "neutral": "watched", "seed": first_seed}]
        screen_readings = []
        can_answer = False
        check = image_integrity.check

        def judge(reader, raw_image):
            with Image.open(BytesIO(raw_image)) as image:
                _, level, seed_case = image.getpixel((0, 0))
            if not seed_case:
                return check(reader, raw_image)
            screen_readings.append((seed_case, level))
            if seed_case == 2 and level == 32:
                return {"status": "pass" if can_answer else "unmeasured"}
            return {"status": "pass" if seed_case == 2 and level == 0 else "fail"}

        monkeypatch.setattr(image_integrity, "check", judge)
        with pytest.raises(ValueError, match="Unmeasured native render"):
            cli.main(args, provider=FixtureReader())
        screen = directory / "fit/screens/112.json"
        assert read_json(screen)["status"] == "unmeasured"
        assert not (directory / "slider").exists()
        fallback_seed = first_seed + 104729
        assert watched_renders == [
            (first_seed, 0), (fallback_seed, 0), (fallback_seed, 1.), (fallback_seed, .25), (fallback_seed, 1/32),
        ]
        screen_readings.clear()
        watched_renders.clear()
        can_answer = True

    if outcome in ("passes", "screen_retry"):
        cli.main(args, provider=FixtureReader())
        result = read_json(directory / "result.json")
        assert result["ranking"]["score"] == result["confirmation"]["score"] == 1
        exported = directory / "slider" / "soft-evening-light.safetensors"
        assert image_run.pin(exported)["sha256"] == image_run.pin(raw)["sha256"]
        assert read_json(exported.parent / "use.json")["alpha"] == 1 / 32
        if outcome == "screen_retry":
            assert read_json(screen)["status"] == "pass"
            assert screen_readings == [(2, 32)]
            assert not watched_renders
    else:
        reason = "No intact strength improved" if outcome == "zero_gain" else "failed confirmation"
        with pytest.raises(ValueError, match=reason):
            cli.main(args, provider=FixtureReader())
        assert not (directory / "slider").exists()
        if outcome == "confirmation_refused":
            assert read_json(directory / "ranking.json")["score"] == 1
            assert read_json(directory / "confirmation.json")["status"] == "unmeasured"
    assert not mixer.adapters and not mixer.handles
