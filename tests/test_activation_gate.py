from contextlib import contextmanager, nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
import torch

from nova_sliders.activation_gate import CORE_MODULE, CORE_REVISION, LatentGatePlan, render_gated
from nova_sliders.runtime import NovaRuntime, verify_runtime


@pytest.fixture(scope="module")
def shared_wheel():
    path = os.environ.get("NOVA_SHARED_GATE_WHEEL")
    if path is None:
        pytest.skip("Set NOVA_SHARED_GATE_WHEEL to the exact core #269 wheel")
    return Path(path)


@pytest.fixture
def runtime(shared_wheel):
    from diffusers import CosmosTransformer3DModel, FlowMatchEulerDiscreteScheduler
    from lumen_studio.particles import Mixer, ParticleAdapter

    owner = NovaRuntime.__new__(NovaRuntime)
    with torch.random.fork_rng():
        torch.manual_seed(9)
        owner.transformer = CosmosTransformer3DModel(
            in_channels=4, out_channels=4, num_attention_heads=2, attention_head_dim=32,
            num_layers=1, mlp_ratio=2, text_embed_dim=8, adaln_lora_dim=4, max_size=(2, 4, 4),
            patch_size=(1, 1, 1), extra_pos_embed_type=None,
        ).to(torch.bfloat16).eval().requires_grad_(False)
        adapter = ParticleAdapter(owner.transformer).eval().requires_grad_(False)
        for branch in adapter.branches:
            torch.nn.init.normal_(branch.up.weight, std=0.1)
    owner.device, owner.dtype = torch.device("cpu"), torch.bfloat16
    owner.scale, owner.channels = 1, 4
    owner.pipe = SimpleNamespace(scheduler=FlowMatchEulerDiscreteScheduler(shift=3.0))
    owner.mixer = Mixer(owner.transformer)
    owner.mixer.add("candlelit", adapter)
    owner.mixer.strengths = {"candlelit": 0.75}
    owner.encode = lambda prompt: torch.full((1, 2, 8), 1.0 if prompt else -1.0)
    owner.noise = lambda seed, *_: torch.randn(1, 4, 1, 2, 2,
                                              generator=torch.Generator().manual_seed(seed))
    owner.decode = lambda latent: latent
    yield owner
    owner.mixer.close()


REQUEST = dict(width=512, height=512, steps=4, guidance=5.0)


def plan(shared_wheel, method, parameter, **kwargs):
    return LatentGatePlan(core_wheel=shared_wheel, method=method, parameter=parameter,
                          calibration_sha256="a" * 64, **kwargs)


@pytest.mark.parametrize("probability,expected", [(0.0, [0.0] * 4), (1.0, [1.0] * 4),
                                                  (0.5, [1.0, 0.0, 0.0, 1.0])])
def test_native_random_exact_fixed_replay_and_cfg(runtime, shared_wheel, probability, expected):
    verify_runtime()
    received = []
    with torch.no_grad():
        handle = runtime.transformer.register_forward_pre_hook(
            lambda *_: received.append(dict(runtime.mixer.strengths)))
        try:
            receipt = {}
            adaptive = render_gated(runtime, "neutral", 31, **REQUEST,
                                    gate_plan=plan(shared_wheel, "random", probability, seed=1),
                                    schedule_receipt=receipt.update)
        finally:
            handle.remove()
    fixed = runtime.render("neutral", 31, **REQUEST, step_gains=expected)
    verify_runtime()
    assert torch.equal(adaptive, fixed)
    assert receipt["step_gains"] == expected and receipt["eligible"] == 4
    assert receipt["fired"] == sum(expected)
    assert receipt["activation_gate"]["core_revision"] == CORE_REVISION
    assert receipt["activation_gate"]["calibration_sha256"] == "a" * 64
    assert receipt["activation_gate"]["parameter"] == probability
    assert receipt["sigma_weighted_strength"] == pytest.approx(sum(
        gain * 0.75 * (upper - lower)
        for gain, upper, lower in zip(expected, receipt["sigmas"], receipt["sigmas"][1:])
    ))
    assert received[::2] == [{"candlelit": 0.75 * value} for value in expected]
    assert received[1::2] == [{}] * 4
    with runtime.mixer.scales({"candlelit": 0.75 if probability else 0.0}):
        baseline = runtime.render("neutral", 31, **REQUEST)
    if probability in (0.0, 1.0):
        assert torch.equal(adaptive, baseline)
    assert runtime.mixer.strengths == {"candlelit": 0.75}


def test_cfp_reads_live_bf16_input_and_replays(runtime, shared_wheel):
    direction = [1.0, 0.0, 0.0, 0.0]
    values = []

    def record(_module, _args, kwargs):
        values.append(float(kwargs["hidden_states"].mean(dim=(0, 2, 3, 4), dtype=torch.float32)[0]))

    hook = runtime.transformer.register_forward_pre_hook(record, with_kwargs=True)
    try:
        receipt = {}
        gated = render_gated(runtime, "neutral", 31, **REQUEST,
                             gate_plan=plan(shared_wheel, "cfp", 0.0, direction=direction),
                             schedule_receipt=receipt.update)
    finally:
        hook.remove()
    assert len(set(values[::2])) > 1
    assert [row["projection"] for row in receipt["decisions"]] == values[::2]
    replay = runtime.render("neutral", 31, **REQUEST, step_gains=receipt["step_gains"])
    assert torch.equal(gated, replay)


def test_clabs_restarts_per_request_on_cfg_one(runtime, shared_wheel):
    settings = dict(mean=0., std=1., epsilon=.001, setpoint=.1, proportional_gain=.3,
                    integral_gain=.2, beta=.2)
    gate = plan(shared_wheel, "clabs", .5, direction=[1., 0., 0., 0.], seed=7, clabs=settings)
    one = dict(REQUEST, guidance=1.0)
    receipts = [{}, {}]
    first, second = [render_gated(runtime, "neutral", 31, **one, gate_plan=gate, schedule_receipt=receipt.update)
                     for receipt in receipts]
    assert torch.equal(first, second)
    assert receipts[0] == receipts[1]
    assert receipts[0]["activation_gate"]["clabs"] == settings
    assert receipts[0]["eligible"] == 4


def test_hooks_and_adapter_scope_restore_after_failure(runtime, shared_wheel):
    def failure(*_):
        raise RuntimeError("native forward failed")

    runtime.predict = failure
    original_scheduler = runtime.scheduler
    with pytest.raises(RuntimeError, match="native forward failed"):
        render_gated(runtime, "neutral", 31, **REQUEST, gate_plan=plan(shared_wheel, "random", 0.0, seed=1))
    assert runtime.predict is failure
    assert runtime.scheduler == original_scheduler
    assert runtime.mixer.strengths == {"candlelit": 0.75}


def test_refuses_tampered_shared_module(tmp_path):
    wheel = tmp_path / "tampered.whl"
    with ZipFile(wheel, "w") as archive:
        archive.writestr(CORE_MODULE, b"raise SystemExit('unverified source executed')\n")
    with pytest.raises(ValueError, match="exact shared module"):
        plan(wheel, "random", 0.5, seed=1)


def test_cli_writes_replay_receipt(monkeypatch, tmp_path, shared_wheel):
    from PIL import Image
    from nova_sliders import activation_gate, gated_cli, runtime as runtime_module, training
    from nova_sliders.checkpoint import digest

    raw = tmp_path / "saved-raw.safetensors"
    raw.write_bytes(b"fixture RAW identity")
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(dict(method="random", parameter=0.5, seed=4,
                                         calibration_sha256="b" * 64)))
    output = tmp_path / "image.png"

    @contextmanager
    def native(model, device):
        assert (model, device) == ("prepared", "cuda:0")
        yield SimpleNamespace(mixer=SimpleNamespace(scales=lambda _: nullcontext()))

    def attach(_runtime, path):
        assert path == raw

    def render(_runtime, prompt, seed, *, width, height, steps, guidance, gate_plan, schedule_receipt):
        assert (prompt, seed, width, height, steps, guidance) == ("neutral", 31, 512, 512, 24, 5.0)
        assert gate_plan._receipt()["calibration_sha256"] == "b" * 64
        schedule_receipt({"step_gains": [0.0, 1.0]})
        return Image.new("RGB", (2, 2))

    monkeypatch.setattr(runtime_module, "NovaRuntime", native)
    monkeypatch.setattr(training, "attach_raw_export", attach)
    monkeypatch.setattr(activation_gate, "render_gated", render)
    gated_cli.main(["prepared", "neutral", str(output), "--adapter", str(raw), "--gate-plan", str(plan_path),
                    "--core-wheel", str(shared_wheel), "--strength", "1", "--seed", "31", "--size", "512",
                    "--steps", "24", "--guidance", "5"])
    with Image.open(output) as image:
        receipt = json.loads(image.info["nova_strength_schedule"])
    assert receipt["step_gains"] == [0.0, 1.0]
    assert receipt["raw_sha256"] == digest(raw)


def test_measured_clabs_replays_each_archived_projection(shared_wheel):
    from nova_sliders.measured_clabs import load_preset

    preset = load_preset()
    assert preset["gate"]["parameter"] == 0.12387705274101016
    assert preset["calibration"]["usage"] == {"fired": 48, "eligible": 96}
    assert preset["profile"]["ema_decay"] is None and preset["heldout"]["byte_identical_to_cfp"]
    assert len(preset["gate"]["direction"]) == 16
    assert [case["seed"] for case in preset["cases"].values()] == [31, 43]
    for case in preset["cases"].values():
        fitted = LatentGatePlan(core_wheel=shared_wheel, seed=case["seed"], **preset["gate"])
        gate = fitted._gate()
        decisions = [gate.step(projection) for projection in case["projections"]]
        assert [choice.probability for choice in decisions] == case["probabilities"]
        assert [idx for idx, item in enumerate(decisions) if item.fired] == case["fired_intervals"] == [0]
        assert gate.usage.fired == 1 and gate.usage.eligible == case["eligible"] == 24
        sigmas = preset["profile"]["sigmas"]
        dose = sum(preset["profile"]["nominal_strength"] * (sigmas[i] - sigmas[i + 1])
                   for i in case["fired_intervals"])
        assert dose == case["sigma_weighted_strength"] == case["matched_constant_strength"]


@pytest.mark.parametrize("changed", [None, "projection", "pixels"])
def test_measured_clabs_cli_checks_trace_before_writing(monkeypatch, tmp_path, shared_wheel, changed):
    from PIL import Image
    from nova_sliders import activation_gate, measured_clabs, runtime as runtime_module, training
    from nova_sliders.checkpoint import digest

    preset = measured_clabs.load_preset()
    case = preset["cases"]["workshop-dev"]
    profile = preset["profile"]
    image = Image.new("RGB", (512, 512), color="black")
    case["rgb_sha256"] = sha256(image.tobytes()).hexdigest()
    lock = tmp_path / "nova-lock.json"
    lock.write_bytes(b"fixture lock identity")
    raw = tmp_path / "raw.safetensors"
    raw.write_bytes(b"fixture RAW identity")
    preset["base_lock_sha256"] = digest(lock)
    profile["raw_sha256"] = digest(raw)
    output = tmp_path / "image.png"

    @contextmanager
    def resident(model, device):
        assert model == tmp_path and device == "cuda:0"
        yield SimpleNamespace(mixer=SimpleNamespace(scales=lambda _: nullcontext()))

    def attach(_runtime, path):
        assert path == raw

    def render(_runtime, prompt, seed, *, width, height, steps, guidance, gate_plan, schedule_receipt):
        assert (prompt, seed, width, height, steps, guidance) == (case["prompt"], 31, 512, 512, 24, 5)
        gate_meta = gate_plan._receipt()
        assert gate_meta["seed"] == seed
        assert gate_meta["direction"] == torch.tensor(preset["gate"]["direction"], dtype=torch.float32).tolist()
        gate = gate_plan._gate()
        timeline = []
        for index, projection in enumerate(case["projections"]):
            result = gate.step(projection)
            timeline.append(dict(interval=index, projection=projection, probability=result.probability,
                                 fired=result.fired, effective_strength=float(result.fired)))
        gains = [d["effective_strength"] for d in timeline]
        if changed == "projection":
            timeline[-1]["projection"] += 1
        schedule_receipt(dict(activation_gate=gate_meta, nominal_strength=1., sigmas=profile["sigmas"],
            decisions=timeline, step_gains=gains, effective_strengths=[{"candlelit": gain} for gain in gains],
            eligible=24, fired=1, sigma_weighted_strength=case["sigma_weighted_strength"]))
        return Image.new("RGB", (512, 512), color="white") if changed == "pixels" else image

    monkeypatch.setattr(measured_clabs, "load_preset", lambda: preset)
    monkeypatch.setattr(measured_clabs, "_configure_replay", lambda: None)
    monkeypatch.setattr(runtime_module, "NovaRuntime", resident)
    monkeypatch.setattr(training, "attach_raw_export", attach)
    monkeypatch.setattr(activation_gate, "render_gated", render)
    argv = [str(tmp_path), "workshop-dev", str(output), "--adapter", str(raw), "--core-wheel", str(shared_wheel)]
    if changed:
        with pytest.raises(ValueError, match="native CLABS trace|finished pixels"):
            measured_clabs.main(argv)
        assert not output.exists()
        return
    measured_clabs.main(argv)
    with Image.open(output) as result:
        receipt = json.loads(result.info["nova_strength_schedule"])
    assert receipt["case"] == "workshop-dev" and receipt["raw_updates"] == 192
    assert receipt["ema_decay"] is None and receipt["weights"] == "raw"
    assert receipt["source_pixels_sha256"] == case["rgb_sha256"]
