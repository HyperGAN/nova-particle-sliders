"""Replay one of the two measured Nova Candlelit RAW192 CLABS cases."""

import argparse
from hashlib import sha256
from importlib.resources import files
import json
import os
from pathlib import Path
from zipfile import BadZipFile


PRESET_SHA256 = "0730d962f58462504b51af0fbb7d1b1af11c1bd532a13061a77843336ae6ef6d"


def load_preset():
    body = files(__package__).joinpath("candlelit_clabs_replay.json").read_bytes()
    if sha256(body).hexdigest() != PRESET_SHA256:
        raise ValueError("Use the original measured Nova CLABS preset")
    return json.loads(body)


def _configure_replay():
    # Match the native pilot's deterministic FP32 reductions and BF16 inference.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    for name in ("NVIDIA_TF32_OVERRIDE", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"):
        os.environ.pop(name, None)

    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _verify_replay(image, receipt, profile, case, gate):
    decisions = receipt["decisions"]
    fired = [item["interval"] for item in decisions if item["fired"]]
    gains = [float(index in case["fired_intervals"]) for index in range(case["eligible"])]
    strengths = [gain * profile["nominal_strength"] for gain in gains]
    if (
        receipt["activation_gate"] != gate._receipt()
        or receipt["raw_sha256"] != profile["raw_sha256"]
        or receipt["seed"] != case["seed"]
        or receipt["nominal_strength"] != profile["nominal_strength"]
        or receipt["sigmas"] != profile["sigmas"]
        or receipt["sigma_weighted_strength"] != case["sigma_weighted_strength"]
        or receipt["eligible"] != case["eligible"]
        or receipt["fired"] != len(fired)
        or fired != case["fired_intervals"]
        or [item["interval"] for item in decisions] != list(range(case["eligible"]))
        or [item["projection"] for item in decisions] != case["projections"]
        or [item["probability"] for item in decisions] != case["probabilities"]
        or [item["effective_strength"] for item in decisions] != strengths
        or receipt["step_gains"] != gains
        or receipt["effective_strengths"] != [{"candlelit": strength} for strength in strengths]
    ):
        raise ValueError("The native CLABS trace differs from the measured case")
    if image.mode != "RGB" or image.size != tuple(profile["size"]) or sha256(image.tobytes()).hexdigest() != case["rgb_sha256"]:
        raise ValueError("The finished pixels differ from the measured Nova CLABS image")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="nova-candlelit-clabs-replay", description=__doc__)
    preset = load_preset()
    parser.add_argument("model", type=Path, help="Original prepared Nova model directory")
    parser.add_argument("case", choices=preset["cases"])
    parser.add_argument("output", type=Path, help="New PNG path")
    parser.add_argument("--adapter", required=True, type=Path, help="Original Candlelit RAW192 export")
    parser.add_argument("--core-wheel", required=True, type=Path, help="Trusted runtime gate wheel from core PR #269")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)

    from .activation_gate import CORE_MODULE_SHA256, CORE_REVISION, LatentGatePlan
    from .checkpoint import digest
    from .gated_cli import _render_png

    profile = preset["profile"]
    case = preset["cases"][args.case]
    lock = args.model / "nova-lock.json"
    try:
        if digest(lock) != preset["base_lock_sha256"] or digest(args.adapter) != profile["raw_sha256"]:
            raise ValueError("Use the original prepared Nova model and Candlelit RAW192 export")
        if args.output.exists():
            raise ValueError("Use a new PNG path")
        if preset["runtime_gate"] != dict(revision=CORE_REVISION, module_sha256=CORE_MODULE_SHA256):
            raise ValueError("Use the original Nova shared gate module")
        gate = LatentGatePlan(core_wheel=args.core_wheel, seed=case["seed"], **preset["gate"])
    except (BadZipFile, OSError, TypeError, ValueError) as error:
        parser.error(str(error))

    def check(image, receipt):
        if digest(lock) != preset["base_lock_sha256"]:
            raise ValueError("Nova base lock changed during replay")
        _verify_replay(image, receipt, profile, case, gate)
        receipt.update(case=args.case, replay_preset_sha256=PRESET_SHA256, weights=profile["weights"],
                       raw_updates=profile["raw_updates"], ema_decay=profile["ema_decay"],
                       source_pixels_sha256=case["rgb_sha256"], source_png_sha256=case["png_sha256"]["clabs"],
                       matched_constant_strength=case["matched_constant_strength"])

    _configure_replay()
    _render_png(args.model, case["prompt"], args.output, adapter=args.adapter, gate=gate,
                strength=profile["nominal_strength"], seed=case["seed"], size=profile["size"][0],
                steps=profile["steps"], guidance=profile["guidance"], device=args.device, check=check)
    print(args.output)
