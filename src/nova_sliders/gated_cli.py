"""Render an opt-in calibrated Nova gate with the original native runtime."""

import argparse
import json
from math import isfinite
from pathlib import Path
from zipfile import BadZipFile


def _render_png(model, prompt, output, *, adapter, gate, strength, seed, size, steps, guidance, device, check=None):
    from .activation_gate import render_gated
    from .checkpoint import digest
    from .runtime import NovaRuntime
    from .training import attach_raw_export
    from PIL.PngImagePlugin import PngInfo

    raw_sha256 = digest(adapter)
    receipt = dict(raw_sha256=raw_sha256, seed=seed, guidance=guidance, width=size, height=size, steps=steps)
    with NovaRuntime(model, device) as runtime:
        attach_raw_export(runtime, adapter)
        if digest(adapter) != raw_sha256:
            raise ValueError("Nova RAW changed during loading")
        with runtime.mixer.scales({"candlelit": strength}):
            image = render_gated(runtime, prompt, seed, width=size, height=size, steps=steps, guidance=guidance,
                                 gate_plan=gate, schedule_receipt=receipt.update)
    if check is not None:
        check(image, receipt)
    metadata = PngInfo()
    metadata.add_text("nova_strength_schedule", json.dumps(receipt, allow_nan=False))
    with output.open("xb") as stream:
        image.save(stream, format="PNG", pnginfo=metadata)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="nova-gated-render", description=__doc__)
    parser.add_argument("model")
    parser.add_argument("prompt")
    parser.add_argument("output", type=Path)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--gate-plan", required=True, type=Path, help="JSON settings from a Nova calibration run")
    parser.add_argument("--core-wheel", required=True, type=Path, help="trusted wheel built from core PR #269")
    parser.add_argument("--strength", required=True, type=float)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--size", required=True, type=int)
    parser.add_argument("--steps", required=True, type=int)
    parser.add_argument("--guidance", required=True, type=float)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    if not isfinite(args.strength) or args.strength == 0:
        parser.error("provide the finite nonzero RAW strength used in calibration")
    if not isfinite(args.guidance) or args.guidance < 1 or not 1 <= args.steps <= 100:
        parser.error("provide valid native guidance and step count")
    if args.size % 16 or not 512 <= args.size <= 1536:
        parser.error("provide a native size of 512–1536 pixels divisible by 16")

    from .activation_gate import LatentGatePlan

    try:
        plan = LatentGatePlan(core_wheel=args.core_wheel, **json.loads(args.gate_plan.read_text()))
    except (BadZipFile, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    _render_png(args.model, args.prompt, args.output, adapter=args.adapter, gate=plan, strength=args.strength,
                seed=args.seed, size=args.size, steps=args.steps, guidance=args.guidance, device=args.device)
    print(args.output)
