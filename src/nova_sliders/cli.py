"""Command-line preparation and native rendering for Nova Reality AM and Orange AM."""
import argparse
import json
import math
from pathlib import Path

from .checkpoint import RELEASES, download, inspect


def main(argv=None, *, provider=None):
    import sys
    argv = sys.argv[1:] if argv is None else list(argv)
    if any(arg == "--vibe" or arg.startswith("--vibe=") for arg in argv):
        from particle_sliders_vibe.image_cli import entry

        def host(model):
            from .vibe import VibeHost
            return VibeHost(model)

        return entry(
            argv,
            product="nova-particle-sliders",
            env_model="NOVA_ORANGE_MODEL",
            default_model="/mnt/nvme/sliders/model-cache/nova-orange-am-v6/diffusers",
            host_factory=host,
            provider=provider,
        )
    p = argparse.ArgumentParser(prog="nova-particle-sliders", description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("download", help="download and verify the pinned Civitai version")
    fetch.add_argument("directory")
    info = commands.add_parser("inspect", help="verify the source checkpoint and report its tensor layout")
    info.add_argument("checkpoint")
    prep = commands.add_parser("prepare", help="convert Nova using verified shared Anima assets")
    prep.add_argument("checkpoint")
    prep.add_argument("shared_anima")
    prep.add_argument("output")
    prep.add_argument("--converter-dir")
    check = commands.add_parser("verify", help="verify every prepared model file")
    check.add_argument("model")
    draw = commands.add_parser("render", help="render on a CUDA device using the prepared Nova checkpoint")
    draw.add_argument("model")
    draw.add_argument("prompt")
    draw.add_argument("output")
    draw.add_argument("--device", default="cuda:0")
    draw.add_argument("--seed", type=int, default=31)
    draw.add_argument("--size", type=int, default=512)
    draw.add_argument("--steps", type=int, default=24)
    draw.add_argument("--guidance", type=float, default=5.0)
    draw.add_argument("--adapter", help="a raw Nova adapter exported as SafeTensors")
    draw.add_argument("--strength", type=float)
    draw.add_argument("--step-gains", help="JSON list of per-step adapter strength multipliers")
    for command in (fetch, info, prep):
        command.add_argument("--release", choices=RELEASES, default="reality-v3")
    p.epilog = 'Train a visual effect slider with --vibe "pirate captain". Use --vibe PHRASE --help for its options.'
    args = p.parse_args(argv)
    if args.command == "download":
        print(download(args.directory, RELEASES[args.release]))
    elif args.command == "inspect":
        print(json.dumps(inspect(args.checkpoint, RELEASES[args.release]), indent=2))
    elif args.command == "prepare":
        from .prepare import prepare
        print(prepare(args.checkpoint, args.shared_anima, args.output, args.converter_dir, version_id=RELEASES[args.release]))
    elif args.command == "verify":
        from .prepare import verify
        print(json.dumps(verify(args.model), indent=2))
    else:
        from .runtime import NovaRuntime, validate_step_gains
        strength = (1. if args.adapter else 0.) if args.strength is None else args.strength
        if not math.isfinite(strength) or (strength != 0. and not args.adapter):
            p.error("nonzero strength requires a Nova adapter and must be finite")
        gains = None
        if args.step_gains is not None:
            if not args.adapter:
                p.error("step gains require a Nova RAW adapter")
            try:
                gains = validate_step_gains(json.loads(args.step_gains), args.steps)
                if any(not math.isfinite(strength * gain) for gain in gains):
                    raise ValueError("Nova effective strengths must be finite")
            except ValueError as error:
                p.error(str(error))
        with NovaRuntime(args.model, args.device) as runtime:
            if args.adapter:
                from .training import attach_raw_export
                attach_raw_export(runtime, args.adapter)
            receipt = {}
            with runtime.mixer.scales({"candlelit": strength}):
                image = runtime.render(args.prompt, args.seed, width=args.size, height=args.size,
                                       steps=args.steps, guidance=args.guidance, step_gains=gains,
                                       schedule_receipt=receipt.update)
            save_options = {}
            if gains is not None:
                from PIL.PngImagePlugin import PngInfo
                metadata = PngInfo()
                metadata.add_text("nova_strength_schedule", json.dumps(receipt, allow_nan=False))
                save_options["pnginfo"] = metadata
            with Path(args.output).open("xb") as stream:
                image.save(stream, format="PNG", **save_options)
        print(args.output)


if __name__ == "__main__":
    main()
