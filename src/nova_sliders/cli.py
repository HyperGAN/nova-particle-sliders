"""Command-line preparation and native rendering for Nova Reality AM."""
import argparse
import json
import math
from pathlib import Path

from .checkpoint import download, inspect


def main(argv=None):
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
    args = p.parse_args(argv)
    if args.command == "download":
        print(download(args.directory))
    elif args.command == "inspect":
        print(json.dumps(inspect(args.checkpoint), indent=2))
    elif args.command == "prepare":
        from .prepare import prepare
        print(prepare(args.checkpoint, args.shared_anima, args.output, args.converter_dir))
    elif args.command == "verify":
        from .prepare import verify
        print(json.dumps(verify(args.model), indent=2))
    else:
        from .runtime import NovaRuntime
        strength = (1. if args.adapter else 0.) if args.strength is None else args.strength
        if not math.isfinite(strength) or (strength != 0. and not args.adapter):
            p.error("nonzero strength requires a Nova adapter and must be finite")
        with NovaRuntime(args.model, args.device) as runtime:
            if args.adapter:
                from .training import attach_raw_export
                attach_raw_export(runtime, args.adapter)
            with runtime.mixer.scales({"candlelit": strength}):
                image = runtime.render(args.prompt, args.seed, width=args.size, height=args.size,
                                       steps=args.steps, guidance=args.guidance)
            with Path(args.output).open("xb") as stream:
                image.save(stream, format="PNG")
        print(args.output)


if __name__ == "__main__":
    main()
