# Replay the Nova Candlelit RAW192 CFP pilot

The two archived cases use the original Nova BF16 model, 512-pixel images,
24 shifted Euler intervals, and the saved Candlelit RAW192 adapter.
CFP averaged +0.003063 over OFF and +0.002811 over its equal-dose constant.
The original higher-dose nominal constant averaged +0.007773 over OFF.
The CFP threshold was calibrated on four separate transfer cases and fired
once in each of the two held-out requests. This replay covers that pilot.
[Calibration and finished-image evidence](candlelit-cfp-transfer-study.json)

Run from the repository root with the measured Nova runtime installed.
Supply `model_dir` for the original prepared model, `raw_path` for the
original RAW192 export, and `core_269_wheel` for the shared steering wheel.
Set `case_id` to `workshop-dev` or `hall-dev` and `output` to a fresh
PNG path. The command uses the same resident RAW binding as
`nova-gated-render` and reads its threshold, direction, nominal strength
and sampler settings from the saved evidence.

```python
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image

def sha256(path):
    with Path(path).open("rb") as source:
        return file_digest(source, "sha256").hexdigest()

study_path = Path("docs/candlelit-cfp-transfer-study.json")
replay = json.loads(Path("docs/candlelit-cfp-replay-cases.json").read_text())
if sha256(study_path) != replay["study_sha256"]:
    raise ValueError("Use the original Nova pilot evidence")
if (
    sha256(Path(model_dir) / "nova-lock.json") != replay["base_lock_sha256"]
    or sha256(raw_path) != replay["raw_sha256"]
):
    raise ValueError("Use the original Nova base lock and RAW192 export")

study = json.loads(study_path.read_text())
case = replay["cases"][case_id]
profile = study["profile"]
width, height = profile["size"]
if width != height or Path(output).exists():
    raise ValueError("Use the measured square sampler geometry and a fresh output path")
gate = {
    "method": "cfp",
    "parameter": study["calibration"]["parameter"],
    "direction": study["fit"]["direction"],
    "calibration_sha256": study["sha256"]["calibration"],
}
with TemporaryDirectory(prefix="nova-cfp-") as folder:
    plan = Path(folder) / "gate.json"
    plan.write_text(json.dumps(gate))
    subprocess.run([
        "nova-gated-render", str(model_dir), case["prompt"], str(output),
        "--adapter", str(raw_path), "--gate-plan", str(plan),
        "--core-wheel", str(core_269_wheel), "--strength", str(profile["nominal_strength"]),
        "--seed", str(case["seed"]), "--size", str(width), "--steps", str(profile["steps"]),
        "--guidance", str(profile["guidance"]),
    ], check=True)

with Image.open(output) as image:
    trace = json.loads(image.info["nova_strength_schedule"])
if (
    trace["raw_sha256"] != replay["raw_sha256"]
    or trace["sigmas"] != profile["sigmas"]
    or trace["step_gains"] != case["step_gains"]
    or trace["sigma_weighted_strength"] != case["sigma_weighted_strength"]
):
    raise ValueError("The output trace differs from the measured Nova pilot")
```

The fixed timing profile is the documented recommendation for Candlelit
RAW192. The CFP example preserves the measured transfer-pilot settings.
