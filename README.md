# Nova Particle Sliders

A CUDA image-slider integration for Crody's **Nova Reality AM v3.0:2.9B** and **Nova Orange AM v6.0:2.9B**.
The pinned Anima checkpoint has a 40-block transformer. Nova uses the upstream
Anima conversion mapping with the verified Nova depth, and binds each prepared
model to the original Civitai SHA-256. [Model inventory](docs/inventory.md)

## Run locally

From the Nova project directory, install the package and native dependencies.

```sh
pip install --find-links vendor '.[native]'
nova-particle-sliders download ./models/nova-source
nova-particle-sliders prepare ./models/nova-source/NovaRealityAMV30.safetensors /path/to/prepared/anima ./models/nova
nova-particle-sliders render ./models/nova 'A rain-soaked train platform at dusk, reflected tungsten lights' nova.png
```

Fresh Nova Reality and Nova Orange fits use Vibe's paired-up-v2 export
before final screening and strength selection. The inference adapter's
`.export-v2.json` receipt records whether calibration changed the weights.
Keep the adapter and receipt together for replay or distillation. Existing
unmarked fits retain their recorded delivery behavior.

Fresh Vibe fits use `particle-joint2-r16-v1`, the current leaderboard winner, on core 0.18.1
and ParticleGAN 0.18.1 for both prepared Nova releases. Pass the
prepared directory to `nova-particle-sliders --vibe "your effect" --model
/path/to/prepared/nova --output ./run`. The stock unified_v20 `Joint2Game` uses
one 256×4 bank and one shared width-384 mixing net for the rank-16 Q/K/V/O
branches, and the joint2 critic `0.5 * (J(c, t, n) - J(t, c, n))` on native
velocity fields at sigma 0.15. Each export carries the model identity and
training formulation. Archived `anima-2b-v2` (cycle28) RAWs still load.
Tests exercise Tiny Nova CPU updates, FULL resume, and RAW replay for both
profiles. The pretrained Orange run below predates the joint2 port and used
the cycle28 profile. A pretrained Orange fit reproduced its
trained velocity after RAW reload. One held-out field moved farther from
its teacher at full positive strength after one update, from 0.00324 MSE to
0.68706. Visual effect quality remains unmeasured.
[Native Orange run and initial failure](docs/nova-orange-cycle28-native.json).
The current renderer also reopens RAW from the original paired release. To
continue a source-bound FULL saved by that release, install its [original
checkpoint backend](https://github.com/HyperGAN/nova-particle-sliders/tree/c1a7590fbbbb4e0b973932d95773109e586c1406)
with the native extra. Use a separate `.[native-legacy]` environment to
reproduce archived 0.16.0 fits.

The second argument to `prepare` is the verified Anima model directory with
the shared text encoder, tokenizers, VAE and scheduler. The original checkpoint
and prepared model can live outside the project. `inspect` checks the source
checkpoint, and `verify` checks the prepared directory. The renderer uses a
declared Diffusers flow-matching profile. Candlelit completed 256 stock EMPF
updates. RAW192 had the highest measured effect and reproduced both native
samples on a fresh CUDA load. [Training and samples](docs/inventory.md)

### Nova Orange AM v6.0

Use the Orange release selector for the download and conversion. The prepared
directory carries its own base identity. Both versions use the same verified
Anima text encoder, VAE and tokenizers. [Publisher version](https://civitai.com/models/2606801/nova-orange-am?modelVersionId=3471337)

```sh
nova-particle-sliders download ./models/orange-source --release orange-v6
nova-particle-sliders prepare ./models/orange-source/NovaOrangeAMV60.safetensors /path/to/prepared/anima ./models/orange --release orange-v6
nova-particle-sliders render ./models/orange 'anime illustration, portrait of an adult astronomer with a brass telescope, sunset sky' astronomer.png --seed 109
```

The November 27 trial rendered three matched 512 px cases on the native 24-step
Euler profile at CFG 5. Orange drew a cel-shaded astronomer. Reality drew a
photographic portrait. Orange's workshop had a wide black border. The released
Candlelit RAW192 adapter belongs to Reality. [Matched images](docs/nova-comparison.jpg)

The historical EMPF training course used ParticleGAN 0.11.1 and a distinct deterministic
seed namespace for fresh initialization. It kept the host's initialization
scales, zero-output LoRA, and exact saved state. Resume a historical FULL
checkpoint with its original source environment. The current renderer opens
compatible historical RAW adapters with their original metadata.

To use the published Candlelit adapter, add `--adapter /path/to/RAW.safetensors
--strength 1` to the render command. Use strength zero for the matched baseline.
[Download RAW192](http://100.90.104.57:8771/inventory-retune8-nova-candlelit-selected-RAW192.safetensors)

Pass `--step-gains` as a JSON list of nonnegative multipliers to apply a
scheduled RAW strength. The list must have one gain per `--steps` interval.
The PNG records the resolved gains and native sigmas. Resolve early and late
gains on Nova's shifted noise grid and keep guidance and the seed fixed.
[Scheduled strength guide](https://github.com/HyperGAN/particle-sliders/blob/main/docs/strength-schedules.md)

For Candlelit RAW192 on the native 512 px, 24-step, CFG 5 profile, late-heavy
strength scored +0.00811 across two matched cases. Early-heavy scored +0.00808
and constant scored +0.00777 at the same nominal strength budget. All four
scheduled images passed the separate catastrophic-output check.

## Merge a rack

Install the product with `.[native,merge]` alongside the core CLI. Merge native
RAW checkpoints from the same prepared Nova release using signed strengths.

```sh
particle-slider merge --model nova-reality-am-v3 \
  --slider first.safetensors 1 --slider second.safetensors -0.375 \
  --out nova-blend.safetensors
nova-particle-sliders render ./models/nova 'A rain-soaked platform at dusk' blend.png \
  --adapter nova-blend.safetensors --strength 1
```

For Orange use `nova-orange-am-v6` and Orange checkpoints. The single file
preserves each source's particle cloud and router, including nested blends.
The regular renderer applies the outer strength and any step gains to the
whole blend. At zero the native mixer returns the base output. Storage
deduplicates identical native files. Distinct RAW checkpoints retain their
original size and precision.

The published Reality Candlelit RAW192 and RAW256 at 1 and −0.375 matched
the original rack exactly on all 320 projections. On the native 512 px,
eight-step Euler render at seed 111, the saved file replayed identical pixels
at strength one and the baseline at zero. Orange uses its own base identity.

## Calibrated live gating

`nova-gated-render` uses the native Nova scheduler and reads the live latent
before the conditional denoiser applies the saved Candlelit RAW edit. Each
positive-width Euler interval gets one shared CFP, CLABS, or matched-random
decision. The unconditioned CFG call runs at zero adapter strength. A fired
interval uses the explicit nominal `--strength` from calibration. The saved PNG
records the native sigmas, gate settings, calibration and RAW hashes, per-step
decisions and strengths, and sigma-weighted strength. Replay `step_gains`
through the existing `nova-particle-sliders render --step-gains` entry point.

Build a trusted wheel at the [merged shared core revision](https://github.com/HyperGAN/particle-sliders/commit/b1f780decc516808cfd3019d5e5b674457161f86)
to supply via `--core-wheel`. Nova verifies the steering module inside it and
keeps the original installed native dependency pins. For example, build the
wheel separately from the Nova install with this command.

```sh
pip wheel --no-deps --wheel-dir ./gate-wheels 'particle-sliders-core @ git+https://github.com/HyperGAN/particle-sliders.git@b1f780decc516808cfd3019d5e5b674457161f86#subdirectory=packages/particle-sliders-core'
```

Use `--gate-plan` with a JSON file recording `method`, `parameter` and
`calibration_sha256`. The parameter is the fitted CFP threshold, fitted CLABS
bias, or matched random firing rate. CFP and CLABS also take an explicit unit
`direction` in the native latent channel space. The observed activation is the
FP32 channel mean after the same dtype cast used by the native transformer.
CLABS requires `clabs` with `mean`, `std`, `epsilon`, `setpoint`,
`proportional_gain`, `integral_gain` and `beta`. CLABS and random require an
explicit `seed`. Pass the calibrated render size, guidance, nominal strength,
and step count explicitly on the command line. Python callers can use
`nova_sliders.activation_gate.render_gated` on a request-owned `NovaRuntime`
with the strict RAW adapter attached. Set `NOVA_SHARED_GATE_WHEEL` to the
same wheel path when running the native CPU fixture tests.

For Candlelit RAW192, reuse the archived workshop seed 31 and hall seed 43
controls to verify OFF and fixed replay at 512 px, 24 steps and CFG 5. Those
cases have already been inspected for the fixed schedule. Fit the direction on
separate paired Candlelit and neutral Nova trajectories from the locked native
sampler. Use a second, prompt-and-seed-disjoint set to set the gate budget on
active rollouts, and reserve fresh matched cases for evaluation. Cached teacher
velocities at a shared neutral latent cannot supply the two trajectories.
Report equal-case Candlelit ON minus OFF and the separate catastrophic-output
check against matched constant and random controls.
[Shared calibration and controls](https://github.com/HyperGAN/particle-sliders/blob/b1f780decc516808cfd3019d5e5b674457161f86/docs/strength-schedules.md#activation-dependent-steering)

### Candlelit RAW192 exploratory CFP result

The fit used two Nova prompt pairs, each with a positive and neutral trajectory.
Four of the paper’s ten selected features had positive contrast and six were
unused zero-contrast ties. The fitted CFP threshold fired on 48 of 96 active
calibration intervals across four Warm Amber prompts transferred from Krea2
and encoded by Nova. It fired twice in 48 held-out intervals across workshop
and hall.

| Allocation | Mean finished-image gain over OFF | Own sigma-dose-matched constant |
| --- | ---: | ---: |
| CFP | +0.003063 | +0.000251 |
| Random | +0.005997 | +0.006483 |

CFP beat its exact-dose constant on both cases. The archived full-strength
constant averaged +0.007773 at its higher sigma dose. Both archived OFFs
reproduced byte for byte, and all eight new images passed the independent
categorical check. The small fit and large difference in firing rate between
panels limit this result to the tested cases. The fixed profile remains the
documented Candlelit recommendation.
[Exact calibration, doses and per-case evidence](docs/candlelit-cfp-transfer-study.json) ·
[Replay the measured CFP pilot](docs/candlelit-cfp-replay.md)

### Candlelit RAW192 CLABS replay

The CLABS bias was measured at 48 firings in 96 calibration intervals. The
two held-out requests each fired once in 24 intervals and reproduced the
CFP pilot PNGs byte for byte. CLABS averaged +0.003063 over OFF and +0.002811
over the dose-matched constant. The replay command checks the saved RAW,
native sampler, live gate trace, and finished RGB pixels.
[Run the measured CLABS replay](docs/candlelit-clabs-replay.md)


### Train a visual effect slider

Provide a phrase such as `soft evening light` or `pirate captain`. The trainer
compares three treatments per teaching scene and checks the effect, structure
and consistency with the unedited image. The trainer keeps qualified pairs and
adds new scenes until 16 distinct scenes qualify. It captures the full response
field on both native trajectories and checks rendered images during the
448-update EMPF fit.

```sh
nova-particle-sliders --vibe "soft evening light" --measure
```

The native model defaults to `/mnt/nvme/sliders/model-cache/nova-orange-am-v6/diffusers`.
Set `NOVA_ORANGE_MODEL` or pass `--model` to override it. The default prompt
writer and image judges use `NANOGPT_API_KEY`. Python callers can pass their
run-scoped provider to `nova_sliders.cli.main(argv, provider=provider)`.
Repeating the command resumes the same output directory. Resuming a character-v1 run starts the new workflow
in its `scene-v2/` subdirectory.

If a checkpoint screen has an inconclusive structure reading, the retry uses
the saved OFF and ON images at their original seed and retries the missing
reading. A measured screen that failed every strength stays failed.

Strength search uses four matched scenes. An edit must improve on its baseline
and pass the eight-scene ranking and sixteen-scene confirmation panels before
the trainer writes `slider/`. The trainer saves the RAW and chosen strength
before qualification. Each panel saves its ordered cases and OFF images
before rendering ON. Resume uses that evidence and completes only missing
readings. The `--measure` option prints the panel scores.
The export includes RAW weights, provenance sidecars, the selected strength in
`use.json` and twelve matched samples in `samples.jpg`. Open `teachers.html`
in the run directory to inspect the candidate images and selections.

The vendored image workflow was built from
[particle-sliders at b71e407](https://github.com/HyperGAN/particle-sliders/tree/b71e407b709ee721b894dbe562d498f1c7bc63f3/packages/particle-sliders-vibe).

The earlier character-only workflow trained Pirate Captain on 24 qualified pairs. Strength 1.6875 worked on six of eight ranking characters and five of sixteen held-out confirmation scenes. The structure check passed 21 of the 24 edits and left three uncertain. [Labeled OFF/ON samples](docs/pirate-captain-448/samples.jpg) · [Measured scores](docs/pirate-captain-448/measurement.json)
