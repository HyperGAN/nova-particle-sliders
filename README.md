# Nova Particle Sliders

A CUDA image-slider integration for Crody's **Nova Reality AM v3.0:2.9B**.
The pinned Anima checkpoint has a 40-block transformer. Nova uses the upstream
Anima conversion mapping with the verified Nova depth, and binds each prepared
model to the original Civitai SHA-256. [Model inventory](docs/inventory.md)

## Run locally

From the Nova project directory, install the package and native dependencies.
The workspace holds the verified Anima 0.5.0 and core 0.14.3 development wheels.

```sh
pip install --find-links ../lr-work/pg0101-inventory-rollout-20261118/dist-verified '.[native]'
nova-particle-sliders download ./models/nova-source
nova-particle-sliders prepare ./models/nova-source/NovaRealityAMV30.safetensors /path/to/prepared/anima ./models/nova
nova-particle-sliders render ./models/nova 'A rain-soaked train platform at dusk, reflected tungsten lights' nova.png
```

The second argument to `prepare` is the verified Anima model directory with
the shared text encoder, tokenizers, VAE and scheduler. The original checkpoint
and prepared model can live outside the project. `inspect` checks the source
checkpoint, and `verify` checks the prepared directory. The renderer uses a
declared Diffusers flow-matching profile. Candlelit completed 256 stock EMPF
updates. RAW192 had the highest measured effect and reproduced both native
samples on a fresh CUDA load. [Training and samples](docs/inventory.md)

To use the published Candlelit adapter, add `--adapter /path/to/RAW.safetensors
--strength 1` to the render command. Use strength zero for the matched baseline.
[Download RAW192](http://100.90.104.57:8771/inventory-retune8-nova-candlelit-selected-RAW192.safetensors)
