# Nova Particle Sliders inventory

| Field | Verified value |
| --- | --- |
| Checkpoint | Nova Reality AM v3.0:2.9B by Crody |
| Base family | Anima, with 40 diffusion blocks and six text-conditioner blocks |
| Civitai IDs | Model 2717940, version 3475817, file 3380944 |
| Format | BF16 SafeTensors, 925 tensors and 2,921,547,264 parameters |
| SHA-256 | `3a0d8949ed745f74c906e86d5755fd74cf4eee74a19623ee97b6c81930bdb232` |
| Native runtime | CUDA, 16-channel Anima image latents, Diffusers flow-matching Euler with shift 3 |
| Default readout profile | 512 × 512, 24 steps, guidance 5 |
| Fresh training target | ParticleGAN 0.11.1 EMPF, raw weights, one regularizer call per update |
| Current campaign | One Candlelit control trained for 256 updates. Both matched pairs passed integrity at all four checkpoints. RAW192 led the comparison |

Nova uses its own transformer and text conditioner. It reuses Anima's verified
Qwen3 encoder, tokenizers and VAE. The model identity records the exact Nova
checkpoint hash so each run can bind the correct base.

The first screen used Candlelit with two fixed development cases and public
EMPF rates of G 0.012, D 0.018 and bank 0.03 at center. Several original
settings produced broken workshop images. Two lower-generator trials completed
eight updates each and passed both native image checks. G 0.0001875 led with
mean Candlelit gain +0.00329, with D 0.018 and bank 0.03. [Lower-rate comparison](http://100.90.104.57:8771/inventory-retune8-nova-lower-g-v1.html)

The selected rate trained through 256 updates. Each checkpoint used the same
two neutral images and equal weighting across the matched cases.

| Update | Mean Candlelit gain | Native image integrity |
| --- | ---: | --- |
| 64 | +0.00579 | Both pairs passed |
| 128 | +0.00692 | Both pairs passed |
| 192 | +0.00777 | Both pairs passed |
| 256 | +0.00763 | Both pairs passed |

RAW192 had the highest measured effect. A fresh CUDA process reproduced both
selected PNGs byte for byte. [RAW192 samples](http://100.90.104.57:8771/inventory-retune8-nova-candlelit-q0192-v1.html) · [Download RAW192](http://100.90.104.57:8771/inventory-retune8-nova-candlelit-selected-RAW192.safetensors) · [RAW256 samples](http://100.90.104.57:8771/inventory-retune8-nova-candlelit-q0256-v1.html) · [Download RAW256](http://100.90.104.57:8771/inventory-retune8-nova-candlelit-q0256-v1-RAW256.safetensors)

The checkpoint comes from its publisher and lives in a model cache outside the
source repository. [Publisher model](https://civitai.red/models/2717940/nova-reality-am?modelVersionId=3475817) ·
[Version metadata](https://civitai.red/api/v1/model-versions/3475817) ·
[Memory](../MEMORY.md) · [Workspace inventory](../../docs/inventory.md)

[Native baseline gallery](http://100.90.104.57:8771/inventory-retune8-nova-v1.html). The guarded baseline and teacher run peaked at 8,636 MiB GPU memory.
