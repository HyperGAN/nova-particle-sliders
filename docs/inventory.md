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
| Training target | ParticleGAN 0.10.1 EMPF, raw weights, one regularizer call per update |
| Current campaign | Two CUDA baseline images and eight native teacher fields verified. Seven eight-update LR trials are queued across two guarded workers |

Nova uses its own transformer and text conditioner. It reuses Anima's verified
Qwen3 encoder, tokenizers and VAE. The model identity records the exact Nova
checkpoint hash so each run can bind the correct base.

The first screen uses Candlelit with two fixed development cases. The center
uses the public EMPF recipe at G 0.012, D 0.018 and bank 0.03. Six trials halve
or double one rate at a time. Each trial uses eight updates, a regularizer on
every update, and raw weights. The inventory-wide result report tracks
qualified image integrity and matched Candlelit intensity.

The checkpoint comes from its publisher and lives in a model cache outside the
source repository. [Publisher model](https://civitai.red/models/2717940/nova-reality-am?modelVersionId=3475817) ·
[Version metadata](https://civitai.red/api/v1/model-versions/3475817) ·
[Memory](../MEMORY.md) · [Workspace inventory](../../docs/inventory.md)

[Native baseline gallery](http://100.90.104.57:8771/inventory-retune8-nova-v1.html). The guarded baseline and teacher run peaked at 8,636 MiB GPU memory.
