# Replay Nova Candlelit RAW192 CLABS

The shared solver selected a CLABS bias of `0.12387705274101016` from
48 firings in 96 native calibration intervals across four transfer cases.
The controller uses the Nova fit from the CFP study and projection mean
`-0.017102759855333716` and standard deviation `0.07225525673799824` from
the calibration cases. The preset records the paper's controller settings,
the fitted direction, the native grid, and both held-out traces.
[Measured preset](../src/nova_sliders/candlelit_clabs_replay.json)

| Held-out case | Render and gate seed | Firings | Dose-matched constant |
| --- | ---: | ---: | ---: |
| Workshop | 31 | 1/24 | 0.014285683631896973 |
| Hall | 43 | 1/24 | 0.014285683631896973 |

Both gates fired on the first Euler interval. At nominal RAW strength 1,
CLABS averaged **+0.003063 over OFF** and **+0.002811 over the dose-matched
constant**, winning both held-out cases. Both CLABS runs produced the same
native projections, gate masks, and PNG bytes as the earlier CFP pilot.
The existing independent image scores and passing integrity verdicts were
reused by exact PNG bytes. This two-case result applies to the archived
Candlelit RAW192 profile. [CFP pilot and matched controls](candlelit-cfp-transfer-study.json)

Install Nova with its native dependencies. Supply the original prepared
model, Candlelit RAW192 export, and a wheel built at the same gate revision
used by `nova-gated-render`. [Shared runtime gate revision](https://github.com/HyperGAN/particle-sliders/commit/b1f780decc516808cfd3019d5e5b674457161f86)

```sh
nova-candlelit-clabs-replay ./models/nova workshop-dev workshop-clabs.png \
  --adapter /path/to/Candlelit-RAW192.safetensors \
  --core-wheel /path/to/particle_sliders_core-0.15.2-py3-none-any.whl
```

Use `hall-dev` for the second case. The command renders at 512 pixels with
24 shifted Euler intervals and CFG 5. It checks the prepared model lock,
RAW192 identity, shared gate source, live gate trace, and RGB bytes before
writing a fresh PNG with the `nova_strength_schedule` receipt. The output
contains this extra metadata, so use the receipt's original PNG digest for
the archived image and its RGB digest for the replayed pixels. The loaded
adapter uses raw weights with model-weight EMA disabled.
