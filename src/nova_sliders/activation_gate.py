"""Use the pinned shared gate without replacing Nova's checkpoint runtime."""

from dataclasses import asdict
from functools import lru_cache
from hashlib import sha256
from itertools import pairwise
from math import isfinite
from types import ModuleType
from unittest.mock import patch
from zipfile import ZipFile

import torch


CORE_REVISION = "b1f780decc516808cfd3019d5e5b674457161f86"
CORE_MODULE = "particle_sliders/adaptive_steering.py"
CORE_MODULE_SHA256 = "5fc2a5256a935eca9cecc365d9ac62e5e94cdc375d2ab33c5dc26eb344241814"


@lru_cache(maxsize=1)
def _compile_shared_gate(source):
    # The pinned module has only Torch and stdlib imports. A private module
    # keeps the checkpoint-bound particle_sliders package and imports intact.
    module = ModuleType(f"{__name__}._shared")
    exec(compile(source, f"{CORE_REVISION}/{CORE_MODULE}", "exec"), module.__dict__)
    return module


class LatentGatePlan:
    """Explicit Nova native gate settings and calibration provenance."""

    def __init__(self, *, core_wheel, method, parameter, calibration_sha256,
                 direction=None, seed=None, clabs=None):
        if (not isinstance(calibration_sha256, str) or len(calibration_sha256) != 64
                or any(character not in "0123456789abcdef" for character in calibration_sha256)):
            raise ValueError("Supply the SHA-256 of the Nova calibration record")
        if type(parameter) not in (int, float) or not isfinite(parameter):
            raise ValueError("Specify a finite CFP threshold, CLABS bias or random rate")
        try:
            with ZipFile(core_wheel) as archive:
                source = archive.read(CORE_MODULE)
        except KeyError as error:
            raise ValueError("The Nova gate requires the shared module from core PR #269") from error
        if sha256(source).hexdigest() != CORE_MODULE_SHA256:
            raise ValueError("The Nova gate requires the exact shared module from core PR #269")
        self._shared = _compile_shared_gate(source)
        self._clabs = self._shared.CLABSParameters(**clabs) if clabs is not None else None
        self._method = method
        self._parameter = float(parameter)
        self._seed = seed
        self._calibration_sha256 = calibration_sha256
        self._gate()
        if method == "random":
            if direction is not None:
                raise ValueError("Matched random gating does not use an activation direction")
            self._direction = None
        else:
            if direction is None:
                raise ValueError("Nova CFP and CLABS require a calibrated native channel direction")
            probe = torch.as_tensor(direction, dtype=torch.float32).detach().clone()
            if (probe.ndim != 1 or not torch.isfinite(probe).all()
                    or not torch.isclose(probe.norm(), probe.new_tensor(1.0))):
                raise ValueError("Provide a finite unit direction in Nova latent channel space")
            self._direction = probe

    def _gate(self):
        return self._shared.ActivationGate(self._method, self._parameter, seed=self._seed, clabs=self._clabs)

    def _receipt(self):
        return {
            "core_revision": CORE_REVISION,
            "signal": "FP32 channel means of the pre-edit Nova latent after the native input cast",
            "calibration_sha256": self._calibration_sha256,
            "method": self._method,
            "parameter": self._parameter,
            "seed": self._seed,
            "clabs": asdict(self._clabs) if self._clabs is not None else None,
            "direction": self._direction.tolist() if self._direction is not None else None,
        }


def render_gated(runtime, prompt, seed, *, gate_plan, width, height, steps, guidance,
                 schedule_receipt=None, progress=None, cancelled=None):
    """Render one request on an exclusively owned NovaRuntime with a strict RAW adapter."""
    if not isinstance(gate_plan, LatentGatePlan):
        raise TypeError("Pass a calibrated Nova LatentGatePlan")
    name = "candlelit"
    if set(runtime.mixer.adapters) != {name} or set(runtime.mixer.strengths) != {name}:
        raise ValueError("Gated Nova requires one loaded Candlelit RAW adapter and its explicit strength")
    strength = runtime.mixer.strengths[name]
    if type(strength) not in (int, float) or not isfinite(strength) or strength == 0:
        raise ValueError("Gated Nova requires a nonzero finite nominal RAW strength")
    direction = gate_plan._direction
    if direction is not None:
        if direction.shape != (runtime.channels,):
            raise ValueError("Direction width must match the opened Nova native model")
        direction = direction.to(runtime.device)

    gate = gate_plan._gate()
    decisions = []
    negative_calls = 0
    scheduler = None
    sigmas = None
    original_scheduler = runtime.scheduler
    original_predict = runtime.predict

    def native_scheduler(count):
        nonlocal scheduler, sigmas
        if scheduler is not None:
            raise RuntimeError("Nova replaced the active scheduler during gated rendering")
        scheduler = original_scheduler(count)
        sigmas = scheduler.sigmas.tolist()
        if (scheduler.begin_index != 0 or len(scheduler.timesteps) != steps or len(sigmas) != steps + 1
                or any(not isfinite(a) or not isfinite(b) or a <= b for a, b in pairwise(sigmas))):
            raise RuntimeError("Expected a strictly decreasing native Euler grid")
        return scheduler

    def predict(latent, timestep, embedding):
        nonlocal negative_calls
        if scheduler is None:
            raise RuntimeError("Nova predicted before creating the native scheduler")
        index = scheduler.step_index if scheduler.step_index is not None else 0
        if index < 0 or index >= steps or timestep != scheduler.timesteps[index]:
            raise RuntimeError("Nova predict must match the current native Euler interval")
        if guidance > 1 and negative_calls == index and len(decisions) == index + 1:
            if runtime.mixer.strengths:
                raise RuntimeError("Expected the native unconditioned prediction with the adapter OFF")
            negative_calls += 1
            return original_predict(latent, timestep, embedding)
        if (index != len(decisions) or runtime.mixer.strengths != {name: strength}
                or (guidance > 1 and negative_calls != index)):
            raise RuntimeError("Expected one native conditional prediction per gated Euler interval")
        if not isinstance(latent, torch.Tensor) or latent.ndim != 5 or (
            latent.shape[:3] != (1, runtime.channels, 1) or not all(latent.shape[3:])
        ):
            raise RuntimeError("Expected one pre-edit Nova image latent in native channel space")
        score = None
        if direction is not None:
            pooled = latent.to(runtime.dtype).mean(dim=(0, 2, 3, 4), dtype=torch.float32)
            score = float(gate_plan._shared.activation_projection(pooled, direction, strength=strength))
        decision = gate.step(score)
        applied = strength if decision.fired else 0.0
        decisions.append(dict(interval=index, timestep=float(timestep), projection=score, probability=decision.probability,
                              fired=decision.fired, effective_strength=applied))
        with runtime.mixer.scales({name: applied}):
            return original_predict(latent, timestep, embedding)

    # Reuse the original loop and ownership. Both hooks are restored on failure.
    with patch.object(runtime, "scheduler", native_scheduler), patch.object(runtime, "predict", predict):
        image = runtime.render(prompt, seed, width, height, steps, guidance, progress, cancelled)
    if (len(decisions) != steps or scheduler.step_index != steps
            or negative_calls != (steps if guidance > 1 else 0)):
        raise RuntimeError("Nova did not complete the requested gated Euler intervals")
    usage = gate.usage
    if schedule_receipt is not None:
        values = [row["effective_strength"] for row in decisions]
        schedule_receipt(dict(
            activation_gate=gate_plan._receipt(), nominal_strength=strength, sigmas=sigmas,
            decisions=decisions, fired=usage.fired, eligible=usage.eligible, gate_rate=usage.rate,
            step_gains=[1.0 if row["fired"] else 0.0 for row in decisions],
            effective_strengths=[{name: value} for value in values],
            sigma_weighted_strength=sum(value * (a - b) for value, (a, b)
                                        in zip(values, pairwise(sigmas), strict=True)),
        ))
    return image
