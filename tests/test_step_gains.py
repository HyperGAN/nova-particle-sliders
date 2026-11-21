from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from nova_sliders.runtime import NovaRuntime, validate_step_gains


class Mixer:
    def __init__(self):
        self.strengths = {"candlelit": 0.5}

    @contextmanager
    def scales(self, values):
        previous = self.strengths
        self.strengths = values
        try:
            yield
        finally:
            self.strengths = previous


class Runtime(NovaRuntime):
    def __init__(self):
        self.mixer = Mixer()
        self.calls = []

    def scheduler(self, steps):
        return SimpleNamespace(timesteps=(2, 1), sigmas=torch.tensor([1., 0.6, 0.]))

    def encode(self, prompt):
        return prompt

    def noise(self, seed, width, height):
        return 0.0

    def predict(self, latent, timestep, embedding):
        scale = self.mixer.strengths.get("candlelit", 0.0)
        self.calls.append((timestep, embedding, scale))
        return scale

    def step(self, scheduler, value, timestep, latent):
        return latent + value

    def decode(self, latent):
        return latent


def test_gains_leave_unconditional_inference_off_and_restore_scale():
    runtime = Runtime()
    receipt = {}
    result = runtime.render("neutral", 7, steps=2, guidance=2.0, step_gains=[1.5, 0.5],
                            schedule_receipt=receipt.update)
    assert runtime.calls == [(2, "neutral", 0.75), (2, "", 0.0),
                             (1, "neutral", 0.25), (1, "", 0.0)]
    assert runtime.mixer.strengths == {"candlelit": 0.5}
    assert result == 2.0
    assert receipt["step_gains"] == [1.5, 0.5]
    assert receipt["effective_strengths"] == [{"candlelit": 0.75}, {"candlelit": 0.25}]


@pytest.mark.parametrize("gains", [[1.0], [True, 1.0], [float("inf"), 1.0], [-1.0, 1.0]])
def test_bad_gains_are_refused(gains):
    with pytest.raises(ValueError):
        validate_step_gains(gains, 2)
