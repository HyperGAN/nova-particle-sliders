"""Native Orange AM host for the shared image character-vibe process."""
from .runtime import NovaRuntime
from .checkpoint import ORANGE


class VibeHost:
    profile = dict(product="nova-orange-am-v6", size=512, steps=24, guidance=5., sampler="FlowMatchEuler-shift3")

    def __init__(self, model):
        self.runtime = NovaRuntime(model, checkpointing=True)
        if self.runtime.lock["version_id"] != ORANGE:
            self.runtime.close()
            raise ValueError("the Nova Orange vibe profile requires the prepared Orange v6 model")

    def render(self, prompt, seed, strength):
        rt = self.runtime
        with rt.mixer.scales({"candlelit": strength}):
            return rt.render(prompt, seed, width=self.profile["size"], height=self.profile["size"],
                             steps=self.profile["steps"], guidance=self.profile["guidance"])

    rates = (.0001875, .018, .03)
    rate_source = "Nova Reality Candlelit family rate, unqualified on Orange"
    raw_profile = "nova-empf-raw-velocity"

    def encode(self, prompt):
        return self.runtime.encode(prompt)

    def observe(self, prompt, seed, callback):
        p = self.profile
        return self.runtime.render(prompt, seed, width=p["size"], height=p["size"], steps=p["steps"],
                                   guidance=p["guidance"], observe=callback)

    def features(self, condition, time, position, trajectory):
        import torch
        extra = [float(time.item()) / 1000, position / (self.profile["steps"]-1), float(trajectory), 1.]
        return torch.cat((condition.float().mean(dim=1)[0], condition.new_tensor(extra, dtype=torch.float32)))

    def training_row(self, record, neutral, positive):
        from particle_sliders.backends import PreparedResponse, ResponseRow
        dev = self.runtime.device
        row = ResponseRow(neutral=neutral, positive=positive, negative=None, latent=record["sample"].to(dev),
                          timestep=record["time"].to(dev))
        return PreparedResponse(row, record["target"], record["neutral"])

    def attach(self, path):
        from .training import attach_raw_export
        return attach_raw_export(self.runtime, path)

    def game(self, rows, conditions, initial, seed, horizon, overrides):
        from .training import game_for
        return game_for(self.runtime, rows, conditions, initial=initial, seed=seed, total_steps=horizon,
                        overrides=overrides, ema_decay=None)
