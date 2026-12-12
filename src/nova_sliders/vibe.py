"""Native Nova hosts for the shared image-vibe workflow."""
from importlib.metadata import version
from .checkpoint import ORANGE, REALITY
from .merge import JOINT2_RAW_PROFILE, V17_RAW_PROFILE, attach_raw_export
from .runtime import NovaRuntime
from .training import JOINT2_PROFILE, base_rates, game_for


_DEFAULT = object()


class VibeHost:
    profile = dict(product="nova-orange-am-v6", size=512, steps=24, guidance=5., sampler="FlowMatchEuler-shift3")

    def __init__(self, model):
        if version("particlegan") == "0.16.0":
            self.training_formulation = None
            self.rate_source = self.legacy_rate_source
            self.raw_profile = self.legacy_raw_profile
        self.runtime = NovaRuntime(model, checkpointing=True)
        version_id = self.runtime.lock["version_id"]
        if version_id == REALITY:
            self.profile = dict(self.profile, product="nova-reality-am-v3")
        elif version_id != ORANGE:
            self.runtime.close()
            raise ValueError("Expected a prepared Nova Orange or Reality checkpoint")

    def render(self, prompt, seed, strength):
        rt = self.runtime
        with rt.mixer.scales({"candlelit": strength}):
            return rt.render(prompt, seed, width=self.profile["size"], height=self.profile["size"],
                             steps=self.profile["steps"], guidance=self.profile["guidance"])

    rates = base_rates()
    rate_source = "ParticleGAN 0.18.0 unified_v20 starting rates"
    legacy_rate_source = "ParticleGAN 0.16.0 Unified v17 starting rates, unqualified on Orange"
    training_formulation = JOINT2_PROFILE
    raw_profile = JOINT2_RAW_PROFILE
    legacy_raw_profile = V17_RAW_PROFILE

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
        return attach_raw_export(self.runtime, path)

    def game(self, rows, conditions, initial, seed, horizon, overrides, *, formulation=_DEFAULT):
        if formulation is _DEFAULT:
            formulation = self.training_formulation
        return game_for(self.runtime, rows, conditions, initial=initial, seed=seed, total_steps=horizon,
                        overrides=overrides, ema_decay=None, formulation=formulation)
