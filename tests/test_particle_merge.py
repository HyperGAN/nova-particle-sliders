import json

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from nova_sliders.checkpoint import ORANGE, REALITY, spec
from nova_sliders.merge import _RoutedUnion, _validate_source


class RoutedBranch(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, x, particles):
        return x * (x * self.scale + particles[0]).tanh()


class Source(nn.Module):
    def __init__(self, scale, cloud):
        super().__init__()
        self.names = ["projection"]
        self.particles = nn.Parameter(torch.tensor([cloud]))
        self.branches = nn.ModuleList([RoutedBranch(scale)])


def test_signed_union_retains_each_router_when_outer_strength_changes():
    left, right = Source(.25, .5), Source(1.5, -.125)
    union = _RoutedUnion([left, right], (1., -.375))
    x = torch.linspace(-.5, 2.5, 16)
    expected = left.branches[0](x, left.particles) - .375 * right.branches[0](x, right.particles)
    for strength in (0., .5, 1., -2.):
        torch.testing.assert_close(strength * union.branches[0](x, union.particles),
                                   strength * expected, atol=0, rtol=0)


@pytest.mark.parametrize(("version", "model"), [(REALITY, "nova-orange-am-v6"),
                                               (ORANGE, "nova-reality-am-v3")])
def test_source_rejects_another_release_before_loading_a_network(tmp_path, version, model):
    profile = spec(version)
    meta = {"model_identity": {"civitai_version": version, "base_sha256": profile["sha256"]},
            "normalization": {"ema_decay": None, "profile": "nova-empf-raw-velocity"},
            "weights": "live"}
    path = tmp_path / "native.safetensors"
    save_file({"particles": torch.zeros(128, 4)}, str(path), metadata={"anima": json.dumps(meta)})
    with pytest.raises(ValueError, match="different model"):
        _validate_source(path, model)
