"""Exact signed Nova unions, loaded as one adapter by the native denoiser."""
import json

import torch
from safetensors import safe_open
from torch import nn

from .checkpoint import ORANGE, REALITY, spec

MODELS = {"nova-reality-am-v3": REALITY, "nova-orange-am-v6": ORANGE}
JOINT2_RAW_PROFILE = "nova-joint2-r16-v1-raw-velocity"  # fresh paired fits
PAIRED_RAW_PROFILE = "nova-anima-2b-v2-raw-velocity"  # archived cycle28 fits
V17_RAW_PROFILE = "nova-unified-v17-raw-velocity"
RAW_PROFILE = "nova-unified-v20-raw-velocity"
_RAW_PROFILES = {
    JOINT2_RAW_PROFILE, PAIRED_RAW_PROFILE, RAW_PROFILE, V17_RAW_PROFILE, "nova-empf-raw-velocity", "nova-pg0101-empf-raw-velocity", "nova-pg0110-empf-raw-velocity",
}


def _check_raw(meta, identity):
    profile = meta.get("normalization", {})
    if (meta.get("model_identity") != identity or meta.get("weights") != "live"
            or profile.get("profile") not in _RAW_PROFILES or "ema_decay" not in profile
            or profile["ema_decay"] is not None):
        raise ValueError("Nova requires a supported RAW adapter for this exact model")


def _validate_source(path, model):
    """Validate the native tensor layout on CPU, without loading the diffusion model."""
    from lumen_studio.particles import ARCHITECTURE, Branch, FORMAT

    info = spec(MODELS[model])
    names = [f"transformer_blocks.{i}.{attention}.{projection}"
             for i in range(info["transformer_blocks"]) for attention in ("attn1", "attn2")
             for projection in ARCHITECTURE["targets"]]
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = json.loads((f.metadata() or {}).get("anima", "{}"))
        identity = meta.get("model_identity") or {}
        _check_raw(meta, identity)
        architecture, branch_type, file_format = ARCHITECTURE, Branch, FORMAT
        shared = {}
        if meta["normalization"]["profile"] == JOINT2_RAW_PROFILE:
            from particle_sliders.joint2 import SharedNetBranch, shared_net
            from .paired import JOINT2_ARCHITECTURE, JOINT2_FORMAT
            with torch.device("meta"):
                net = shared_net()
            shared = {f"net.{key}": tuple(value.shape) for key, value in net.state_dict().items()}
            architecture, file_format = JOINT2_ARCHITECTURE, JOINT2_FORMAT
            branch_type = lambda inputs, outputs: SharedNetBranch(inputs, outputs, net)  # noqa: E731
        elif meta["normalization"]["profile"] == PAIRED_RAW_PROFILE:
            from .paired import V2_ARCHITECTURE, V2_FORMAT, Cycle28Branch
            architecture, branch_type, file_format = V2_ARCHITECTURE, Cycle28Branch, V2_FORMAT
        if (identity.get("base_sha256") != info["sha256"]
                or identity.get("civitai_version") != info["version_id"]
                or identity.get("transformer_layers") != info["transformer_blocks"]
                or not identity.get("prepared_files")
                or meta.get("format") != file_format or meta.get("architecture") != architecture
                or meta.get("targets") != names):
            raise ValueError("The Nova adapter targets a different model or architecture")
        with torch.device("meta"):
            layouts = {width: branch_type(width, 2048).state_dict() for width in (1024, 2048)}
        expected = {"particles": (architecture["particles"], architecture["particle_dim"]), **shared}
        for i, name in enumerate(names):
            width = 1024 if name.endswith(("attn2.to_k", "attn2.to_v")) else 2048
            for key, value in layouts[width].items():
                expected[f"branches.{i}.{key}"] = tuple(value.shape)
        if expected.keys() != set(f.keys()):
            raise ValueError("Incomplete Nova RAW tensor state")
        for key, shape in expected.items():
            tensor = f.get_tensor(key)
            if (tensor.shape != shape or not tensor.is_floating_point()
                    or not torch.isfinite(tensor).all()):
                raise ValueError(f"Invalid Nova tensor {key}")
    return identity


def merge(request):
    from particle_slider_merging.union import write_union

    return write_union(request, validate=_validate_source)


class _WeightedBranch(nn.Module):
    def __init__(self, branches, weights):
        super().__init__()
        self.members = nn.ModuleList(branches)
        self.weights = weights

    def forward(self, inputs, clouds):
        parts = (branch(inputs, cloud) * weight
                 for branch, cloud, weight in zip(self.members, clouds, self.weights, strict=True))
        result = next(parts)
        for part in parts:
            result = result + part
        return result


class _RoutedUnion(nn.Module):
    def __init__(self, members, weights):
        super().__init__()
        self.names = members[0].names
        self.particles = nn.ParameterList([member.particles for member in members])
        self.branches = nn.ModuleList(
            _WeightedBranch(branches, weights)
            for branches in zip(*(member.branches for member in members), strict=True)
        )


def _load_raw(runtime, path):
    from lumen_studio.particles import ParticleAdapter

    with safe_open(path, framework="pt", device="cpu") as f:
        meta = json.loads(f.metadata()["anima"])
    _check_raw(meta, runtime.identity)
    adapter_type = ParticleAdapter
    if meta["normalization"]["profile"] == JOINT2_RAW_PROFILE:
        from .paired import NovaJoint2Adapter
        adapter_type = NovaJoint2Adapter
    elif meta["normalization"]["profile"] == PAIRED_RAW_PROFILE:
        from .paired import NovaCycle28Adapter
        adapter_type = NovaCycle28Adapter
    adapter = adapter_type(runtime.transformer).to(runtime.device)
    if adapter.load_export(path, model_identity=runtime.identity) != meta:
        raise ValueError("Nova RAW adapter metadata changed during load")
    return adapter.eval(), meta


def attach_raw_export(runtime, path):
    """Attach after validating all members, leaving the original mixer intact on failure."""
    with safe_open(path, framework="pt", device="cpu") as f:
        native = "anima" in (f.metadata() or {})
    if native:
        adapter, meta = _load_raw(runtime, path)
    else:
        from particle_slider_merging.union import open_union, read_manifest

        model = next((key for key, version in MODELS.items()
                      if version == runtime.identity.get("civitai_version")), None)
        if model is None:
            raise ValueError("Unknown Nova runtime")
        meta = read_manifest(path, model=model)
        if meta["cohort"] != runtime.identity:
            raise ValueError("Nova union belongs to a different prepared runtime")
        with open_union(path, model=model) as leaves:
            members = [_load_raw(runtime, leaf)[0] for leaf, _ in leaves]
            adapter = _RoutedUnion(members, tuple(weight for _, weight in leaves)).eval()
    runtime.mixer.add("candlelit", adapter)
    return meta
