"""Convert the pinned Nova transformer with the upstream Anima weight mapping."""
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from .checkpoint import ORANGE, PREFIX, REALITY, digest, inspect, spec


LOCK = "nova-lock.json"
# The two releases share layer shapes. Bind the converted weights as well as the
# original-file identity so an edited lock cannot relabel a Reality adapter as Orange.
CONVERTED_WEIGHTS = {
    REALITY: ("f6c6717b3be79a04055dbb03891ae8d30058b0b45ba87cf2de59eaa9171a4536",
              "00d817f2cedf9f9ec1c205c452c29f61bc92959a3f5e7dcc091788a1646ce6b3"),
    ORANGE: ("1dcf84eea4daf2b6c37d44a4569e30e405044b9883754f89e5728659c71cdf57",
             "b30c9f619941769e356590a2d32fbebf7cced0d53f0749267ea466a71bfeb901"),
}


def verify(directory):
    directory = Path(directory)
    manifest = json.loads((directory / LOCK).read_text())
    info = spec(manifest.get("version_id"))
    if (manifest.get("schema") != "nova-model-v1" or manifest.get("version_id") != info["version_id"]
            or manifest.get("source_sha256") != info["sha256"]
            or manifest.get("file_id") != info["file_id"]
            or manifest.get("diffusers_revision") != info["diffusers_revision"]
            or manifest.get("transformer_blocks") != info["transformer_blocks"]):
        raise ValueError("prepared model is not the pinned Nova release")
    transformer, conditioner = CONVERTED_WEIGHTS[info["version_id"]]
    expected = dict(info["official_anima_shared_assets"])
    expected["transformer/diffusion_pytorch_model.safetensors"] = transformer
    expected["text_conditioner/diffusion_pytorch_model.safetensors"] = conditioner
    if any(manifest["files"].get(name) != sha for name, sha in expected.items()):
        raise ValueError("prepared component hashes do not belong to the selected Nova release")
    for name, sha256 in manifest["files"].items():
        path = directory / name
        if Path(name).is_absolute() or ".." in Path(name).parts or digest(path) != sha256:
            raise ValueError(f"prepared Nova file differs: {name}")
    config = json.loads((directory / "transformer/config.json").read_text())
    text_config = json.loads((directory / "text_conditioner/config.json").read_text())
    if config["num_layers"] != info["transformer_blocks"] or text_config["num_layers"] != info["text_conditioner_blocks"]:
        raise ValueError("prepared transformer or text conditioner depth differs")
    required = {"transformer/config.json", "text_conditioner/config.json", *info["official_anima_shared_assets"]}
    if not required <= set(manifest["files"]):
        raise ValueError("prepared Nova manifest is missing a required component")
    return manifest


def fetch_converter(directory):
    info = spec()
    directory.mkdir(parents=True, exist_ok=True)
    for filename, expected in info["converter_files"].items():
        path = directory / filename
        if not path.exists():
            url = f"https://raw.githubusercontent.com/huggingface/diffusers/{info['diffusers_revision']}/scripts/{filename}"
            with urlopen(url, timeout=30) as stream:
                text = stream.read(256 * 1024)
            from hashlib import sha256
            if sha256(text).hexdigest() != expected:
                raise ValueError("downloaded Anima converter checksum differs")
            with path.open("xb") as f:
                f.write(text)
        if digest(path) != expected:
            raise ValueError(f"Anima converter checksum differs: {filename}")


@contextmanager
def converter(directory):
    fetch_converter(directory)
    names = ["convert_cosmos_to_diffusers", "convert_anima_to_diffusers"]
    before = {name: sys.modules.get(name) for name in names}
    try:
        result = []
        for name in names:
            module_spec = importlib.util.spec_from_file_location(name, directory / f"{name}.py")
            module = importlib.util.module_from_spec(module_spec)
            sys.modules[name] = module
            module_spec.loader.exec_module(module)
            result.append(module)
        yield result
    finally:
        for name, module in before.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def convert_weights(checkpoint, target, tools, architecture):
    import torch
    from safetensors.torch import load_file

    with converter(tools) as (cosmos, anima):
        # The author's transformer uses the standard Anima width and attention
        # layout. The declared block depth comes from the verified Nova header.
        name = f"Cosmos-2.0-Nova-{architecture['version_id']}"
        config = dict(cosmos.TRANSFORMER_CONFIGS["Cosmos-2.0-Diffusion-2B-Text2Image"])
        shapes = architecture["key_shapes"]
        if (config["num_attention_heads"] * config["attention_head_dim"] != shapes["blocks.0.self_attn.q_proj.weight"][0]
                or config["attention_head_dim"] != shapes["blocks.0.self_attn.q_norm.weight"][0]
                or config["text_embed_dim"] != shapes["blocks.0.cross_attn.k_proj.weight"][1]):
            raise ValueError("Nova tensors do not match the pinned Anima converter geometry")
        config["num_layers"] = architecture["transformer_blocks"]
        cosmos.TRANSFORMER_CONFIGS[name] = config
        weights = load_file(str(checkpoint), device="cpu")
        normalized = {"net." + key.removeprefix(PREFIX): tensor for key, tensor in weights.items()}
        del weights
        transformer_weights, conditioner_weights = anima.split_anima_transformer_checkpoint(normalized)
        del normalized
        transformer = cosmos.convert_transformer(name, state_dict=transformer_weights, weights_only=True)
        conditioner = anima.convert_text_conditioner(conditioner_weights)
        if (len(transformer.transformer_blocks) != architecture["transformer_blocks"]
                or conditioner.config.num_layers != architecture["text_conditioner_blocks"]):
            raise ValueError("converted Anima modules disagree with pinned Nova depth")
        parameter_count = sum(tensor.numel() for module in (transformer, conditioner) for tensor in module.parameters())
        if parameter_count != architecture["parameters"]:
            raise ValueError("converted Nova parameter count differs from the source checkpoint")
        transformer.to(dtype=torch.bfloat16).save_pretrained(target / "transformer")
        conditioner.to(dtype=torch.bfloat16).save_pretrained(target / "text_conditioner")


def prepare(checkpoint, shared_anima, output, converter_dir=None, *, version_id=REALITY):
    """Write an independent prepared Nova directory, leaving the donor untouched."""
    checkpoint = Path(checkpoint).resolve()
    shared_anima = Path(shared_anima).resolve()
    output = Path(output).resolve()
    if output.exists():
        if verify(output)["version_id"] != version_id:
            raise ValueError("prepared directory belongs to a different Nova release")
        return output
    architecture = inspect(checkpoint, version_id)
    info = spec(version_id)
    output.parent.mkdir(parents=True, exist_ok=True)
    tools = Path(converter_dir) if converter_dir else output.parent / "upstream-converter"
    with TemporaryDirectory(prefix=".nova-build-", dir=output.parent) as temporary:
        stage = Path(temporary) / "model"
        stage.mkdir()
        for name, sha256 in info["official_anima_shared_assets"].items():
            donor = shared_anima / name
            if digest(donor) != sha256:
                raise ValueError(f"official shared Anima asset checksum differs: {name}")
            destination = stage / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(donor, destination)
        convert_weights(checkpoint, stage, tools, architecture)
        files = {str(path.relative_to(stage)): digest(path) for path in sorted(stage.rglob("*")) if path.is_file()}
        manifest = dict(
            schema="nova-model-v1", version_id=info["version_id"], file_id=info["file_id"],
            source_sha256=info["sha256"], transformer_blocks=architecture["transformer_blocks"],
            text_conditioner_blocks=architecture["text_conditioner_blocks"],
            diffusers_revision=info["diffusers_revision"], checkpoint=architecture, files=files,
        )
        (stage / LOCK).write_text(json.dumps(manifest, indent=2) + "\n")
        verify(stage)
        stage.rename(output)
    return output
