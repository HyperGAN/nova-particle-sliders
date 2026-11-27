"""Identify and verify the selected Civitai SafeTensors release."""
from hashlib import file_digest, sha256
from importlib.resources import files
import json
import math
import os
from pathlib import Path
import struct
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


PREFIX = "model.diffusion_model."
REALITY = 3475817
ORANGE = 3471337
RELEASES = {"reality-v3": REALITY, "orange-v6": ORANGE}
DELIVERY_HOSTS = {
    "b2-large.civitai.com",
    "civitai-delivery-worker-prod.5ac0637cfd0766c97916cefa3764fbdf.r2.cloudflarestorage.com",
}


def spec(version_id=REALITY):
    info = json.loads(files("nova_sliders").joinpath("model.json").read_text())
    if version_id == REALITY:
        return info
    if version_id != ORANGE:
        raise ValueError(f"unknown Nova version {version_id}")
    # Both checkpoints share the Anima converter, component pins and geometry.
    return dict(info, model="Nova Orange AM", release="v6.0:2.9B", model_id=2606801,
                version_id=ORANGE, file_id=3375607, filename="NovaOrangeAMV60.safetensors",
                bytes=5844032624, sha256="3d0f21b81362a9157238782a3498c71407bb378a1c23971b095526722c893ce4",
                source_url="https://civitai.red/models/2606801/nova-orange-am?modelVersionId=3471337",
                metadata_url="https://civitai.red/api/v1/model-versions/3471337",
                download_url="https://civitai.red/api/download/models/3471337?fileId=3375607")


def digest(path):
    with Path(path).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def download(directory, version_id=REALITY):
    info = spec(version_id)
    directory = Path(directory).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    result = directory / info["filename"]
    if result.exists():
        inspect(result, version_id)
        return result
    temporary = result.with_name(result.name + f".downloading-{os.getpid()}")
    request = Request(info["download_url"], headers={"User-Agent": "Mozilla/5.0", "Accept": "*/*"})
    hasher, size = sha256(), 0
    try:
        with urlopen(request, timeout=45) as response, temporary.open("xb") as f:
            location = urlsplit(response.url)
            if response.status != 200 or location.scheme != "https" or location.hostname not in DELIVERY_HOSTS:
                raise RuntimeError("unexpected Civitai download response")
            while block := response.read(8 * 1024 * 1024):
                size += len(block)
                if size > info["bytes"]:
                    raise ValueError("Civitai body exceeds the pinned file size")
                f.write(block)
                hasher.update(block)
            if size != info["bytes"] or hasher.hexdigest() != info["sha256"]:
                raise ValueError("downloaded Nova weight size or SHA-256 differs")
            f.flush()
            os.fsync(f.fileno())
        os.link(temporary, result)
        return result
    finally:
        temporary.unlink(missing_ok=True)


def inspect(path, version_id=REALITY):
    """Verify the complete file and its exact 40-block/native conditioner layout."""
    info = spec(version_id)
    path = Path(path)
    if path.stat().st_size != info["bytes"] or digest(path) != info["sha256"]:
        raise ValueError(f"{info['model']} {info['release']} checkpoint differs from its pinned size or SHA-256")
    with path.open("rb") as f:
        header_size = struct.unpack("<Q", f.read(8))[0]
        if not 0 < header_size <= 16 * 1024**2:
            raise ValueError("invalid Nova SafeTensors header")
        header = json.loads(f.read(header_size))
    header.pop("__metadata__", None)
    if not header or any(not name.startswith(PREFIX) for name in header):
        raise ValueError("unexpected Anima checkpoint key layout")
    tensors = {name.removeprefix(PREFIX): item for name, item in header.items()}
    transformer_blocks = {int(name.split(".")[1]) for name in tensors if name.startswith("blocks.")}
    conditioner_blocks = {int(name.split(".")[2]) for name in tensors if name.startswith("llm_adapter.blocks.")}
    parameters = sum(math.prod(item["shape"]) for item in tensors.values())
    axes = {name: tensors[name]["shape"] for name in (
        "blocks.0.self_attn.q_proj.weight", "blocks.0.self_attn.q_norm.weight",
        "blocks.0.cross_attn.k_proj.weight", "x_embedder.proj.1.weight", "final_layer.linear.weight",
    )}
    if (transformer_blocks != set(range(info["transformer_blocks"]))
            or conditioner_blocks != set(range(info["text_conditioner_blocks"]))
            or parameters != info["checkpoint_parameters"]
            or any(item["dtype"] != "BF16" for item in tensors.values())):
        raise ValueError("Nova depth, parameter count or BF16 dtype differs")
    return dict(
        version_id=info["version_id"], file_id=info["file_id"], sha256=info["sha256"], bytes=info["bytes"],
        dtype="bfloat16", tensor_count=len(tensors), transformer_blocks=len(transformer_blocks),
        text_conditioner_blocks=len(conditioner_blocks), parameters=parameters, key_shapes=axes,
    )
