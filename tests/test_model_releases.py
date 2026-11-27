import json

import pytest

from nova_sliders.checkpoint import ORANGE, REALITY, spec
from nova_sliders.prepare import CONVERTED_WEIGHTS, LOCK, verify


@pytest.mark.parametrize("selected,wrong", [(REALITY, ORANGE), (ORANGE, REALITY)])
def test_same_shape_transformer_from_another_release_is_rejected(tmp_path, selected, wrong):
    info = spec(selected)
    transformer, conditioner = CONVERTED_WEIGHTS[wrong]
    manifest = dict(schema="nova-model-v1", version_id=selected, file_id=info["file_id"],
                    source_sha256=info["sha256"], transformer_blocks=40,
                    diffusers_revision=info["diffusers_revision"], files=dict(info["official_anima_shared_assets"]))
    manifest["files"]["transformer/diffusion_pytorch_model.safetensors"] = transformer
    manifest["files"]["text_conditioner/diffusion_pytorch_model.safetensors"] = conditioner
    (tmp_path / LOCK).write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="selected Nova release"):
        verify(tmp_path)
