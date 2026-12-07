"""CPU check: native LoRA parsing with independent H3 patch strengths."""

import importlib.util
import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(ROOT)))
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.argv.append("--cpu")
SPEC = importlib.util.spec_from_file_location("selective_lora", os.path.join(ROOT, "python", "selective_lora.py"))
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


class Model:
    """Record applied patches while retaining the native LoRA parser."""

    def __init__(self):
        """Start with an unchanged input model."""
        self.model = SimpleNamespace()
        self.applied = {}

    def clone(self):
        """Return an independent patch container."""
        return Model()

    def add_patches(self, values, strength):
        """Record exactly which model weights would be patched."""
        self.applied.update({key: strength for key in values})
        return list(values)


def check_upstream_naming(node, model, keys):
    """An upstream-named adapter must reach the same model weights as a ComfyUI-named one.

    The released TaoMate-H3 file stores `blocks.N.<module>.lora_a|lora_b` and omits the
    `diffusion_model.` prefix that ComfyUI's key map is built from, so before the rekey it
    mapped to no patch and the node refused the render outright.
    """
    cases = {
        "blocks.0.attn.qkv_proj.lora_a": "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight",
        "blocks.0.attn.qkv_proj.lora_b": "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight",
        "blocks.0.mlp.fc1.lora_a.weight": "diffusion_model.blocks.0.mlp.fc1.lora_A.weight",
        "token_refiner.blocks.1.mlp.fc2.lora_b": "diffusion_model.token_refiner.blocks.1.mlp.fc2.lora_B.weight",
        # ComfyUI naming, other families, non-H3 adapters and non-pair keys keep their own names.
        "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight": "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight",
        "lora_unet_single_blocks_13_linear1.lora_down": "lora_unet_single_blocks_13_linear1.lora_down",
        "text_encoders.clip.lora_a": "text_encoders.clip.lora_a",
        "blocks.0.attn.qkv_proj.alpha": "blocks.0.attn.qkv_proj.alpha",
    }
    for key, expected in cases.items():
        actual = module._comfyui_name(key)
        assert actual == expected, "{0} renamed to {1}, expected {2}".format(key, actual, expected)

    targets = ["blocks.0.attn.qkv_proj", "blocks.0.mlp.fc1", "token_refiner.blocks.0.attn.qkv_proj"]
    weights = {}
    for target in targets:
        # Upstream files store no alpha; down is [rank, in] and up is [out, rank].
        weights[target + ".lora_a"] = torch.ones(1, 2)
        weights[target + ".lora_b"] = torch.ones(2, 1)
    expected_patches = dict(("diffusion_model.{0}.weight".format(target), 1) for target in targets)
    with patch.object(module.folder_paths, "get_full_path_or_raise", return_value="upstream.safetensors"), patch.object(module.comfy.utils, "load_torch_file", return_value=weights), patch.object(module.comfy.lora, "model_lora_keys_unet", return_value=keys):
        upstream = node.load_lora(model, "upstream", 1, 1, 1)[0]
        assert upstream.applied == expected_patches, upstream.applied
        # Group strengths must still separate the renamed patches.
        split = node.load_lora(model, "upstream", 0.5, 0, -0.25)[0]
        assert split.applied == {"diffusion_model.blocks.0.attn.qkv_proj.weight": 0.5, "diffusion_model.token_refiner.blocks.0.attn.qkv_proj.weight": -0.25}, split.applied


def main():
    """Check full, partial, bypass, invalid and upstream-named adapter handling."""
    targets = ["diffusion_model.blocks.0.attn.qkv_proj", "diffusion_model.blocks.0.mlp.fc1", "diffusion_model.token_refiner.blocks.0.attn.qkv_proj", "diffusion_model.token_refiner.blocks.0.mlp.fc1"]
    targets += ["diffusion_model.blocks.0.adaln_proj.linear", "diffusion_model.video_out"]
    weights = {}
    for target in targets:
        weights[target + ".lora_A.weight"] = torch.ones(1, 2)
        weights[target + ".lora_B.weight"] = torch.ones(2, 1)
        weights[target + ".alpha"] = torch.tensor(1.0)
    keys = {target: target + ".weight" for target in targets}
    node = module.HREndlessSamplerSelectiveLora()
    model = Model()
    with patch.object(module.folder_paths, "get_full_path_or_raise", return_value="test.safetensors"), patch.object(module.comfy.utils, "load_torch_file", return_value=weights), patch.object(module.comfy.lora, "model_lora_keys_unet", return_value=keys):
        full = node.load_lora(model, "test", 1, 1, 1)[0]
        assert full.applied == {key: 1 for key in keys.values()}
        partial = node.load_lora(model, "test", 0.5, 0, -0.25, modulation=0, other=0)[0]
        assert partial.applied == {targets[0] + ".weight": 0.5, targets[2] + ".weight": -0.25, targets[3] + ".weight": -0.25}
        extras = node.load_lora(model, "test", 0, 0, 0, modulation=0.25, other=0.75)[0]
        assert extras.applied == {targets[4] + ".weight": 0.25, targets[5] + ".weight": 0.75}
        assert node.load_lora(model, "test", 0, 0, 0, modulation=0, other=0)[0] is model
        assert not model.applied
        with patch.object(module.comfy.lora, "load_lora", return_value={}):
            try:
                node.load_lora(model, "test", 1, 1, 1)
            except ValueError:
                pass
            else:
                raise AssertionError("An incompatible adapter must fail clearly")
    check_upstream_naming(node, model, keys)
    print("Selective LoRA checks passed (native parser, CPU).")


if __name__ == "__main__":
    main()
