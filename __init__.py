from .nodes import HREndlessSampler
from .python.endless_attention import HREndlessAttention
from .python.layer_major_h3 import HREndlessChunkPerLayerPatch
from .python.octree_refiner import HREndlessOctreeRefiner
from .python.sharp_curve import HREndlessSharpCurvePatch
from .python.selective_lora import HREndlessSamplerSelectiveLora
from .python.preproduction import HREndlessGemmaPreProduction, HREndlessLegacyChunkPrompts, HREndlessLegacyPromptBake
from .preview import HREndlessSamplerPreview
from .video_io import HREndlessSamplerLoadVideo, HREndlessSamplerSaveVideo, HREndlessSamplerVideoCompare

__version__ = "0.9.0"


NODE_CLASS_MAPPINGS = {
    "HREndlessSamplerSelectiveLora": HREndlessSamplerSelectiveLora,
    "HREndlessAttention": HREndlessAttention,
    "HREndlessSharpCurvePatch": HREndlessSharpCurvePatch,
    "HREndlessChunkPerLayerPatch": HREndlessChunkPerLayerPatch,
    "HREndlessOctreeRefiner": HREndlessOctreeRefiner,
    "HREndlessLegacyChunkPrompts": HREndlessLegacyChunkPrompts,
    "HREndlessLegacyPromptBake": HREndlessLegacyPromptBake,
    "HREndlessGemmaPreProduction": HREndlessGemmaPreProduction,
    "HREndlessSampler": HREndlessSampler,
    "HREndlessSamplerPreview": HREndlessSamplerPreview,
    "HREndlessSamplerSaveVideo": HREndlessSamplerSaveVideo,
    "HREndlessSamplerLoadVideo": HREndlessSamplerLoadVideo,
    "HREndlessSamplerVideoCompare": HREndlessSamplerVideoCompare,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "HREndlessSamplerSelectiveLora": "HR Endless Sampler Selective LoRA",
    "HREndlessAttention": "HR Endless Attention",
    "HREndlessSharpCurvePatch": "HR Endless OpenH3 Patch",
    "HREndlessChunkPerLayerPatch": "HR Endless Chunk per Layer Patch",
    "HREndlessOctreeRefiner": "HR Endless 3D Octree Refiner (R&D)",
    "HREndlessLegacyChunkPrompts": "HR Endless Pre-production — Legacy Chunk Prompts",
    "HREndlessGemmaPreProduction": "HR Endless Pre-production — Gemma 4",
    "HREndlessSampler": "HR Endless Sampler",
    "HREndlessSamplerPreview": "HR Endless Sampler Preview",
    "HREndlessSamplerSaveVideo": "HR Endless Sampler Save Video",
    "HREndlessSamplerLoadVideo": "HR Endless Sampler Load Video",
    "HREndlessSamplerVideoCompare": "HR Endless Sampler Video Compare",
}

WEB_DIRECTORY = "./web"

__all__ = ["__version__", "NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
