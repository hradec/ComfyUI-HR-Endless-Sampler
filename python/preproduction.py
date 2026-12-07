"""Callable pre-production providers; the sampler owns when they are invoked.

A provider creates a fresh session per sampler execution. Sessions implement
plan_timing(request, progress_callback), direct(request, frames, progress_callback)
and materialize_preproduction_cache(request, plan, progress_callback), using the
existing structured plan/prompt results. Runtime tensors stay in render_context,
never in the JSON request sent to a disposable inference worker.
The direct request names its ``prompt_stage`` as ``audio`` or ``video``.
"""

import json

from comfy_api.latest import io

from ..gemma4 import Gemma4ContinuityDirector
from .chunk_prompts import ChunkPromptBundle


HRPreProduction = io.Custom("HR_PRE_PRODUCTION")
ENABLE_GEMMA4_MTP = False


class GemmaPreProduction:
    """Reusable node configuration, not a cached live model or chat session."""

    def __init__(self, cache_gemma_preproduction=False, gemma4_mtp=False, production_think_budget=2048, chunk_think_budget=2048):
        """Store validated settings independently from any sampler execution."""
        self.production_think_budget = int(production_think_budget)
        self.chunk_think_budget = int(chunk_think_budget)
        if min(self.production_think_budget, self.chunk_think_budget) < 0 or max(self.production_think_budget, self.chunk_think_budget) > 32768:
            raise ValueError("Thinking budgets must be between 0 and 32768")
        self.cache_gemma_preproduction = bool(cache_gemma_preproduction)
        self.gemma4_mtp = bool(gemma4_mtp and ENABLE_GEMMA4_MTP)

    def fingerprint(self):
        """Do not reuse rendered chunks across different director settings."""
        return {"provider": "gemma4", **vars(self)}

    def create_session(self, *, render_context, debug=False, seed=0, observation_image_directory=None):
        """Create the callable inference owner after the sampler knows its layout."""
        session = Gemma4ContinuityDirector(debug=debug, gemma4_mtp=self.gemma4_mtp, seed=seed, observation_image_directory=observation_image_directory, production_think_budget=self.production_think_budget, chunk_think_budget=self.chunk_think_budget)
        # Shared references, not tensor copies; the worker still receives only
        # its explicit request and selected chronological image data.
        session.render_context = render_context
        return session


class HREndlessGemmaPreProduction(io.ComfyNode):
    """Connect a Gemma director to the sampler without loading it upstream."""

    @classmethod
    def define_schema(cls):
        """Expose Gemma-only controls on the provider node."""
        return io.Schema(node_id="HREndlessGemmaPreProduction", display_name="HR Endless Pre-production — Gemma 4", category="sampling/custom_sampling", inputs=[io.Boolean.Input("cache_gemma_preproduction", default=False, tooltip="Restore clean pre-production KV memory for each chunk."), io.Boolean.Input("gemma4_mtp", default=False, tooltip="Experimental MTP; currently disabled in code due to runtime failures and poor performance."), io.Int.Input("production_think_budget", default=2048, min=0, max=32768, step=1, tooltip="Reasoning tokens per production turn; 0 disables thinking."), io.Int.Input("chunk_think_budget", default=2048, min=0, max=32768, step=1, tooltip="Reasoning tokens per chunk turn; 0 disables thinking.")], outputs=[HRPreProduction.Output(display_name="pre_production")])

    @classmethod
    def execute(cls, cache_gemma_preproduction=False, gemma4_mtp=False, production_think_budget=2048, chunk_think_budget=2048):
        """Return a director configuration; inference occurs on sampler calls."""
        return io.NodeOutput(GemmaPreProduction(cache_gemma_preproduction, gemma4_mtp, production_think_budget, chunk_think_budget))


class LegacyChunkPrompts:
    """A render's prompts as the owner edits them, and the chunk bundle they describe.

    The node owns no second structure: its text is parsed into the same
    :class:`~chunk_prompts.ChunkPromptBundle` the internal cutter builds, so a render that is
    handed these prompts cannot tell the difference between the two producers, and the panel
    that shows what a stage executed reads the same shape.
    """

    def __init__(self, text, provider=None, node_id=None):
        """Keep text serializable; validate when rendering rather than creating the node.

        ``provider`` is whatever is wired into this node's own pre_production input. When it is set
        and the text is still empty, the sampler runs that provider exactly as if it were attached to
        the sampler itself, and writes the prompts it used back into this node's editor. ``node_id``
        is this node's own id, which is where those prompts are addressed.
        """
        self.text = text
        self.provider = provider
        self.node_id = node_id
        self._bundle = None
        self._bundle_text = None

    def fingerprint(self):
        """Name the prompts a render of this node means, so an edit cannot reuse another one's result."""
        import hashlib
        # The prompts belong in the fingerprint: the owner edits them to change what the render says,
        # so a cached chunk generated with other prompts cannot stand in for this one. A digest keeps
        # the manifest small.
        digest = hashlib.sha256(str(self.text or "").encode("utf-8")).hexdigest()[:16]
        return {"provider": "legacy-chunk-prompts", "chained": type(self.provider).__name__ if self.provider is not None else None, "prompt_digest": digest}

    def create_session(self, **kwargs):
        """Implement the common provider contract without starting a model."""
        return self

    def bundle(self):
        """Return this editor's prompts as a chunk bundle, re-reading the text whenever it changed."""
        if self._bundle is None or self._bundle_text != self.text:
            self._bundle = ChunkPromptBundle.parsed(self.text)
            self._bundle_text = self.text
        return self._bundle

    def prompts(self):
        """Return every chunk's own text, rejecting missing, duplicate, unordered or empty chunks."""
        return self.bundle().video_texts()

    def phase_prompts(self, number):
        """Return the sub-chunk texts authored for one chunk, keyed by phase number."""
        listed = self.bundle().subchunks(number)
        return {position: text for position, text in enumerate(listed, 1) if text}

    def get_chunk_prompt(self, number, previous_audio_transcription=None, prompt_stage="video"):
        """Return the authored text for one stage: its own, or the chunk's when it has none."""
        if prompt_stage not in ("audio", "video"):
            raise ValueError("Chunk prompt stage must be audio or video")
        bundle = self.bundle()
        return bundle.audio(number) if prompt_stage == "audio" else bundle.video(number)

    @classmethod
    def format(cls, prompts, phases=None, audio=None):
        """Write the editor text for prompts that came from a producer that holds no markers."""
        subchunks = []
        for index, prompt in enumerate(prompts or ()):
            authored = {}
            if phases is not None and index < len(phases):
                authored = phases[index] or {}
            position_count = max([int(key) for key in authored] or [0])
            listed = [""] * position_count
            for number, text in authored.items():
                listed[int(number) - 1] = str(text or "")
            subchunks.append(listed)
        return ChunkPromptBundle.from_chunks(prompts, audio, subchunks).formatted()


class HREndlessLegacyChunkPrompts(io.ComfyNode):
    """Prepare editable legacy prompts for a connected Endless sampler."""

    @classmethod
    def define_schema(cls):
        """Expose one persistent multiline editor and the common provider output."""
        return io.Schema(node_id="HREndlessLegacyChunkPrompts", display_name="HR Endless Pre-production — Legacy Chunk Prompts", category="sampling/custom_sampling", inputs=[io.String.Input("chunk_prompts", default="", multiline=True), HRPreProduction.Input("pre_production", optional=True, tooltip="Optional director this node taps: with an empty editor the render runs it as if it were wired to the sampler, and the prompts it used are written back here.")], hidden=[io.Hidden.unique_id], outputs=[HRPreProduction.Output(display_name="pre_production"), io.String.Output(display_name="prompt")])

    @classmethod
    def execute(cls, chunk_prompts="", pre_production=None, unique_id=None):
        """Return the editor contents without loading any inference model.

        The text output is the editor's own text, markers and all, so anything downstream can read
        the prompts as they stand or split them the way the sampler does.
        """
        return io.NodeOutput(LegacyChunkPrompts(chunk_prompts, pre_production, unique_id), chunk_prompts)


class HREndlessLegacyPromptBake(io.ComfyNode):
    """Internal output used by the editor's prompt-only queue action."""

    @classmethod
    def define_schema(cls):
        """Take the sampler's own sources and read the layout off them, never off the graph."""
        return io.Schema(node_id="HREndlessLegacyPromptBake", category="sampling/custom_sampling", is_dev_only=True, is_output_node=True, inputs=[io.Latent.Input("latent_image"), io.Guider.Input("guider"), io.String.Input("prompt", force_input=True), io.Float.Input("fps", default=24.0), io.Int.Input("chunk_frames", default=124), io.Int.Input("video_continuation", default=22), io.String.Input("video_continuation_method"), io.String.Input("chunk_type"), io.String.Input("target_node"), io.String.Input("request_id")], outputs=[])

    @staticmethod
    def reference_refs(guider):
        """Read the reference blocks the conditioner already recorded for this clip.

        The sampler reads them from the positive conditioning's own metadata, so the baker reads
        them the same way; a conditioner that records nothing simply contributes no references.
        """
        positive = (getattr(guider, "original_conds", None) or {}).get("positive") or ()
        first = positive[0] if positive else None
        if first is None:
            return ()
        # The sampler reads the metadata straight off the first positive entry; a conditioner that
        # wraps it in ComfyUI's own (tensor, metadata) pair is read either way, and one that records
        # nothing simply contributes no references.
        fields = first if isinstance(first, (list, tuple)) else (first,)
        metadata = next((field for field in reversed(fields) if isinstance(field, dict)), None)
        if metadata is None:
            return ()
        return tuple(ref for ref in metadata.get("minimax_refs") or () if isinstance(ref, dict))

    @classmethod
    def execute(cls, latent_image, guider, prompt, fps, chunk_frames, video_continuation, video_continuation_method, chunk_type, target_node, request_id):
        """Ask the sampler's own planner for the layout, then send the editable prompts to the browser."""
        from .. import nodes
        from server import PromptServer
        # The clip's own size, from the latent the sampler was given: the H3 latent carries video
        # and audio stacked, so the first half is the video grid and the last is the audio one.
        samples = latent_image["samples"]
        streams = samples.unbind()
        layout = nodes._chunk_prompt_layout(streams[0].shape[2], streams[-1].shape[-1], fps, chunk_frames, video_continuation, video_continuation_method, chunk_type, prompt, cls.reference_refs(guider))
        # The cutter's own structure: the chunk texts, the teacher-audio texts and one text per
        # sub-chunk, all as a provider-less render would encode them. The editor edits this text
        # form, and a connected node hands the same structure back to the sampler.
        bundle = layout["bundle"]
        # What each chunk, and each of its sub-chunks, holds, so the editor knows the boxes that
        # belong to this render even where a box is still empty.
        phases = []
        structure = []
        for index, chunk in enumerate(layout["active_plan"]):
            chunk_phases = chunk.get("phases") or (chunk,)
            authored = bundle.subchunks(index + 1)
            phases.append({number: authored[number - 1] for number in range(1, len(chunk_phases) + 1) if number - 1 < len(authored) and authored[number - 1]})
            structure.append({"frames": [[int(phase.get("frame_start", chunk.get("frame_start", 0))), int(phase.get("frame_end", chunk.get("frame_end", 0)))] for phase in chunk_phases]})
        PromptServer.instance.send_sync("hr_endless_legacy_prompts", {"node_id": target_node, "request_id": request_id, "text": bundle.formatted(), "structure": json.dumps({"taomate": bool(layout["use_taomate"]), "phases": structure, "audio": bool(layout["use_taomate"])})})
        return io.NodeOutput()
