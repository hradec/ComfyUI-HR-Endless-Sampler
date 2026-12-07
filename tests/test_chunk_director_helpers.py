from __future__ import annotations

import base64
import ast
import hashlib
import io as pyio
import importlib
import inspect
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from PIL import Image


PLUGIN_ROOT = Path(__file__).resolve().parents[1]
COMFY_ROOT = PLUGIN_ROOT.parents[1]
sys.path.insert(0, str(COMFY_ROOT))
sys.path.insert(0, str(PLUGIN_ROOT.parent))

nodes = importlib.import_module(PLUGIN_ROOT.name + ".nodes")
preview = importlib.import_module(PLUGIN_ROOT.name + ".preview")


class _FakeVAE:
    def decode(self, _latent):
        return torch.zeros((39, 2, 2, 3), dtype=torch.float32)


class _IndexedFakeVAE:
    def decode(self, _latent):
        return torch.arange(39, dtype=torch.float32).reshape(39, 1, 1, 1).expand(39, 2, 2, 3)


class _FakeAudioVAE:
    audio_sample_rate = 8000

    def decode(self, _latent):
        return torch.ones((1, 12000, 2), dtype=torch.float32)


class ChunkDirectorHelperTest(unittest.TestCase):
    def test_the_chunk_bundle_is_the_one_structure_every_consumer_reads(self):
        """A chunk carries a video text, an audio text and one text per sub-chunk, all editable."""
        module = importlib.import_module(PLUGIN_ROOT.name + ".python.chunk_prompts")
        text = module.ChunkPromptBundle.from_chunks(
            ["summary: One.\n\ndetailed_description: chunk one.", "summary: Two.\n\ndetailed_description: chunk two."],
            ["summary: One.\n\ndetailed_description: chunk one, heard.", None],
            [["phase one text", "phase two text"], []],
        )
        read = module.ChunkPromptBundle.parsed(text.formatted())
        self.assertEqual(read.to_json(), text.to_json(), "the text form is the structure's own serialization")
        self.assertEqual(read.video(1), "summary: One.\n\ndetailed_description: chunk one.")
        self.assertEqual(read.audio(1), "summary: One.\n\ndetailed_description: chunk one, heard.")
        # A chunk with no audio of its own has the chunk's text there, and no sub-chunks means one
        # entry of the chunk's own length, which is what a render without sub-chunks reads.
        self.assertEqual(read.audio(2), read.video(2))
        self.assertEqual(read.subchunks(2), [])
        self.assertEqual(read.subchunk(2, 1), read.video(2))
        self.assertEqual(read.subchunk(1, 2), "phase two text")
        # An empty sub-chunk box keeps its position, so one authored phase never slides onto another.
        authored = module.ChunkPromptBundle.parsed(module.ChunkPromptBundle.from_chunks(["chunk one"], None, [["", "only the second"]]).formatted())
        self.assertEqual(authored.subchunks(1), ["", "only the second"])
        self.assertEqual(authored.subchunk(1, 1), "chunk one")

    def test_the_teacher_audio_key_names_the_audio_text_a_chunk_is_sampled_with(self):
        """An edit to one chunk's audio prompt has to rename the pass it belongs to."""
        module = importlib.import_module(PLUGIN_ROOT.name + ".python.chunk_prompts")
        ticks = [122, 141]
        heard = module.ChunkPromptBundle.from_chunks(["chunk one", "chunk two"], ["no roar here", "and none here"], [[], []])
        edited = module.ChunkPromptBundle.from_chunks(["chunk one", "chunk two"], ["no roar here", "still none"], [[], []])
        untouched = module.ChunkPromptBundle.from_chunks(["chunk one", "chunk two"], ["no roar here", "and none here"], [[], []])
        self.assertNotEqual(nodes._teacher_audio_key(heard.audio_texts(), ticks), nodes._teacher_audio_key(edited.audio_texts(), ticks), "an audio edit rebuilds that pass")
        self.assertEqual(nodes._teacher_audio_key(heard.audio_texts(), ticks), nodes._teacher_audio_key(untouched.audio_texts(), ticks), "the same audio text is the same pass")
        # The digest names the audio stage's own texts, so a stored pass cannot answer for another.
        self.assertNotEqual(heard.digest(), edited.digest())
        self.assertEqual(heard.digest(), untouched.digest())

    def test_each_stage_publishes_its_own_prompt(self):
        """The preview shows the audio text and the video text in their own fields, never swapped."""
        node_id = "stage-prompt-publication-test"
        with preview._PREVIEW_CACHE_LOCK:
            preview._PREVIEW_CACHE.pop(node_id, None)
        preview._cache_payload({"node_id": node_id, "execution": 1, "action": "reset", "chunk_ranges": [{"chunk": 1, "start": 0, "end": 3}]})
        preview._cache_payload({"node_id": node_id, "execution": 1, "action": "chunk_metadata", "chunk": 0, "audio_teacher_prompt": "nothing roars in this take", "audio_teacher_prompt_planned": False})
        preview._cache_payload({"node_id": node_id, "execution": 1, "action": "chunk_metadata", "chunk": 0, "h3_prompt": "the tiger roars as it lands", "h3_prompt_planned": False})
        with preview._PREVIEW_CACHE_LOCK:
            stored = preview._PREVIEW_CACHE[node_id]["reset"]["chunk_ranges"][0]
        self.assertEqual(stored["audio_teacher_prompt"], "nothing roars in this take")
        self.assertEqual(stored["h3_prompt"], "the tiger roars as it lands")
        self.assertFalse(stored["audio_teacher_prompt_planned"])
        self.assertFalse(stored["h3_prompt_planned"])
        # Every audio-stage branch answers from a text this render owns: the owner's box, the text
        # this render derived, or the one a director authored for this very chunk.
        source = (PLUGIN_ROOT / "nodes.py").read_text(encoding="utf-8")
        self.assertIn("chunk_audio_prompt = prompt_bundle.audio(index + 1)", source)
        self.assertIn("chunk_audio_prompt = chunk_prompt", source)

    def test_manual_prompt_edits_invalidate_a_cached_run(self):
        """A render's prompts are part of what its cache means, so an edit cannot reuse the old run."""
        module = importlib.import_module(PLUGIN_ROOT.name + ".python.preproduction")
        before = module.LegacyChunkPrompts("old text").fingerprint()
        after = module.LegacyChunkPrompts("new text").fingerprint()
        self.assertNotEqual(before, after, "an edited prompt changes what the cache means")
        self.assertEqual(before, module.LegacyChunkPrompts("old text").fingerprint(), "the same prompts are the same run")
        root = Mock()
        loaded, reason = None, None
        for provider, expected in ((after, True), (before, False)):
            manifest = {"format": nodes.REPLAY_CACHE_FORMAT, "fingerprint": {"chunk_frames": 124, "pre_production": provider}}
            root.__truediv__ = Mock(return_value=Mock(read_text=Mock(return_value=json.dumps(manifest))))
            with patch.object(nodes, "_replay_cache_root", return_value=root), patch.object(nodes, "_replay_load_tensor_file", return_value={"video": "saved"}):
                cache = nodes._LastRunReplayCache()
                loaded, reason = cache.load_if_compatible({"chunk_frames": 124, "pre_production": after})
                self.assertIsNone(cache.load_if_compatible({"chunk_frames": 192, "pre_production": after})[0], "geometry still decides")
            if expected:
                self.assertIsNone(reason, "the run this render means is reused")
                self.assertEqual(loaded["initial"]["video"], "saved")
            else:
                self.assertIsNotNone(reason, "a run rendered with other prompts is obsolete")

    def test_manual_chunk_prompts_round_trip_and_validation(self):
        """Separators are removed without rewriting authored H3 text."""
        module = importlib.import_module(PLUGIN_ROOT.name + ".python.preproduction")
        prompts = ["summary: My opening.\n\ndetailed_description: [Shot 1] Wide camera.", "summary: My continuation.\n\ndetailed_description: [Shot 1] Keep my exact wording."]
        provider = module.LegacyChunkPrompts(module.LegacyChunkPrompts.format(prompts))
        self.assertEqual(provider.prompts(), prompts)
        self.assertEqual(provider.get_chunk_prompt(2), prompts[1])
        self.assertEqual(provider.get_chunk_prompt(2, previous_audio_transcription="spoken words", prompt_stage="audio"), prompts[1])
        with self.assertRaises(ValueError):
            provider.get_chunk_prompt(2, prompt_stage="unknown")
        with self.assertRaises(ValueError):
            provider.get_chunk_prompt(3)
        for invalid in ("", "No delimiter", module.LegacyChunkPrompts.format([""]), module.LegacyChunkPrompts.format(prompts).replace("Chunk 2", "Chunk 3")):
            with self.assertRaises(ValueError):
                module.LegacyChunkPrompts(invalid).prompts()

    def test_manual_prompt_bake_uses_native_layout_and_summary(self):
        """The button's backend emits a usable provider without diffusion."""
        module = importlib.import_module(PLUGIN_ROOT.name + ".python.preproduction")
        import server
        prompt = "summary: My opening.\n\ndetailed_description: [Shot 1] The camera is a closeup. She smiles."
        # The baker takes the sampler's own sources: a latent whose video grid spans 73 frames
        # (22 tokens of the H3 temporal pattern, video and audio nested as the native node builds
        # them) and a guider that recorded two references.
        import comfy.nested_tensor
        latent = {"samples": comfy.nested_tensor.NestedTensor((torch.zeros(1, 24, 22, 1, 1), torch.zeros(1, 32, 2, 122)))}
        metadata = {"minimax_refs": [{"kind": "image"}, {"kind": "video"}]}
        guider = SimpleNamespace(original_conds={"positive": [(torch.zeros(1), metadata)]})
        self.assertEqual([ref["kind"] for ref in module.HREndlessLegacyPromptBake.reference_refs(guider)], ["image", "video"])
        self.assertEqual(module.HREndlessLegacyPromptBake.reference_refs(SimpleNamespace(original_conds={})), ())
        # A custom conditioner may record its conditioning differently, or put something else where
        # the metadata goes; neither may cost the run, it simply carries no references.
        odd_entries = SimpleNamespace(original_conds={"positive": [(torch.zeros(1), "not a dictionary")]})
        self.assertEqual(module.HREndlessLegacyPromptBake.reference_refs(odd_entries), ())
        odd_blocks = SimpleNamespace(original_conds={"positive": [{"minimax_refs": ["opaque", {"kind": "audio"}]}]})
        self.assertEqual([ref["kind"] for ref in module.HREndlessLegacyPromptBake.reference_refs(odd_blocks)], ["audio"])
        with patch.object(server.PromptServer, "instance", Mock(), create=True) as instance:
            module.HREndlessLegacyPromptBake.execute(latent, guider, prompt, 24, 39, 5, nodes.VIDEO_CONTINUATION_METHOD_MASKED_AV, "chunk_frames", "42", "request")
        event, payload = instance.send_sync.call_args.args
        self.assertEqual(event, "hr_endless_legacy_prompts")
        self.assertEqual(payload["request_id"], "request")
        provider = module.LegacyChunkPrompts(payload["text"])
        plan = nodes._chunk_plan_without_overlap(nodes._video_steps(73), nodes._audio_steps(73), 39, 5)
        self.assertEqual(len(provider.prompts()), len(plan))
        self.assertIn("summary: My opening.", provider.get_chunk_prompt(1))
        self.assertNotIn("--8<--", provider.get_chunk_prompt(2))
        # What the button sends must be what the render would encode, chunk for chunk: both build
        # their texts from the same shared planner and the same summary helper, in the same order.
        layout = nodes._chunk_prompt_layout(22, nodes._audio_steps(73), 24, 39, 5, nodes.VIDEO_CONTINUATION_METHOD_MASKED_AV, "chunk_frames", prompt, module.HREndlessLegacyPromptBake.reference_refs(guider))
        # The continuation roles are written into the summary first, and the source's own global
        # sections then take that section over, exactly as the render does it.
        self.assertIn("keyframe completion", nodes._native_chunk_summary(layout, 1, prompt))
        native = [nodes._preserve_global_prompt_sections(nodes._native_chunk_summary(layout, index, prompt), prompt) for index in range(len(layout["active_plan"]))]
        # Read back through the provider on both sides: it trims the trailing space the helpers
        # leave, and nothing else.
        self.assertEqual(provider.prompts(), module.LegacyChunkPrompts(module.LegacyChunkPrompts.format(native)).prompts())
        # And the baker must not carry a second copy of the planning to drift away from it.
        with open(module.__file__, "r") as handle:
            baker = handle.read()
        for reimplementation in ("_chunk_plan(", "_chunk_plan_without_overlap(", "_planned_chunk_prompts(", "_chunk_summary_prompt("):
            self.assertNotIn(reimplementation, baker)
        self.assertEqual(module.HREndlessLegacyChunkPrompts.define_schema().node_id, "HREndlessLegacyChunkPrompts")
        # The provider also hands its text out, verbatim, so a workflow can read the prompts it holds.
        schema = module.HREndlessLegacyChunkPrompts.define_schema()
        self.assertEqual([output.display_name for output in schema.outputs], ["pre_production", "prompt"])
        self.assertEqual(schema.outputs[1].io_type, "STRING")
        held = "--8<--[ Chunk 1 ]--8<--------8<---------8<--------\nsummary: My opening."
        provider, text_out = module.HREndlessLegacyChunkPrompts.execute(held).result
        self.assertEqual(text_out, held)
        self.assertEqual(provider.prompts(), ["summary: My opening."])
        self.assertTrue(module.HREndlessLegacyPromptBake.define_schema().is_output_node)
        # The labels the continuation prompts carry come from those references, so a missing
        # conditioner read would quietly cost every placeholder its number.
        for kinds, expected in ((["image", "video"], ["<Video 2>", "<Picture 2>"]),):
            metadata = {"minimax_refs": [{"kind": kind} for kind in kinds]}
            guider = SimpleNamespace(original_conds={"positive": [(torch.zeros(1), metadata)]})
            layout = nodes._chunk_prompt_layout(22, nodes._audio_steps(73), 24, 39, 5, nodes.VIDEO_CONTINUATION_METHOD_VIDEO1, "chunk_frames", prompt, module.HREndlessLegacyPromptBake.reference_refs(guider))
            summary = nodes._native_chunk_summary(layout, 1, prompt)
            for label in expected:
                self.assertIn(label, summary)
            with patch.object(server.PromptServer, "instance", Mock(), create=True) as instance:
                module.HREndlessLegacyPromptBake.execute(latent, guider, prompt, 24, 39, 5, nodes.VIDEO_CONTINUATION_METHOD_VIDEO1, "chunk_frames", "42", "request")
            # Whatever the provider carries is what the render builds, labels and all, and every
            # sub-chunk opens on its own chunk's text so there is something to edit.
            sent = instance.send_sync.call_args.args[1]
            render_texts = [nodes._preserve_global_prompt_sections(nodes._native_chunk_summary(layout, index, prompt), prompt) for index in range(len(layout["active_plan"]))]
            copies = [{number: text for number in range(1, len(chunk.get("phases") or (chunk,)) + 1)} for chunk, text in zip(layout["active_plan"], render_texts)]
            # A TaoMate layout is asked twice per chunk, so each chunk opens on a copy of its own text
            # for the audio stage; without one there is no audio section to write.
            audio = list(render_texts) if layout["use_taomate"] else None
            self.assertEqual(sent["text"], module.LegacyChunkPrompts.format(render_texts, copies, audio))
            self.assertEqual(module.LegacyChunkPrompts(sent["text"]).get_chunk_prompt(1, prompt_stage="audio"), render_texts[0].strip())
            self.assertEqual(sent["text"].count("audio ]"), len(render_texts) if layout["use_taomate"] else 0)
            structure = json.loads(sent["structure"])
            self.assertEqual(structure["taomate"], bool(layout["use_taomate"]))
            self.assertEqual(len(structure["phases"]), len(layout["active_plan"]))
        # A TaoMate layout is the one that asks a chunk twice, so it is the one whose audio sections
        # the button fills: one per chunk, opening on that chunk's own text.
        with patch.object(server.PromptServer, "instance", Mock(), create=True) as instance:
            module.HREndlessLegacyPromptBake.execute(latent, guider, prompt, 24, 124, 22, nodes.VIDEO_CONTINUATION_METHOD_TAOMATE, "chunk_frames", "42", "request")
        tapped = instance.send_sync.call_args.args[1]["text"]
        tao_provider = module.LegacyChunkPrompts(tapped)
        self.assertEqual(tapped.count("audio ]"), len(tao_provider.prompts()))
        self.assertEqual(tao_provider.get_chunk_prompt(1, prompt_stage="audio"), tao_provider.get_chunk_prompt(1, prompt_stage="video"))
        # The audio section must not swallow the sub-chunk sections that follow it: a chunk keeps
        # both, and its audio prompt is one copy of its own text, not the sub-chunks run together.
        tao_bundle = tao_provider.bundle()
        self.assertTrue(any(any(tao_bundle.subchunks(number)) for number in range(1, tao_bundle.chunk_count() + 1)), "the sub-chunks survived the audio section")
        self.assertEqual(tao_bundle.audio(1).count("detailed_description"), 1, "one copy of the chunk text, not the sub-chunks run together")
        # The editor text is the bundle's text form and nothing else: reading it back gives the
        # same structure, so the node and the render cannot disagree about what was written.
        self.assertEqual(module.LegacyChunkPrompts(tao_bundle.formatted()).bundle().to_json(), tao_bundle.to_json())

        # The Video1 method cannot work without references at all, and says so the way the render does.
        bare = SimpleNamespace(original_conds={"positive": [(torch.zeros(1), {"minimax_refs": []})]})
        with self.assertRaisesRegex(ValueError, "requires positive conditioning"):
            nodes._chunk_prompt_layout(22, nodes._audio_steps(73), 24, 39, 5, nodes.VIDEO_CONTINUATION_METHOD_VIDEO1, "chunk_frames", prompt, module.HREndlessLegacyPromptBake.reference_refs(bare))

    def test_a_legacy_node_taps_the_director_wired_into_it(self):
        """An empty legacy node hands the render to its own pre-production input and keeps the prompts."""
        module = importlib.import_module(PLUGIN_ROOT.name + ".python.preproduction")
        nodes = importlib.import_module(PLUGIN_ROOT.name + ".nodes")
        schema = module.HREndlessLegacyChunkPrompts.define_schema()
        self.assertIn("pre_production", [entry.id for entry in schema.inputs])
        from comfy_api.latest import io as comfy_io
        self.assertIn(comfy_io.Hidden.unique_id, schema.hidden)
        chained = module.GemmaPreProduction(cache_gemma_preproduction=True)
        provider, _text = module.HREndlessLegacyChunkPrompts.execute("", chained, "77").result
        self.assertIs(provider.provider, chained, "the provider travels with the node")
        self.assertEqual(provider.node_id, "77")
        self.assertEqual(provider.text, "")
        # Which director a run uses, and which node is written back to: the rule in one place.
        empty_tap = module.LegacyChunkPrompts("", chained, "77")
        director, written_to = nodes._tapped_provider(empty_tap)
        self.assertIs(director, chained)
        self.assertIs(written_to, empty_tap)
        held = module.LegacyChunkPrompts("chunk one", chained, "77")
        self.assertIs(nodes._tapped_provider(held)[0], held, "a filled editor is its own director")
        self.assertIsNone(nodes._tapped_provider(held)[1])
        self.assertIs(nodes._tapped_provider(module.LegacyChunkPrompts("", None, "77"))[0].text, "")
        plain = module.GemmaPreProduction()
        self.assertIs(nodes._tapped_provider(plain)[0], plain, "a director wired straight to the sampler is untouched")
        self.assertIsNone(nodes._tapped_provider(plain)[1])
        # The prompts a render used, assembled into the editor's own format, sub-chunks and all.
        written = nodes._tapped_prompt_text({1: "chunk one", 2: "chunk two"}, {2: {1: "chunk two, phase one"}})
        self.assertEqual(written, module.LegacyChunkPrompts.format(["chunk one", "chunk two"], [{}, {1: "chunk two, phase one"}]))
        self.assertEqual(module.LegacyChunkPrompts(written).prompts(), ["chunk one", "chunk two"])
        self.assertEqual(module.LegacyChunkPrompts(written).phase_prompts(2), {1: "chunk two, phase one"})
        self.assertEqual(nodes._tapped_prompt_text({}, {}), "")
        # And it is addressed at the node and carries no request id, because it is not an answer
        # to the button.
        import server
        with patch.object(server.PromptServer, "instance", Mock(), create=True) as instance:
            nodes._write_back_tapped_prompts(SimpleNamespace(node_id="77"), {1: "chunk one"}, {})
        event, payload = instance.send_sync.call_args.args
        self.assertEqual(event, "hr_endless_legacy_prompts")
        self.assertEqual(payload["node_id"], "77")
        self.assertEqual(payload["request_id"], "")
        self.assertEqual(payload["text"], module.LegacyChunkPrompts.format(["chunk one"], [{}]))

    def test_the_audio_stage_has_its_own_section(self):
        """A chunk may carry the prompt its teacher-audio pass is asked with, beside its sub-chunks."""
        module = importlib.import_module(PLUGIN_ROOT.name + ".python.preproduction")
        text = module.LegacyChunkPrompts.format(["chunk one", "chunk two"], [{1: "phase one"}], ["", "spoken audio prompt"])
        provider = module.LegacyChunkPrompts(text)
        self.assertEqual(provider.prompts(), ["chunk one", "chunk two"])
        self.assertEqual(provider.phase_prompts(1), {1: "phase one"})
        # The audio stage reads its own text, and falls back to the chunk's when there is none.
        self.assertEqual(provider.get_chunk_prompt(2, prompt_stage="audio"), "spoken audio prompt")
        self.assertEqual(provider.get_chunk_prompt(1, prompt_stage="audio"), "chunk one")
        self.assertEqual(provider.get_chunk_prompt(2, prompt_stage="video"), "chunk two")
        # A section emptied by the editor is absent, so the chunk speaks for both stages again.
        blank = module.LegacyChunkPrompts(module.LegacyChunkPrompts.format(["chunk one"], None, ["   "]))
        self.assertEqual(blank.get_chunk_prompt(1, prompt_stage="audio"), "chunk one")
        self.assertNotIn("audio", blank.text)

    def test_subchunk_sections_parse_and_an_authored_phase_wins(self):
        """A sub-chunk section is optional text, and the render prefers it over what it derives."""
        module = importlib.import_module(PLUGIN_ROOT.name + ".python.preproduction")
        nodes = importlib.import_module(PLUGIN_ROOT.name + ".nodes")
        text = module.LegacyChunkPrompts.format(["chunk one", "chunk two"], [{1: "first phase rewritten"}, {}])
        provider = module.LegacyChunkPrompts(text)
        self.assertEqual(provider.prompts(), ["chunk one", "chunk two"])
        self.assertEqual(provider.phase_prompts(1), {1: "first phase rewritten"})
        self.assertEqual(provider.phase_prompts(2), {})
        self.assertEqual(provider.get_chunk_prompt(2), "chunk two")
        # A phase left empty by the editor is simply absent, so the render keeps its own handling.
        blank = module.LegacyChunkPrompts(module.LegacyChunkPrompts.format(["chunk one"], [{1: "   "}]))
        self.assertEqual(blank.phase_prompts(1), {})
        # What the sampler will use for each phase, and how equal texts share one encode.
        chunk = {"phases": [{"video_start": 0, "frame_end": 72}, {"video_start": 73, "frame_end": 145}]}
        authored = nodes._authored_phase_prompts(provider.bundle(), 1, chunk)
        self.assertEqual(authored, {1: "first phase rewritten"})
        authored.update({2: "first phase rewritten"})
        self.assertEqual(nodes._phase_text_groups(authored), [("first phase rewritten", [1, 2])])
        self.assertEqual(nodes._authored_phase_prompts(None, 1, chunk), {})

    def test_visual_condition_noise_setting_on_both_branches_without_mutating_source(self):
        """Every chunk propagates the configured visual noise, including CFG negative."""
        original = {"positive": [{"minimax_visual_cond_noise_aug": 0.999}], "negative": [{}]}
        updated = nodes._conditioning_for_chunk(original, 0, 39, (torch.zeros(1, 1, 1), {}))
        for branch in ("positive", "negative"):
            self.assertEqual(updated[branch][0]["minimax_visual_cond_noise_aug"], nodes.minimax_visual_cond_noise_aug)
        self.assertEqual(original["positive"][0]["minimax_visual_cond_noise_aug"], 0.999)
        self.assertNotIn("minimax_visual_cond_noise_aug", original["negative"][0])

    def test_dialogue_language_codes_cover_h3_stable_languages(self):
        """Use espeak variants for MiniMax H3's stable dialogue languages."""
        expected = {"Arabic": "ar", "Chinese": "cmn", "English": "en-us", "French": "fr-fr", "German": "de", "Italian": "it", "Japanese": "ja", "Korean": "ko", "Portuguese": "pt-br", "Russian": "ru", "Spanish": "es"}
        self.assertEqual({language: nodes._dialogue_language_code(language) for language in expected}, expected)

    def test_audiosr_preview_copies_leave_original_audio_for_the_final_pass(self):
        """Preview processing must not feed enhanced samples into the final pass."""
        originals = [torch.full((1, 2, 320), 0.1), torch.full((1, 2, 320), 0.2)]
        seen = []

        def enhance(audio, **options):
            """Record the source and return visibly different 48 kHz preview data."""
            seen.append(audio["waveform"].clone())
            count = round(audio["waveform"].shape[-1] * 48000 / audio["sample_rate"])
            return {"waveform": torch.full((1, 2, count), 0.9), "sample_rate": 48000}

        with patch.object(nodes, "fix_audio", side_effect=enhance), patch.object(nodes.comfy.model_management, "unload_all_models"), patch.object(nodes.comfy.model_management, "soft_empty_cache"):
            for original in originals:
                waveform, rate, overlap = nodes._enhance_decoded_audio(original, 32000, enabled=True)
                self.assertEqual(rate, 48000)
                self.assertEqual(waveform.shape[-1], 480)
                self.assertIsNone(overlap)
            complete_original = torch.cat(originals, dim=-1)
            waveform, rate, _overlap = nodes._enhance_decoded_audio(complete_original, 32000, enabled=True)
            self.assertTrue(torch.equal(seen[-1], complete_original))
            self.assertEqual(waveform.shape[-1], 960)
            self.assertTrue(torch.equal(originals[0], torch.full((1, 2, 320), 0.1)))
            self.assertTrue(torch.equal(originals[1], torch.full((1, 2, 320), 0.2)))

    def test_chunk_summary_keeps_opening_verbatim_and_replaces_later_reference_roles(self):
        """Old first-frame/video/audio tasks must not leak into later summaries."""
        original = "subject_definitions:\nAlice.\nsummary: [keyframe completion + audio reference]\n<Picture 1> is first frame. Use <Video 1> and <Audio 1>.\n\ndetailed_description: [Shot 1] Alice speaks."
        rewritten = "subject_definitions:\nAlice.\nsummary: A director replacement.\n\ndetailed_description: Alice continues."
        first = nodes._chunk_summary_prompt(rewritten, original, False)
        self.assertIn(original[original.index("summary:"):original.index("detailed_description:")], first)
        self.assertIn("detailed_description: Alice continues.", first)
        for current in (original, rewritten):
            later = nodes._chunk_summary_prompt(current, original, True, picture_label="<Picture 2>", video_label="<Video 2>", audio_label="<Audio 2>")
            summary = later[later.index("summary:"):later.index("detailed_description:")]
            self.assertIn("[video continuation + audio reference + keyframe completion]", summary)
            self.assertIn("<Picture 2> serves as first frame of target video.", summary)
            self.assertIn("the previous video's audio", summary)
            self.assertNotIn("chunk", summary.lower())
            for old in ("<Picture 1>", "<Video 1>", "<Audio 1>", "A director replacement"):
                self.assertNotIn(old, summary)
            masked = nodes._chunk_summary_prompt(current, original, True, audio_label="<Audio 2>", boundary_keyframe=True)
            summary = masked[masked.index("summary:"):masked.index("detailed_description:")]
            self.assertNotIn("<Picture", summary)
            self.assertNotIn("video continuation", summary)
        self.assertEqual(nodes._chunk_summary_prompt("detailed_description: Plain.", "detailed_description: Plain.", False), "detailed_description: Plain.")

    def test_local_planner_owns_each_source_action_once(self):
        """Each action unit reaches exactly one chunk, never two and never none."""
        prompt = (
            "summary: original task\n\n"
            "detailed_description: [Shot 1] Initial source prose remains complete. "
            "A second source action remains present.\n\n"
            "overall_soundscape: quiet room"
        )
        plan = [
            {"frame_start": 0, "frame_end": 48, "output_trim_frames": 0},
            {"frame_start": 48, "frame_end": 96, "output_trim_frames": 0},
        ]
        planned = nodes._planned_chunk_prompts(prompt, plan, plan, 24.0, 0, False, False, True, 1, 1, legacy=True)

        # Ownership replaced the old rule where the first video carried the whole
        # description and later chunks sliced it again, which is what repeated a
        # source sentence across chunks.
        self.assertIn("Initial source prose remains complete.", planned[0][0])
        self.assertNotIn("A second source action remains present.", planned[0][0])
        self.assertIn("A second source action remains present.", planned[1][0])
        self.assertNotIn("Initial source prose remains complete.", planned[1][0])

    def test_local_opening_body_keeps_visual_prose_but_times_dialogue(self):
        """Chunk 1 cannot repeat dialogue that belongs to a later video."""
        body = "Complete opening visual prose. <Subject 1> (S1) says: <d>[English] one two three four.</d>"
        words = list(nodes.re.finditer(r"\S+", "one two three four."))
        with patch.object(nodes, "_dialogue_word_weights", return_value=tuple(zip(words, (1.0, 1.0, 1.0, 1.0)))):
            opening = nodes._legacy_opening_body_with_timed_dialogue(body, 0, 4, 0, 2, 1)

        self.assertIn("Complete opening visual prose.", opening)
        self.assertIn("one two", opening)
        self.assertNotIn("three four.", opening)

    def test_first_legacy_chunk_keeps_the_source_static_camera_sentence(self):
        prompt = (
            "summary: Opening.\n\n"
            "detailed_description: [Shot 1] The camera stays static at the same position from start to end of the shot. "
            "<Subject 1> (S1) says: <d>[English] One two three four.</d>"
        )
        plan = [
            {"frame_start": 0, "frame_end": 24, "output_trim_frames": 0},
            {"frame_start": 24, "frame_end": 48, "output_trim_frames": 0},
        ]
        planned = nodes._planned_chunk_prompts(prompt, plan, plan, 24, 0, False, False, False, 1, 1, legacy=True)

        self.assertIn("The camera stays static at the same position from start to end of the shot.", planned[0][0])
        self.assertIn("The camera stays fixed in the stablished frame.", planned[1][0])

    def test_continuation_drops_complete_opening_picture_instruction_before_slicing(self):
        """An opening setup stays with its own chunk and never dangles later."""
        setup = "Starts with <Picture 1> as the exact first frame for the target video, and the camera stays static at <Picture 1> stablished position for the entire duration of the shot."
        body = setup + " She smiles warmly."
        # The setup configures the opening, so it is one-time prose rather than a
        # camera state that repeats, and ownership gives it to the first window.
        table = nodes._legacy_action_plan(nodes._legacy_visual_body(body), 0, 240, ((0, 120), (120, 240)), 24.0)
        self.assertIn(setup, table[(0, 120)])
        self.assertNotIn("<Picture 1>", table[(120, 240)])
        # The action itself lands in exactly one chunk; which side of a seam it
        # falls on is the clock's business, not the prompt's.
        self.assertEqual(sum("She smiles warmly." in text for text in table.values()), 1)
        long_sentence = "The subject " + "very " * 40 + "slowly turns around."
        sliced = nodes._legacy_shot_body_for_range(long_sentence, 0, 240, 120, 240)
        self.assertEqual(sliced.strip(), long_sentence)

    def test_camera_establishment_is_exclusive_per_source_shot(self):
        """A new shot establishes its camera even when it starts mid-chunk."""
        prompt = "detailed_description: [Shot 1] The camera is a frontal closeup. She smiles. [Shot 2] At 00:03.000, The camera is a side view. He waves."
        plan = [{"frame_start": start, "frame_end": start + 48, "output_trim_frames": 0} for start in (0, 48, 96)]
        planned = nodes._planned_chunk_prompts(prompt, plan, plan, 24, 0, False, False, False, 1, 1, legacy=True)
        automatic = "The camera stays fixed in the stablished frame."
        self.assertIn("frontal closeup", planned[0][0])
        self.assertNotIn(automatic, planned[0][0])
        self.assertNotIn("frontal closeup", planned[1][0])
        self.assertIn("side view", planned[1][0])
        self.assertEqual(planned[1][0].count(automatic), 1)
        self.assertNotIn("side view", planned[2][0])
        self.assertEqual(planned[2][0].count(automatic), 1)

    def test_video1_last_frame_is_an_ordinary_picture_reference(self):
        """Qwen and H3 receive the same final frame without a target keyframe."""
        frames = torch.arange(3, dtype=torch.float32).reshape(3, 1, 1, 1).expand(3, 32, 64, 3) / 4.0
        vae = Mock()
        vae.encode.return_value = torch.ones((1, 24, 1, 2, 4))
        item, ref = nodes._last_frame_picture_reference(vae, frames, 64, 32)
        self.assertTrue(torch.equal(item["data"], frames[-1:]))
        self.assertIs(vae.encode.call_args.args[0], item["data"])
        self.assertEqual((ref["kind"], ref["latent_h"], ref["latent_w"]), ("image", 2, 4))
        original = {"positive": [{"cross_attn": None, "minimax_refs": [{"kind": "image"}]}]}
        clip = Mock()
        nodes._prompt_tokens(clip, "summary: test", frames[:1], original["positive"], 64, 32, True, [item])
        refs = clip.tokenize.call_args.kwargs["minimax_ref_items"]
        self.assertEqual([entry["type"] for entry in refs], ["image", "image"])
        self.assertIs(refs[-1], item)
        linear_ref = {"kind": "image", "latent": torch.full((1,), 0.25)}
        conds = nodes._conditioning_for_chunk(original, 39, 78, (torch.ones((1, 2, 3)), {}), video_refs=[ref], replacement_refs=[linear_ref])
        self.assertIs(conds["positive"][0]["minimax_refs"][0], linear_ref)
        self.assertIs(conds["positive"][0]["minimax_refs"][-1], ref)
        self.assertNotIn("minimax_keyframes", conds["positive"][0])
        self.assertEqual(len(original["positive"][0]["minimax_refs"]), 1)

    def test_video1_first_frame_summary_preserves_tasks_and_is_idempotent(self):
        """The exact picture role survives authored summaries and absent summaries."""
        for summary in ("summary: [video continuation + audio reference] Continue the scene.\n\n", "summary: Continue the scene.\n\n", ""):
            prompt = "subject_definitions:\n<Subject 1> is Alice.\n\n" + summary + "detailed_description: Alice talks.\noverall_soundscape: Wind."
            result = nodes._first_frame_picture_prompt(prompt, "<Picture 3>")
            self.assertIn("keyframe completion", result)
            self.assertEqual(result.count("<Picture 3> serves as first frame of target video."), 1)
            self.assertIn("detailed_description: Alice talks.\noverall_soundscape: Wind.", result)
            self.assertEqual(nodes._first_frame_picture_prompt(result, "<Picture 3>"), result)
            if "video continuation" in summary:
                self.assertIn("[video continuation + audio reference + keyframe completion]", result)

    def test_legacy_static_camera_checks_both_slices(self):
        """Motion in either description prevents the static-camera prefix."""
        still = "summary: Camera zooms in the source.\ndetailed_description: [Shot 1] She speaks."
        sentence = "The camera stays fixed in the stablished frame."
        result = nodes._legacy_static_camera_prompt(still)
        self.assertIn("[Shot 1] " + sentence + " She speaks.", result)
        self.assertEqual(nodes._legacy_static_camera_prompt(result), result)
        moving = "detailed_description: The camera slowly zooms out."
        self.assertEqual(nodes._legacy_static_camera_prompt(still, moving), still)
        self.assertEqual(nodes._legacy_static_camera_prompt(moving, still), moving)
        self.assertIn(sentence, nodes._legacy_static_camera_prompt("detailed_description: No camera movement. She runs."))

    def test_legacy_static_camera_replaces_the_repeated_full_shot_instruction(self):
        """A sliced static shot has one local camera instruction."""
        prompt = "detailed_description: The camera stays static at the same position from start to end of the shot. She speaks."
        result = nodes._legacy_static_camera_prompt(prompt)
        self.assertNotIn("at the same position from start to end", result)
        self.assertEqual(result.count("The camera stays fixed in the stablished frame."), 1)

    def test_legacy_dialogue_keeps_tags_and_continues_without_repeated_words(self):
        """Whole words have one owner; every emitted utterance closes its tags."""
        body = "Camera stays static. <Subject 1> (S1) says: <d>[English] One two three, four five six seven eight.</d>"
        fragments = [nodes._legacy_shot_body_for_range(body, 0, 240, start, start + 24, 24) for start in range(0, 240, 24)]
        words = []
        for fragment in fragments:
            self.assertEqual(fragment.count("<d>"), fragment.count("</d>"))
            if "<d>" in fragment:
                self.assertIn("<Subject 1> (S1) says: <d>[English]", fragment)
                words.extend(fragment.split("[English]", 1)[1].split("</d>", 1)[0].split())
        self.assertEqual(words, "One two three, four five six seven eight.".split())
        self.assertNotEqual(fragments[0], fragments[1])

    def test_legacy_dialogue_normalizes_internal_line_breaks(self):
        """H3 receives one continuous spoken line per dialogue fragment."""
        body = "<Subject 1> (S1) says: <d>[English] one two.\n\nthree four.</d>"
        fragment = nodes._legacy_shot_body_for_range(body, 0, 240, 0, 240, 24)
        spoken = fragment.split("[English]", 1)[1].split("</d>", 1)[0]
        self.assertEqual(spoken, "one two. three four.")

    def test_legacy_dialogue_uses_the_global_clock_without_restarting_later_chunks(self):
        """Later physical slices retain only their source-clock words and no opening silence."""
        body = "<Subject 1> starts the video in silence for 00:01.00, then (S1) says: <d>[English] One two three four five six seven eight nine ten.</d>"
        first = nodes._legacy_shot_body_for_range(body, 0, 240, 0, 48, 24)
        later = nodes._legacy_shot_body_for_range(body, 0, 240, 48, 96, 24)
        self.assertNotIn("already in progress", first)
        self.assertNotIn("already in progress", later)
        self.assertNotIn("start the video in silence", later.lower())
        self.assertNotIn("One two", later)

    def test_legacy_dialogue_honors_explicit_opening_silence_on_the_global_clock(self):
        """A source timing instruction delays speech once, instead of every chunk."""
        body = "<Subject 1> starts the video in silence for 00:01.00, then (S1) says: <d>[English] One two three four.</d>"
        silent = nodes._legacy_shot_body_for_range(body, 0, 240, 0, 24, 24)
        speaking = nodes._legacy_shot_body_for_range(body, 0, 240, 24, 72, 24)
        self.assertNotIn("<d>", silent)
        self.assertIn("<d>[English]One", speaking)
        self.assertNotIn("start the video in silence", speaking.lower())

    def test_phoneme_timed_dialogue_contract_is_word_exact_and_chunk_owned(self):
        """The verifier receives the same split, and the split lands on a phrase end."""
        body = "<Subject 1> (S1) says: <d>[English] One two three four. Five six seven eight nine ten.</d>"
        chunks = [{"output_start": 0, "output_end": 120}, {"output_start": 120, "output_end": 240}]
        segments = nodes._deterministic_dialogue_segments(body, 0, 240, chunks, 24)
        words = [match.group(1).split("]", 1)[1].strip() for segment in segments for match in nodes.DIALOGUE_BLOCK.finditer(segment["content"])]
        self.assertEqual(" ".join(words).split(), "One two three four. Five six seven eight nine ten.".split())
        self.assertEqual([segment["chunk"] for segment in segments], [1, 2])
        # Each slice finishes on the phrase terminal, so H3 always has a stop.
        for segment in segments:
            self.assertTrue(nodes._preview_subtitle(segment["content"]).endswith("."), segment["content"])
        source_shots, request = nodes._gemma_preproduction_request("detailed_description: " + body, [(0, 0, 240, body)], [{"frame_start": 0, "frame_end": 120, "output_trim_frames": 0}, {"frame_start": 120, "frame_end": 240, "output_trim_frames": 0}], 24, False)
        self.assertEqual(source_shots[0]["deterministic_dialogue_segments"], segments)
        self.assertEqual([(item["output_start"], item["output_end"]) for item in request["chunks"]], [(0, 120), (120, 240)])

    def test_the_pace_bands_are_relative_to_the_shots_own_pace(self):
        """A chunk is asked for the pace its own words need next to the shot's own."""
        pace = 0.63
        band = nodes._dialogue_delivery_instruction
        self.assertIsNone(band(pace, pace))
        self.assertIsNone(band(pace * 1.10, pace))
        self.assertEqual(band(pace * 1.20, pace), "speaking a little faster than usual")
        self.assertEqual(band(pace * 1.42, pace), "speaking quickly")
        self.assertEqual(band(pace * 1.60, pace), "speaking very quickly, rushing the words")
        self.assertEqual(band(pace * 1.10 + 0.01, pace), "speaking a little faster than usual")
        self.assertEqual(band(pace * 0.89, pace), "speaking slowly, with pauses")
        # The owner's own monologue: the densest chunk of the shot is asked to speed up
        # and the sparsest to slow down, whatever their absolute rate is.
        self.assertEqual(band(0.89, pace), "speaking quickly")
        self.assertEqual(band(0.42, pace), "speaking slowly, with pauses")
        self.assertEqual(band(0.70, pace), "speaking a little faster than usual")
        self.assertIsNone(band(0.58, pace))

    def test_a_whole_delivery_gains_no_instruction(self):
        """The owner's rule: a delivery the chunk holds whole is never told a pace."""
        # One group, two short words, all of it inside the first chunk: 0.1x where the
        # shot's own pace is 0.05x, so a cut piece here would be asked for a fast
        # delivery. A whole one is asked for nothing at all.
        body = "<Subject 1> (S1) says: <d>[English] one two.</d>"
        words = list(nodes.re.finditer(r"\S+", "one two."))
        ranges = ((0, 20), (20, 40))
        with patch.object(nodes, "_dialogue_word_weights", return_value=tuple(zip(words, (1.0, 1.0)))):
            _visual, first = nodes._legacy_dialogue_for_range(body, 0, 40, 0, 20, 1, ranges)
            _visual, second = nodes._legacy_dialogue_for_range(body, 0, 40, 20, 40, 1, ranges, 20)
        self.assertNotIn("Speaking", " ".join(first))
        self.assertNotIn("Speaking", " ".join(second))
        self.assertIn("<d>[English]one two.</d>", first[-1])

    def test_a_cut_delivery_is_asked_for_its_own_pace_next_to_the_shot(self):
        """A group cut across a boundary is the one that carries the instruction."""
        # One group, 22s of words in a 40s shot: the first chunk holds 2s of them and
        # the second the remaining 20s, so the shot's own pace is 0.55x.
        body = "<Subject 1> (S1) says: <d>[English] one two. three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty.</d>"
        words = list(nodes.re.finditer(r"\S+", "one two. three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty."))
        ranges = ((0, 20), (20, 40))
        with patch.object(nodes, "_dialogue_word_weights", return_value=tuple((word, 1.0) for word in words)):
            _visual, first = nodes._legacy_dialogue_for_range(body, 0, 40, 0, 20, 1, ranges)
            _visual, second = nodes._legacy_dialogue_for_range(body, 0, 40, 20, 40, 1, ranges, 20)
        # The owner's rule: nothing is said about speed before the start of a dialogue the
        # cutter cut, so the chunk that begins the delivery gets no instruction at all...
        self.assertNotIn("Speaking", " ".join(first))
        # ...while the chunk that continues it is dense next to the shot's pace and is
        # asked to speed up.
        self.assertIn("Speaking very quickly, rushing the words, <Subject 1> (S1) says: ", second[-1])

    def test_dialogue_word_crossing_a_boundary_belongs_to_its_end_chunk(self):
        """A word may start in a prefix, but its complete sound belongs later."""
        body = "<Subject 1> (S1) says: <d>[English] one two.</d>"
        words = list(nodes.re.finditer(r"\S+", "one two."))
        with patch.object(nodes, "_dialogue_word_weights", return_value=tuple(zip(words, (13.0, 11.0)))):
            _visual, first = nodes._legacy_dialogue_for_range(body, 0, 240, 0, 120, 1)
            _visual, second = nodes._legacy_dialogue_for_range(body, 0, 240, 120, 240, 1)
        self.assertEqual(first, [])
        self.assertIn("one two.", second[-1])

    def test_a_phrase_longer_than_its_window_is_handed_over_whole(self):
        """No chunk is told to continue a phrase an earlier chunk already finished."""
        body = "<Subject 1> (S1) says: <d>[English] one two three four.</d>"
        words = list(nodes.re.finditer(r"\S+", "one two three four."))
        ranges = ((0, 20), (20, 40))
        with patch.object(nodes, "_dialogue_word_weights", return_value=tuple(zip(words, (10.0, 10.0, 10.0, 10.0)))):
            _visual, first = nodes._legacy_dialogue_for_range(body, 0, 40, 0, 20, 1, ranges)
            _visual, second = nodes._legacy_dialogue_for_range(body, 0, 40, 20, 40, 1, ranges, 10)
        self.assertEqual(nodes._preview_subtitle(first[-1]), "one two three four.")
        # A phrase that overruns its window may only be restated by the next
        # chunk with words this chunk already spoke, so no word is ever lost.
        for item in second:
            if "<d>" in item:
                self.assertIn(nodes._preview_subtitle(item).strip(), "one two three four.")

    def test_audio_teacher_prompts_do_not_repeat_video_prefix_words(self):
        """A teacher segment contains only words owned by its new audio ticks."""
        prompt = "summary: Opening.\n\ndetailed_description: [Shot 1] <Subject 1> (S1) says: <d>[English] one two three four.</d>"
        plan = [{"frame_start": 0, "frame_end": 20, "output_trim_frames": 0}, {"frame_start": 15, "frame_end": 40, "output_trim_frames": 5}]
        words = list(nodes.re.finditer(r"\S+", "one two three four."))
        with patch.object(nodes, "_dialogue_word_weights", return_value=tuple((word, 10.0) for word in words)):
            prompts = nodes._planned_chunk_prompts(prompt, plan, plan, 1, 0, False, False, False, 1, 1, legacy=True, include_dialogue_prefix=False)
        # The phrase cannot be cut, so the earlier chunk speaks all of it and
        # the later chunk is silent rather than starting mid-phrase.
        self.assertEqual([nodes._preview_subtitle(item[0]) for item in prompts], ["one two three four.", ""])

    def test_dialogue_slice_leaves_its_gap_after_the_last_word(self):
        """A carried dialogue seam keeps one space on each side of the split."""
        self.assertEqual(nodes._dialogue_segment_text(["why", "this"]), "why this ")
        self.assertEqual(nodes._dialogue_segment_text(["and,"]), "and, ")
        self.assertEqual(nodes._dialogue_segment_text(["why"], carried_prefix=True), " why ")
        self.assertEqual(nodes._dialogue_segment_text(["finished."]), "finished.")
        body = "<Subject 1> (S1) says: <d>[English] one two three four.</d>"
        words = list(nodes.re.finditer(r"\S+", "one two three four."))
        with patch.object(nodes, "_dialogue_word_weights", return_value=tuple((word, 1.0) for word in words)):
            _visual, dialogue = nodes._legacy_dialogue_for_range(body, 0, 4, 0, 2, 1, ((0, 2), (2, 4)))
        self.assertIn("<d>[English]one two three four.</d>", dialogue[0])

    def test_a_phrase_is_never_cut_even_when_it_overruns_its_window(self):
        """One chunk owns the whole phrase, and the next chunk starts fresh or silent."""
        body = "<Subject 1> (S1) says: <d>[English] one two three four.</d>"
        words = list(nodes.re.finditer(r"\S+", "one two three four."))
        ranges = ((0, 2), (2, 4))
        with patch.object(nodes, "_dialogue_word_weights", return_value=tuple((word, 1.0) for word in words)):
            _visual, first = nodes._legacy_dialogue_for_range(body, 0, 4, 0, 2, 1, ranges)
            _visual, second = nodes._legacy_dialogue_for_range(body, 0, 4, 2, 4, 1, ranges, 2)
        self.assertEqual(nodes._preview_subtitle(first[0]), "one two three four.")
        self.assertEqual([item for item in second if "<d>" in item], [])

    def test_native_audio_feedback_moves_only_exact_boundary_words(self):
        """Clear omissions/overshoots alter the next chunk; uncertain ASR does not."""
        previous = "detailed_description: <Subject 1> (S1) says: <d>[English] one two.</d>"
        current = "detailed_description: <Subject 1> (S1) says: <d>[English] three four.</d>"
        self.assertIn("<d>[English] two. three four.</d>", nodes._reconcile_native_dialogue(previous, current, "one"))
        self.assertIn("<d>[English] four.</d>", nodes._reconcile_native_dialogue(previous, current, "one two three"))
        self.assertEqual(nodes._reconcile_native_dialogue(previous, current, "one something"), current)
        self.assertEqual(nodes._reconcile_native_dialogue(previous, current.replace("(S1)", "(S2)"), "one"), current.replace("(S1)", "(S2)"))
        self.assertEqual(nodes._reconcile_native_dialogue(previous, current, {"text": "one two three", "words": [{"probability": 0.2}]}), current)
        self.assertEqual(nodes._native_prompt_for_stage(current, "audio", previous, "one two three"), nodes._native_prompt_for_stage(current, "video", previous, "one two three"))
        with self.assertRaises(ValueError):
            nodes._native_prompt_for_stage(current, "unknown")

    def test_dialogue_transcript_comparison_ignores_case_and_punctuation(self):
        """Whisper's case, commas and trailing dots never decide a take."""
        self.assertEqual(nodes._dialogue_word_tokens('Aren\'t you, "fine"?!'), ["aren't", "you", "fine"])
        prompt = "detailed_description: <Subject 1> (S1) says: <d>[English] The birds are </d>"
        self.assertEqual(
            nodes._dialogue_word_tokens(nodes._preview_subtitle(prompt)),
            nodes._dialogue_word_tokens("The birds are..."),
        )

    def test_dialogue_transcript_comparison_tolerates_spelling_and_numbers(self):
        """A script's own misspelling, or a digit said aloud, is not a mismatch."""
        self.assertTrue(nodes._dialogue_same_word("agression", "aggression"))
        self.assertTrue(nodes._dialogue_same_word("seconds", "second"))
        self.assertTrue(nodes._dialogue_same_word("40", "forty"))
        self.assertTrue(nodes._dialogue_same_word("100", "one hundred"))
        self.assertTrue(nodes._dialogue_same_word("2,500", "two thousand five hundred"))
        self.assertFalse(nodes._dialogue_same_word("could", "while"))
        self.assertFalse(nodes._dialogue_same_word("of", "if"))
        self.assertFalse(nodes._dialogue_same_word("seconds", "secondly"))

    def test_teacher_take_matches_its_dialogue_despite_the_script_spelling(self):
        """The 09-25 chunks 1 and 2 mismatched on one letter of the script."""
        expected = "Someone asked me to keep talking for a whole minute. That's an act of agression."
        heard = "Someone asked me to keep talking for a whole minute. That's an act of aggression."
        self.assertTrue(nodes._teacher_take_matches_dialogue(expected, heard))
        self.assertTrue(nodes._teacher_take_matches_dialogue('of agression. Well, I could talk', 'of aggression. Well, I could talk.'))
        # A word left out, or replaced by another, is still a mismatch.
        self.assertFalse(nodes._teacher_take_matches_dialogue(expected, "Someone asked me to keep talking. That's an act of aggression."))
        self.assertFalse(nodes._teacher_take_matches_dialogue("Forty seconds? This is torture.", "40 seconds, this is torture, finally."))

    def test_transcript_confidence_gate_ignores_unsure_words(self):
        """A take Whisper is unsure about is not evidence that the dialogue must change."""
        self.assertTrue(nodes._transcript_is_certain({"text": "one"}))
        self.assertTrue(nodes._transcript_is_certain({"text": "one two", "words": [{"probability": 0.9}, {"probability": 0.7}]}))
        self.assertFalse(nodes._transcript_is_certain({"text": "one two three four", "words": [{"probability": 0.9}, {"probability": 0.1}, {"probability": 0.2}, {"probability": 0.1}]}))

    def test_tiny_preview_retries_after_an_allocation_failure(self):
        """An OOM costs one sub-chunk of the tiny preview, not the whole render."""
        session = preview._AccumulatedPreviewWrapper(1, 0, 75, 24, 1, "taeh3.safetensors")
        with patch.object(preview, "_TinyDecoder", return_value=SimpleNamespace(latent_channels=24)):
            session.decoder, session.decoder_oom = None, True
            self.assertIsNotNone(session._decoder())
            self.assertFalse(session.decoder_oom)
        # A load or channel failure stays permanent.
        session.decoder, session.decoder_failed = None, True
        self.assertIsNone(session._decoder())

    def test_cpu_tiny_fallback_samples_a_quarter_of_the_frames(self):
        """The host-side fallback decodes four times fewer frames than the device path."""
        self.assertEqual(preview.CPU_FALLBACK_FRAME_STRIDE, 4)
        indices, durations, numbers = preview._frame_selection(40, 0, 1 * preview.CPU_FALLBACK_FRAME_STRIDE, 24)
        self.assertEqual(indices, list(range(0, 40, 4)))
        self.assertEqual(len(durations), len(indices))
        self.assertEqual(len(numbers), len(indices))

    def test_preview_quality_100_encodes_losslessly(self):
        """Quality 100 is bit-exact WebP; the ordinary setting stays lossy."""
        pixels = torch.zeros((24, 32, 3), dtype=torch.float32)
        pixels[..., 0] = torch.arange(32, dtype=torch.float32) / 31.0
        pixels[..., 1] = torch.arange(24, dtype=torch.float32).unsqueeze(1) / 23.0
        pixels[..., 2] = 0.5
        frame = preview._tensor_image(pixels, 0)
        original = torch.frombuffer(bytearray(frame.convert("RGB").tobytes()), dtype=torch.uint8).to(torch.int16)
        for quality in (100, 75):
            encoded, durations = preview._encode_frame_group([frame], [40], quality)
            decoded = Image.open(pyio.BytesIO(base64.b64decode(encoded[0]))).convert("RGB")
            error = int((torch.frombuffer(bytearray(decoded.tobytes()), dtype=torch.uint8).to(torch.int16) - original).abs().max())
            self.assertEqual(durations, [40])
            if quality == 100:
                self.assertEqual(error, 0)
            else:
                self.assertGreater(error, 0)

    def test_pressure_release_only_fires_when_the_card_is_short(self):
        """A roomy card keeps its graph pools; a short one hands them back."""
        calls = []

        def release(free_bytes):
            with patch.object(nodes, "TOGGLE_RELEASE_CAPTURED_GRAPH_POOLS", True), \
                    patch.object(nodes.comfy.model_prefetch, "cleanup_prefetch_queues", side_effect=lambda: calls.append("pools")), \
                    patch.object(nodes.comfy.model_management, "soft_empty_cache", side_effect=lambda **kwargs: calls.append("cache")), \
                    patch.object(nodes.comfy.model_management, "get_free_memory", return_value=(free_bytes, 0)):
                nodes._release_captured_graph_pools(torch.device("cpu"), "unit test", free_below_gib=1.5)

        release(int(8.0 * 1024 ** 3))
        self.assertEqual(calls, [])
        release(int(0.5 * 1024 ** 3))
        self.assertEqual(calls, ["pools", "cache"])

    def test_captured_graph_pool_release_follows_its_toggle(self):
        """The sampler drops ComfyUI's captured graph pools only when its toggle asks."""
        calls = []
        with patch.object(nodes, "TOGGLE_RELEASE_CAPTURED_GRAPH_POOLS", False), \
                patch.object(nodes.comfy.model_prefetch, "cleanup_prefetch_queues", side_effect=lambda: calls.append("pools")), \
                patch.object(nodes.comfy.model_management, "soft_empty_cache", side_effect=lambda **kwargs: calls.append("cache")), \
                patch.object(nodes.comfy.model_management, "get_free_memory", return_value=(1024.0, 512.0)):
            nodes._release_captured_graph_pools(torch.device("cpu"), "unit test")
            self.assertEqual(calls, [])
            with patch.object(nodes, "TOGGLE_RELEASE_CAPTURED_GRAPH_POOLS", True):
                nodes._release_captured_graph_pools(torch.device("cpu"), "unit test")
        self.assertEqual(calls, ["pools", "cache"])

    def test_retry_escalates_the_speaking_rate_instead_of_changing_words(self):
        """A mismatched take keeps its words and is asked to speak much faster."""
        prompt = (
            "detailed_description: [Shot 1] The camera stays fixed. "
            "Speaking slowly, with pauses, <Subject 1> (S1) says: <d>[English] one two. three four.</d>"
        )
        escalated = nodes._escalate_speech_rate(prompt)
        self.assertIn("Speaking much faster than before, <Subject 1> (S1) says: ", escalated)
        self.assertNotIn("Speaking slowly", escalated)
        # The spoken words and their punctuation survive byte for byte.
        self.assertIn("<d>[English] one two. three four.</d>", escalated)

    def test_the_chunk_keeps_the_global_prompt_line_structure(self):
        """The owner's line breaks and empty lines are there for a reason."""
        body = (
            "[Shot 1] The camera stays fixed in the stablished frame.\n\n"
            "<Subject 1> (S1) says: <d>[English] one two.</d>\n\n"
            "after saying, she pauses and makes a face.\n\n"
            "<Subject 1> (S1) then says: <d>[English] three four.</d>\n\n"
            "The room stays quiet."
        )
        window = (0, 240)
        layout = nodes._legacy_prose_layout(body)
        slots = {sentence: pair[0] for sentence, pair in layout.items()}
        separators = {sentence: pair[1] for sentence, pair in layout.items()}
        _texts, pieces = nodes._legacy_action_outputs(nodes._legacy_visual_body(body), 0, 240, (window,), 24.0, slots, separators)
        text = nodes._legacy_shot_body_for_range(body, 0, 240, 0, 240, 24.0, (window,), 0, "Chunk 1", None, pieces, slots)

        # Every blank line the source wrote between the owned pieces survives.
        self.assertEqual(text.count("\n\n"), 4)
        self.assertNotIn("\n\n\n", text)
        self.assertEqual(text.count("[Shot 1] The camera stays fixed"), 1)
        self.assertLess(text.index("one two"), text.index("after saying"))
        self.assertLess(text.index("after saying"), text.index("three four"))
        self.assertLess(text.index("three four"), text.index("room stays quiet"))

    def test_a_table_item_cannot_land_in_two_chunks(self):
        """The owner's rule: an item leaves the table as soon as a chunk has it."""
        body = "[Shot 1] The camera stays fixed. She leans in and smiles. <Subject 1> (S1) says: <d>[English] one two.</d>"
        window = (0, 120)
        layout = nodes._legacy_prose_layout(body)
        slots = {sentence: pair[0] for sentence, pair in layout.items()}
        separators = {sentence: pair[1] for sentence, pair in layout.items()}
        _texts, pieces = nodes._legacy_action_outputs(nodes._legacy_visual_body(body), 0, 120, (window,), 24.0, slots, separators)
        ledger = set()
        first = nodes._legacy_shot_body_for_range(body, 0, 120, 0, 120, 24.0, (window,), 0, "Chunk 1", None, pieces, slots, ledger)
        second = nodes._legacy_shot_body_for_range(body, 0, 120, 0, 120, 24.0, (window,), 0, "Chunk 2", None, pieces, slots, ledger)

        self.assertIn("leans in and smiles", first)
        self.assertNotIn("leans in and smiles", second)
        # A state still repeats: the table hands out items, not states.
        self.assertIn("camera stays fixed", second)

    def test_owned_prose_keeps_its_place_around_deliveries(self):
        """Action and direction stay exactly where the global prompt puts them."""

        def chunk_body(body):
            window = (0, 240)
            slots = nodes._legacy_prose_slots(body)
            _texts, pieces = nodes._legacy_action_outputs(nodes._legacy_visual_body(body), 0, 240, (window,), 24.0, slots)
            text = nodes._legacy_shot_body_for_range(body, 0, 240, 0, 240, 24.0, (window,), 0, "Chunk 1", None, pieces, slots)
            return " ".join(text.split())

        trailing = chunk_body("[Shot 1] The camera stays fixed. <Subject 1> (S1) says: <d>[English] one two.</d> then she turns away and leaves.")
        self.assertLess(trailing.index("one two"), trailing.index("turns away"))

        leading = chunk_body("[Shot 1] The camera stays fixed. She leans into the frame. <Subject 1> (S1) says: <d>[English] one two.</d>")
        self.assertLess(leading.index("leans into the frame"), leading.index("one two"))

        middle = chunk_body("[Shot 1] The camera stays fixed. <Subject 1> (S1) says: <d>[English] one two.</d> after saying, she pauses. <Subject 1> (S1) then says: <d>[English] three four.</d>")
        self.assertLess(middle.index("one two"), middle.index("after saying"))
        self.assertLess(middle.index("after saying"), middle.index("three four"))

    def test_prose_between_two_deliveries_stays_between_them(self):
        """The owner's rule: in-between prose may be neither hoisted nor replaced."""
        body = (
            "[Shot 1] The camera stays fixed. <Subject 1> (S1) says: <d>[English] one two.</d> "
            "after saying, she pauses and  makes a disaproving face moving her head side to side. "
            "<Subject 1> (S1) then says: <d>[English] three four.</d>"
        )
        action_plan = nodes._legacy_action_plan(nodes._legacy_visual_body(body), 0, 240, ((0, 240),), 24.0)
        text = nodes._legacy_shot_body_for_range(body, 0, 240, 0, 240, 24.0, ((0, 240),), 0, "Chunk 1", action_plan)
        flat = " ".join(text.split())

        self.assertLess(flat.index("one two"), flat.index("after saying"))
        self.assertLess(flat.index("after saying"), flat.index("three four"))
        # Emitted once, verbatim, and never replaced by a delivery band.
        self.assertEqual(flat.count("after saying"), 1)
        self.assertIn("after saying, she pauses and makes a disaproving face moving her head side to side.", flat)

    def test_visual_prose_drops_the_prose_between_deliveries(self):
        """The action table must not see it either, or it would reappear."""
        body = (
            "<Subject 1> (S1) says: <d>[English] one.</d> between the two. "
            "<Subject 1> (S1) says: <d>[English] two.</d>"
        )
        self.assertEqual(nodes._legacy_dialogue_gaps(body), ["", "between the two."])
        self.assertNotIn("between the two", nodes._legacy_visual_body(body))

    def test_retry_attaches_the_rate_when_no_band_was_emitted(self):
        """A prompt with no delivery band still gains the faster instruction."""
        prompt = "detailed_description: [Shot 1] Wide shot. <Subject 1> (S1) says: <d>[English] hello there.</d>"
        escalated = nodes._escalate_speech_rate(prompt)
        self.assertIn("Speaking much faster than before, <Subject 1> (S1) says: ", escalated)
        self.assertIn("<d>[English] hello there.</d>", escalated)

    def test_retry_isolates_only_the_phrase_the_take_failed(self):
        """The owner's rule: the phrases a take spoke keep the prompt's grouping."""
        prompt = (
            "detailed_description: [Shot 1] The camera stays fixed. "
            "Speaking slowly, with pauses, <Subject 1> (S1) says: "
            "<d>[English] This is that. But that is not this. Nor is that this.</d>"
        )
        # The take lost the last phrase, exactly as the owner's chunk 2 did.
        heard = {"text": "This is that. But that is not this."}
        retry = nodes._dialogue_retry_prompt(prompt, heard)
        self.assertIn(
            "<d>[English] This is that. But that is not this.</d> <d>[English] Nor is that this.</d>",
            retry,
        )
        self.assertNotIn("<d>[English] This is that.</d>", retry)
        self.assertIn("Speaking much faster than before, <Subject 1> (S1) says: ", retry)
        # Only the grouping changes: the spoken script keeps every word.
        self.assertEqual(nodes._preview_subtitle(retry), nodes._preview_subtitle(prompt))

    def test_a_retry_never_makes_more_than_two_groups(self):
        """Three groups measured worse audio than the take they were meant to fix."""
        prompt = "He says: <d>[English] One two. Three four. Five six.</d>"
        # The middle phrase was garbled, so the last phrase speaks on its own instead of
        # cutting the group into three.
        middle = nodes._dialogue_retry_prompt(prompt, {"text": "One two. Three... five six."})
        self.assertIn("<d>[English] One two. Three four.</d> <d>[English] Five six.</d>", middle)
        # The first phrase failed: it speaks alone and the other two stay together.
        first = nodes._dialogue_retry_prompt(prompt, {"text": "Two. Three four. Five six."})
        self.assertIn("<d>[English] One two.</d> <d>[English] Three four. Five six.</d>", first)
        # Whichever phrase failed, a group never becomes more than two groups.
        for transcript in ({"text": "One two."}, {"text": "Three four."}, {"text": "Five six."}, {"text": "Something else."}, {"text": "One two. Three four. Five six."}):
            retry = nodes._dialogue_retry_prompt(prompt, transcript)
            self.assertLessEqual(retry.count("<d>"), 2)

    def test_retry_keeps_the_grouping_when_nothing_is_identifiably_missing(self):
        """A retry may not re-group on a guess: no transcript, no re-grouping."""
        prompt = "<Subject 1> (S1) says: <d>[English] One two. Three four.</d>"
        for transcript in (None, {"text": ""}, {"text": "One two. Three four."}, {"text": "One two. Three four. Five six."}):
            retry = nodes._dialogue_retry_prompt(prompt, transcript)
            self.assertIn("<d>[English] One two. Three four.</d>", retry)
            self.assertIn("Speaking much faster than before, ", retry)
        # A word that differs by one letter is the same word, never damage.
        self.assertIn("<d>[English] One two. Three four.</d>", nodes._dialogue_retry_prompt(prompt, {"text": "One two. Three fours."}))
        # A take that failed every phrase isolates every phrase, which is the one case
        # where the whole dialogue still gets its own group per phrase.
        self.assertIn(
            "<d>[English] One two.</d> <d>[English] Three four.</d>",
            nodes._dialogue_retry_prompt(prompt, {"text": "Something else entirely."}),
        )

    def test_split_dialogue_phrases_repeats_each_language_and_terminal(self):
        """Every terminal ends a phrase, and every group keeps its own language tag."""
        self.assertEqual(
            nodes._split_dialogue_phrases("<d>[English] One. Two? Three! Four…</d>"),
            "<d>[English] One.</d> <d>[English] Two?</d> <d>[English] Three!</d> <d>[English] Four…</d>",
        )
        self.assertEqual(
            nodes._split_dialogue_phrases("<d>[English] One. Two.</d> <d>[German] Eins. Zwei.</d>"),
            "<d>[English] One.</d> <d>[English] Two.</d> <d>[German] Eins.</d> <d>[German] Zwei.</d>",
        )
        self.assertEqual(
            nodes._split_dialogue_phrases("He pauses. <d>No tag here. Second phrase.</d> and waits."),
            "He pauses. <d>No tag here.</d> <d>Second phrase.</d> and waits.",
        )

    def test_split_dialogue_leaves_single_phrases_and_prose_alone(self):
        """A prompt with nothing to split must survive byte for byte."""
        for prompt in ("<d>[English] Still one phrase</d>", "No dialogue at all, just prose."):
            self.assertEqual(nodes._split_dialogue_phrases(prompt), prompt)
        # An ellipsis is a phrase terminal, exactly as _dialogue_phrase_ids treats it.
        self.assertEqual(
            nodes._split_dialogue_phrases("<d>[English] Wait... What?</d>"),
            "<d>[English] Wait...</d> <d>[English] What?</d>",
        )

    def test_a_silent_subchunk_prompt_drops_the_dialogue_and_its_header(self):
        """A sub-chunk H3 must render silent is not handed the words at all."""
        prompt = (
            "<Subject 1> starts the video in silence (no mouth movent) for 00:01.00,\n"
            "then <Subject 1> (S1) says really fast, irritated: <d>[English] One two three.</d>\n"
            "\n"
            "The camera stays fixed."
        )
        without = nodes._prompt_without_dialogue(prompt)
        self.assertNotIn("<d>", without)
        self.assertNotIn("says", without)
        self.assertNotIn("One two three", without)
        # The prose, the line breaks and the blank lines stay as the owner wrote them.
        self.assertIn("<Subject 1> starts the video in silence (no mouth movent) for 00:01.00,", without)
        self.assertIn("\n\nThe camera stays fixed.", without)
        # A delivery band introduced that line, so it goes with it: a silenced sub-chunk
        # must not keep "speaking slowly, with pauses" in front of nothing.
        banded = nodes._prompt_without_dialogue(
            "The camera stays fixed. Speaking very quickly, rushing the words, <Subject 1> (S1) says really fast: <d>[English] One two.</d>"
        )
        self.assertNotIn("Speaking", banded)
        self.assertNotIn("<d>", banded)
        self.assertEqual(banded, "The camera stays fixed. ")

    def test_only_the_subchunks_without_speech_lose_the_dialogue(self):
        """The take's word times, in the chunk's own audio clock, decide per sub-chunk."""
        chunk = {
            "audio_start": 400,
            "audio_end": 800,
            "phases": [
                {"audio_start": 400, "audio_end": 600},
                {"audio_start": 600, "audio_end": 800},
            ],
        }
        prompt = "He says, flat: <d>[English] One two.</d>"
        # 0.4s into the take is inside the first sub-chunk, which is 5s long.
        spoken_early = {"words": [{"word": "one", "start": 0.4, "end": 0.9, "probability": 1.0}]}
        self.assertEqual(sorted(nodes._silent_subchunk_prompts(chunk, spoken_early, prompt)), [2])
        # A word belongs to the sub-chunk it starts in; its tail only counts when the sound
        # fills a quarter of the next sub-chunk, so a tail alone leaves that sub-chunk
        # silent (the owner's chunk 1.3: 0.28s of a word in a 2.1s sub-chunk).
        tail_only = {"words": [{"word": "one", "start": 4.8, "end": 5.1, "probability": 1.0}]}
        self.assertEqual(sorted(nodes._silent_subchunk_prompts(chunk, tail_only, prompt)), [2])
        # A word that really runs into the next sub-chunk still keeps its dialogue there.
        crossing = {"words": [{"word": "one", "start": 4.0, "end": 6.5, "probability": 1.0}]}
        self.assertIsNone(nodes._silent_subchunk_prompts(chunk, crossing, prompt))
        # A take that says nothing at all silences every sub-chunk...
        self.assertEqual(sorted(nodes._silent_subchunk_prompts(chunk, {"words": []}, prompt)), [1, 2])
        # ...while a transcript that never arrived keeps the prompt exactly as it is.
        self.assertIsNone(nodes._silent_subchunk_prompts(chunk, None, prompt))
        # A prompt with no dialogue has nothing to remove.
        self.assertIsNone(nodes._silent_subchunk_prompts(chunk, {"words": []}, "No dialogue here."))

    def test_only_a_retry_splits_the_owners_dialogue_groups(self):
        """The first attempt speaks the prompt's own groups; a retry re-groups them."""
        self.assertIs(nodes.TOGGLE_SPLIT_DIALOGUE_PHRASES, True)
        source = (PLUGIN_ROOT / "nodes.py").read_text(encoding="utf-8")
        # Two retry call sites: the audio teacher's candidate and the video pass. Each
        # hands its own transcript to the re-grouping, regroups the owner's prompt, and
        # names the stage so a further attempt moves the seam one phrase deeper.
        self.assertEqual(source.count("retry_prompt = _dialogue_retry_prompt(_audio_teacher_original_prompt(range_item), recognized, granted + 1)"), 2)
        self.assertEqual(source.count("granted = _audio_teacher_retries_used(range_item)"), 2)
        self.assertIn("if granted >= TAOMATE_AUDIO_TAKE_RETRIES:", source)
        # The first attempt appends the prompt untouched: nothing re-groups it.
        self.assertIn("audio_requested_prompts.append(teacher_prompt)", source)
        self.assertNotIn("teacher_prompt = _split_dialogue_phrases(teacher_prompt)", source)
        self.assertIn("rebuilt = _split_out_damaged_phrases(prompt, transcript, stage) if TOGGLE_SPLIT_DIALOGUE_PHRASES else prompt", source)
        # The prompt's own multi-phrase group reaches the model byte-identical.
        prompt = "<Subject 1> (S1) says: <d>[English] one two. three four.</d>"
        plan = [{"frame_start": 0, "frame_end": 48, "output_trim_frames": 0}]
        planned = nodes._planned_chunk_prompts("detailed_description: [Shot 1] " + prompt, plan, plan, 24.0, 0, 0, 0, False, 1, 1, legacy=True)
        self.assertIn("<d>[English]one two. three four.</d>", planned[0][0])

    def test_retry_escalation_replaces_a_faster_band_too(self):
        """Any existing band is replaced, so the retry is always a step up."""
        prompt = "Speaking very quickly, rushing the words, <Subject 1> (S1) says: <d>[English] go now.</d>"
        escalated = nodes._escalate_speech_rate(prompt)
        self.assertEqual(escalated.count("Speaking"), 1)
        self.assertIn("Speaking much faster than before, <Subject 1> (S1) says: ", escalated)
        self.assertIn("<d>[English] go now.</d>", escalated)

    def test_every_dialogue_slice_ends_on_a_phrase_terminal(self):
        """A chunk never ends inside a phrase, so its speech can always finish."""
        speech = "one two. three four five six. seven eight nine ten."
        body = "<Subject 1> (S1) says: <d>[English] " + speech + "</d>"
        ranges = ((0, 30), (30, 60), (60, 90))
        slices = [nodes._legacy_dialogue_for_range(body, 0, 90, begin, end, 1, ranges, begin)[1][-1] for begin, end in ranges]
        spoken = [nodes._preview_subtitle(prompt) for prompt in slices]
        for index, subtitle in enumerate(spoken):
            if not subtitle:
                continue
            self.assertTrue(subtitle.rstrip().endswith((".", "!", "?")), "chunk %d ends mid-phrase: %r" % (index + 1, subtitle))
        # No word is lost and none is repeated: the phrases are handed over whole.
        self.assertEqual(" ".join(spoken).split(), speech.split())

    def test_dialogue_cut_leaves_trailing_chunks_silent_when_words_run_out(self):
        """Fewer leftover words than chunks stay with the earlier chunks."""
        spans = nodes._dialogue_owner_spans([1.0, 1.0], (0, 1), [1.0, 1.0, 1.0])
        self.assertEqual(spans, ((0, 0), (1, 1), (2, 1)))

    def test_dialogue_boundary_keeps_a_phrase_last_word_with_its_phrase(self):
        """The chunk clock never hands the next chunk a single word of a phrase."""
        speech = "one two three four. five six seven eight."
        body = "<Subject 1> (S1) says: <d>[English] " + speech + "</d>"
        words = list(nodes.re.finditer(r"\S+", speech))
        ranges = ((0, 3), (3, 9))
        with patch.object(nodes, "_dialogue_word_weights", return_value=tuple((word, 1.0) for word in words)):
            _visual, first = nodes._legacy_dialogue_for_range(body, 0, 9, 0, 3, 1, ranges)
            _visual, second = nodes._legacy_dialogue_for_range(body, 0, 9, 3, 9, 1, ranges, 3)
        self.assertIn("one two three four.", first[-1])
        self.assertNotIn("four. five", first[-1])
        self.assertIn("five six seven eight.", second[-1])

    def test_short_final_chunk_does_not_receive_a_lone_phrase_word(self):
        """A short tail keeps the whole phrase in the chunk before it."""
        speech = "one two three four. five six seven eight."
        body = "<Subject 1> (S1) says: <d>[English] " + speech + "</d>"
        words = list(nodes.re.finditer(r"\S+", speech))
        ranges = ((0, 5), (5, 10), (10, 11))
        with patch.object(nodes, "_dialogue_word_weights", return_value=tuple((word, 1.0) for word in words)):
            _visual, second = nodes._legacy_dialogue_for_range(body, 0, 11, 5, 10, 1, ranges, 5)
            _visual, tail = nodes._legacy_dialogue_for_range(body, 0, 11, 10, 11, 1, ranges, 10)
        self.assertEqual(nodes.re.findall(r"<d>\[English\](.*?)</d>", " ".join(second)), ["five six seven eight."])
        self.assertEqual(nodes.re.findall(r"<d>\[English\](.*?)</d>", " ".join(tail)), [])

    def test_dialogue_uses_every_output_chunk_in_its_source_shot(self):
        """Shot duration controls speaking speed, and a short tail stays silent."""
        body = "<Subject 1> (S1) says: <d>[English] one two three four. five six.</d>"
        chunks = [{"output_start": 0, "output_end": 80}, {"output_start": 80, "output_end": 160}, {"output_start": 160, "output_end": 240}]
        segments = nodes._deterministic_dialogue_segments(body, 0, 240, chunks, 24)
        # The cut lands on the sentence terminal, never inside either phrase.
        self.assertEqual([segment["chunk"] for segment in segments], [1, 2])
        self.assertEqual(nodes._preview_subtitle(segments[0]["content"]), "one two three four.")
        self.assertEqual(nodes._preview_subtitle(segments[-1]["content"]), "five six.")
        # Far fewer words than chunks is sparse dialogue inside a long shot, not
        # an impossible prompt: the existing words stay contiguous and the
        # trailing chunks stay silent instead of the render stopping.
        sparse = nodes._deterministic_dialogue_segments("<Subject 1> (S1) says: <d>[English] one two.</d>", 0, 240, chunks, 24)
        self.assertEqual([segment["chunk"] for segment in sparse], [1])

    def test_legacy_dialogue_rejects_malformed_or_impossible_speech(self):
        """Do not silently drop unparseable speech or overflow its shot."""
        with self.assertRaisesRegex(ValueError, "complete"):
            nodes._legacy_shot_body_for_range("<Subject 1> (S1) says: <d>[English] Hello", 0, 240, 0, 24)
        with self.assertRaisesRegex(ValueError, "estimates"):
            nodes._legacy_shot_body_for_range("<Subject 1> (S1) says: <d>[English] This sentence cannot fit.</d>", 0, 5, 0, 5)

    def test_legacy_dialogue_asks_for_a_faster_delivery_instead_of_failing(self):
        """An over-long line is spoken as written, never rejected and never banded.

        The owner's rule: the speaking-rate band is only for a *cut* delivery, so a
        shot whose dialogue is whole inside its chunk gets no instruction at all.
        """
        prompt = (
            "summary: A two shot test.\n\n"
            "detailed_description: [Shot 1] Wide camera on a quiet street. "
            "<Subject 1> (S1) says: <d>[English] Hello there.</d> "
            "[Shot 2] At 00:04.000, The camera pushes in. "
            "<Subject 1> (S1) says: <d>[English] This sentence cannot possibly fit inside the remaining time of this shot at all.</d>"
        )
        plan = [
            {"frame_start": 0, "frame_end": 96, "output_trim_frames": 0},
            {"frame_start": 96, "frame_end": 192, "output_trim_frames": 0},
        ]
        planned = nodes._planned_chunk_prompts(prompt, plan, plan, 24.0, 0, 0, 0, False, 1, 1, legacy=True)
        spoken = planned[1][0]
        self.assertNotIn("Speaking", spoken)
        self.assertNotIn("Speaking", planned[0][0])
        # The words survive byte for byte, and the overrun is not an error.
        self.assertIn("<d>[English]This sentence cannot possibly fit inside the remaining time of this shot at all.</d>", spoken)

    def test_legacy_dialogue_stops_only_past_the_plausible_speaking_rate(self):
        """A stopped render must name the shot whose delivery would be absurd."""
        prompt = (
            "summary: A two shot test.\n\n"
            "detailed_description: [Shot 1] Wide camera on a quiet street. "
            "<Subject 1> (S1) says: <d>[English] Hello there.</d> "
            "[Shot 2] At 00:04.000, The camera pushes in. "
            "<Subject 1> (S1) says: <d>[English] one two three four five six seven eight nine ten eleven twelve thirteen fourteen.</d>"
        )
        plan = [
            {"frame_start": 0, "frame_end": 96, "output_trim_frames": 0},
            {"frame_start": 96, "frame_end": 120, "output_trim_frames": 0},
        ]
        with self.assertRaisesRegex(ValueError, "estimates") as raised:
            nodes._planned_chunk_prompts(prompt, plan, plan, 24.0, 0, 0, 0, False, 1, 1, legacy=True)
        message = str(raised.exception)
        # The identity has to survive the whole planner path, not only a direct
        # helper call, because that is the message the render log shows.
        self.assertIn("source Shot 2 (frames 96-120 = 4.00s-5.00s at 24 fps)", message)
        self.assertIn("output Chunk 2 (frames 96-120 = 4.00s-5.00s)", message)
        self.assertIn("one two three four five six", message)
        self.assertIn("a speaking rate of 4.16x", message)


    def test_legacy_dialogue_malformed_block_also_names_its_shot(self):
        """The sibling parse failure has the same locate-the-shot requirement."""
        with self.assertRaisesRegex(ValueError, "complete") as raised:
            nodes._legacy_shot_body_for_range("<Subject 1> (S1) says: <d>[English] Hello", 0, 240, 0, 24, 24.0, (), None, "source Shot 4 (frames 240-480)")
        self.assertTrue(str(raised.exception).startswith("source Shot 4 (frames 240-480): "))

    def test_preproduction_node_is_lazy_and_creates_fresh_director_sessions(self):
        """Graph execution configures Gemma; only sampler calls create sessions."""
        module = importlib.import_module(PLUGIN_ROOT.name + ".python.preproduction")
        with patch.object(module, "Gemma4ContinuityDirector", side_effect=lambda **kwargs: SimpleNamespace(settings=kwargs)) as factory:
            provider = module.HREndlessGemmaPreProduction.execute(production_think_budget=0, chunk_think_budget=1024).result[0]
            factory.assert_not_called()
            context = {"prompt": "source", "fps": 24, "latent": object()}
            first = provider.create_session(render_context=context, seed=42)
            second = provider.create_session(render_context=context, seed=42)
        self.assertIsNot(first, second)
        self.assertIs(first.render_context, context)
        self.assertEqual(first.settings["production_think_budget"], 0)
        self.assertEqual(first.settings["chunk_think_budget"], 1024)
        self.assertEqual(first.settings["seed"], 42)
        self.assertNotEqual(provider.fingerprint(), module.GemmaPreProduction().fingerprint())
        self.assertEqual([item.id for item in module.HREndlessGemmaPreProduction.define_schema().inputs], ["cache_gemma_preproduction", "gemma4_mtp", "production_think_budget", "chunk_think_budget"])

    def test_legacy_prompt_ownership_splits_action_by_the_chunk_clock(self):
        """Without a director, the deterministic word-count table still decides."""
        body = "Tiger runs. Tiger stops."
        table = nodes._legacy_action_plan(nodes._legacy_visual_body(body), 0, 100, ((0, 50), (50, 100)), 24.0)
        self.assertEqual(table[(0, 50)].strip(), "Tiger runs.")
        self.assertEqual(table[(50, 100)].strip(), "Tiger stops.")
        # One window owns the whole shot, which is what a single-chunk shot is.
        self.assertEqual(nodes._legacy_shot_body_for_range(body, 0, 100, 0, 100), body)

    def test_no_action_unit_is_announced_by_two_chunks(self):
        """The reported defect: a description sentence must not survive into later chunks."""
        body = (
            "The camera arcs slowly around the clearing at shoulder height. "
            "Our hero and his companion are mounted on the tiger, riding together as it runs through the jungle as fast as it can while the vines whip past them. "
            "He pulls the harness and the tiger slows to a walk. "
            "They stop in front of a stone gate."
        )
        windows = tuple((start, start + 192) for start in range(0, 1152, 192))
        table = nodes._legacy_action_plan(nodes._legacy_visual_body(body), 0, 1152, windows, 24.0)
        for sentence in [unit["text"] for unit in nodes._action_units(body)]:
            announced = [window for window, text in table.items() if sentence in text]
            self.assertEqual(len(announced), 1, sentence)

    def test_parallel_group_and_sequential_pair_are_treated_differently(self):
        """One time window for "as", two ordered beats for ", and"."""
        parallel = nodes._action_units("Tila smiles, as the camera zooms in to tilas face.")
        self.assertEqual(len(parallel), 2)
        self.assertEqual(nodes._action_relation(parallel[0], parallel[1]), "parallel")
        groups, carry, opening = nodes._action_groups("Tila smiles, as the camera zooms in to tilas face.")
        self.assertEqual(len(groups), 1)
        self.assertEqual(nodes._action_group_text(groups[0]), "Tila smiles, as the camera zooms in to tilas face.")

        sequential = nodes._action_units("The camera zooms to tilas face, and she smiles.")
        self.assertEqual(nodes._action_relation(sequential[0], sequential[1]), "sequential")
        groups, carry, opening = nodes._action_groups("The camera zooms to tilas face, and she smiles.")
        self.assertEqual(len(groups), 2)
        # The connector survives when both beats land in the same chunk.
        joined = nodes._action_group_text(groups[0]) + groups[1]["units"][0]["connector"] + nodes._action_group_text(groups[1])
        self.assertEqual(joined, "The camera zooms to tilas face, and she smiles.")

    def test_camera_cut_is_a_sequential_boundary_and_a_move_is_not(self):
        """A cut starts a new beat; a continuous movement runs alongside it."""
        cut = nodes._action_units("The camera cuts to a wide shot, then Heman sprints away.")
        self.assertEqual(cut[0]["category"], "camera_cut")
        self.assertEqual(nodes._action_relation(cut[0], cut[1]), "sequential")
        move = nodes._action_units("Heman walks toward the gate while the camera tracks him from behind.")
        self.assertEqual(nodes._action_relation(move[0], move[1]), "parallel")
        self.assertEqual(len(nodes._action_groups("Heman walks toward the gate while the camera tracks him from behind.")[0]), 1)

    def test_a_still_camera_state_repeats_in_every_chunk_of_its_shot(self):
        """A state stays true; it is the one clause that is not owned by one chunk."""
        body = "The camera stays fixed in the established frame. He sits down. He stands up."
        windows = ((0, 96), (96, 192))
        table = nodes._legacy_action_plan(nodes._legacy_visual_body(body), 0, 192, windows, 24.0)
        self.assertIn("The camera stays fixed in the established frame.", table[(0, 96)])
        self.assertIn("The camera stays fixed in the established frame.", table[(96, 192)])
        self.assertEqual(sum("He sits down." in text for text in table.values()), 1)
        self.assertEqual(sum("He stands up." in text for text in table.values()), 1)

    def test_sampler_compute_precision_is_local_and_default_is_unchanged(self):
        """FP32 reaches sampling through a clone without changing the upstream guider."""
        model = Mock(load_device=torch.device("cpu"), model_options={"original": True})
        model.clone.return_value = Mock(model_options={"cloned": True})
        guider = SimpleNamespace(model_patcher=model, model_options=model.model_options, cfg=4.0, original_conds={})
        latent = {"samples": torch.zeros((1, 4, 1, 1))}
        # Exercise the real execute entry point while skipping GPU sampling and cache notifications.
        with patch.object(nodes, "_set_pytorch_memory_fraction"), patch.object(nodes, "_replay_cache_activity"), patch.object(nodes.SamplerCustomAdvanced, "execute", return_value=(latent, latent)) as sample:
            nodes.HREndlessSampler.execute(None, guider, None, None, latent, None, "", compute_precision="fp32 (full precision but more VRAM needed)", video_continuation_method=nodes.VIDEO_CONTINUATION_METHOD_MASKED_AV)
            local_guider = sample.call_args.args[1]
            self.assertIsNot(local_guider, guider)
            self.assertIs(local_guider.model_patcher, model.clone.return_value)
            self.assertIs(local_guider.model_options, local_guider.model_patcher.model_options)
            self.assertEqual(local_guider.cfg, 4.0)
            local_guider.model_patcher.set_model_compute_dtype.assert_called_once_with(torch.float32)
            self.assertIs(guider.model_patcher, model)
            self.assertIs(guider.model_options, model.model_options)
            model.set_model_compute_dtype.assert_not_called()
            nodes.HREndlessSampler.execute(None, guider, None, None, latent, None, "", video_continuation_method=nodes.VIDEO_CONTINUATION_METHOD_MASKED_AV)
            self.assertIs(sample.call_args.args[1], guider)
            model.clone.assert_called_once()
            with self.assertRaises(ValueError):
                nodes.HREndlessSampler.execute(None, guider, None, None, latent, None, "", compute_dtype="invalid", video_continuation_method=nodes.VIDEO_CONTINUATION_METHOD_MASKED_AV)

    def test_cached_preview_reports_encoding_progress(self):
        """A dormant restore reports start and completion for its frame group."""
        updates = []
        chunk = {"index": 0, "frames": torch.zeros((1, 2, 2, 3)), "output_start": 0}
        snapshot = preview.build_cached_final_preview_snapshot("restore-progress-test", [{"chunk": 1, "start": 0, "end": 0}], [], [chunk], fps=24, progress_callback=lambda done, total: updates.append((done, total)))
        self.assertEqual(updates, [(0, 1), (1, 1)])
        self.assertEqual(len(snapshot["chunks"]), 1)

    def test_allocator_setting_is_not_a_workflow_input(self):
        """Old hidden allocator values must not participate in validation."""
        schema = nodes.HREndlessSampler.define_schema()
        self.assertNotIn("pytorch_memory_fraction", [item.id for item in schema.inputs])

    def test_gemma_summary_replaces_global_summary_after_reference_injection(self):
        """The final summary is the authored chunk paragraph, exactly once."""
        prompt = "subject_definitions:\n<Subject 1> is Alice.\n\nsummary: Old summary.\nOld second line.\n\nretention_analysis:\nKeep identity.\n\ndetailed_description: Old action.\noverall_soundscape: Wind."
        summary = "[video continuation + audio reference] Continue <Video 2>, using <Audio 3> for voice continuity."
        result = nodes._prompt_with_gemma_description(prompt, "Alice talks.", continuation_video_label="<Video 2>", continuation_audio_label="<Audio 3>", summary=summary)
        self.assertEqual(result.count("summary:"), 1)
        self.assertIn("summary: " + summary, result)
        self.assertNotIn("Old second line", result)
        self.assertIn("<Audio 3> is", result)
        self.assertIn("retention_analysis:", result)

    def test_static_grade_deduplication_ignores_case_punctuation_and_spacing(self):
        """Equivalent wording is kept once, without confusing picture IDs."""
        shots = [(0, 0, 100, "Using <Picture 1> as the exact first frame, the camera stays static.")]
        camera = "The camera remains static in the established framing. "
        for instruction in (
            "Use the lighting and color grading from <Picture 1>.",
            "USE THE LIGHTING, AND COLOR-GRADING FROM <PICTURE   1>!",
            "use\n the lighting and\tcolor grading from <Picture1>",
        ):
            description = camera + instruction
            self.assertEqual(nodes._reinforce_static_shot_grade(description, shots, 39), description)
        description = camera + "Use the lighting and color grading from <Picture 10>."
        self.assertIn("Use the lighting and color grading from <Picture 1>.", nodes._reinforce_static_shot_grade(description, shots, 39))

    def test_prefix_noise_reuses_the_previous_full_sequence_tail(self):
        """Prefix and retained noise form one contiguous full-sequence slice."""
        video = torch.arange(20).reshape(1, 1, 20, 1, 1)
        audio = torch.arange(40).reshape(1, 1, 1, 40)
        prefix_video, prefix_audio = nodes._full_noise_prefix(video, audio, 7, 16, 2, 4)
        self.assertTrue(torch.equal(torch.cat((prefix_video, video[:, :, 7:12]), dim=2), video[:, :, 5:12]))
        self.assertTrue(torch.equal(torch.cat((prefix_audio, audio[..., 16:24]), dim=-1), audio[..., 12:24]))
        next_video, _ = nodes._full_noise_prefix(video, audio, 12, 24, 2, 4)
        self.assertFalse(torch.equal(prefix_video, next_video))
        with self.assertRaises(ValueError):
            nodes._full_noise_prefix(video, audio, 1, 16, 2, 4)

    def test_independent_chunk_noise_uses_one_based_seed_multiples(self):
        self.assertEqual([nodes._per_chunk_noise_seed(17, index) for index in range(3)], [17, 34, 51])
        self.assertEqual([nodes._per_chunk_noise_seed(0, index) for index in range(3)], [0, 0, 0])

    def test_color_mode_disabled_preserves_pixels_and_visible_prefix_is_corrected(self):
        """Disabled grading is identity; zero trim grades the first visible frame."""
        frames = torch.full((8, 2, 2, 3), 0.2)
        reference = torch.full((1, 2, 2, 3), 0.3)
        unchanged, transform, count = nodes._correct_decoded_chunk_color(reference, frames, 0, enabled=False)
        self.assertIs(unchanged, frames)
        self.assertIsNone(transform)
        self.assertEqual(count, 0)
        corrected, transform, count = nodes._correct_decoded_chunk_color(reference, frames, 0)
        self.assertEqual(count, 8)
        self.assertFalse(torch.equal(corrected[0], frames[0]))
        self.assertTrue(torch.equal(corrected[0], corrected[5]))

    def test_static_continuation_uses_its_source_first_picture_grade(self):
        """Use the actual shot anchor only after that shot has started."""
        shots = [(0, 0, 100, "Using <Picture 4> as the exact first frame, the camera stays static.")]
        description = "The camera remains static in the established framing. She walks."
        result = nodes._reinforce_static_shot_grade(description, shots, 39)
        self.assertIn("Use the lighting and color grading from <Picture 4>.", result)
        self.assertNotIn("first frame", result)
        self.assertEqual(nodes._reinforce_static_shot_grade(description, shots, 0), description)
        self.assertEqual(nodes._reinforce_static_shot_grade("The camera pans.", shots, 39), "The camera pans.")

    def test_no_trim_preview_retains_packed_prefixes_sequentially(self):
        plan = [
            {"frame_start": 0, "frame_end": 243, "output_trim_frames": 0},
            {"frame_start": 238, "frame_end": 481, "output_trim_frames": 5},
            {"frame_start": 476, "frame_end": 719, "output_trim_frames": 5},
        ]
        self.assertEqual(nodes._preview_ranges_for_plan(plan, keep_physical_prefix=True), [
            {"chunk": 1, "start": 0, "end": 242},
            {"chunk": 2, "start": 243, "end": 485},
            {"chunk": 3, "start": 486, "end": 728},
        ])
        marked = nodes._preview_ranges_for_plan(plan, show_replaced_tail=True)
        self.assertEqual(marked[0]["replacement_overlap_frames"], 5)
        self.assertEqual(marked[1]["replacement_overlap_frames"], 5)
        self.assertNotIn("replacement_overlap_frames", marked[2])

    def test_dormant_preview_restores_finalized_cpu_media_from_replay_cache(self):
        """A browser refresh must not require a model execution to show cache."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "last_run_replay"
            fingerprint = {
                "fps": 24.0,
                "linear_color_compute": True,
                "plan": [{"frame_start": 0, "frame_end": 2, "output_trim_frames": 0}],
            }
            state = {
                "decoded_video_frames": torch.zeros((2, 2, 2, 3)),
                "corrected_video_frames": torch.full((2, 2, 2, 3), 0.25),
                "decoded_preview_start": 0,
                "decoded_preview_end": 1,
                "decoded_preview_offset": 0,
                "gemma_description": "cached prompt",
                "chunk_total_seconds": 3.0,
            }
            with patch.object(nodes, "_replay_cache_root", return_value=root), \
                    patch.object(nodes, "REPLAY_CACHE_ENABLED", True), \
                    patch.object(nodes, "_REPLAY_CACHE_ACTIVE_RUNS", 0), \
                    patch.object(nodes, "load_replay_preview_proxy", return_value=(state["corrected_video_frames"], None, None)):
                cache = nodes._LastRunReplayCache()
                cache.create(fingerprint, "source", {"video": torch.zeros(1)})
                cache.save_chunk(1, state)
                # A cache written before the sRGB marker held compute RGB in
                # the browser proxy. Verify refresh repairs that legacy data.
                legacy = cache.load_chunk(1)
                legacy.pop("preview_proxy_color_space")
                nodes._replay_write_tensor_file(cache.chunk_path(1), legacy)
                with patch.object(nodes, "build_cached_final_preview_snapshot", return_value={"reset": {}}) as build:
                    snapshot = nodes._cached_replay_preview_snapshot(
                        "141",
                        max_resolution=0,
                        quality=75,
                        fps=30.0,
                    )

        self.assertEqual(snapshot, {"reset": {}})
        self.assertEqual(build.call_args.kwargs["fps"], 24.0)
        self.assertEqual(build.call_args.args[1][0]["gemma_detailed_description"], "cached prompt")
        self.assertTrue(torch.allclose(
            build.call_args.args[3][0]["frames"],
            nodes._convert_image_transfer(state["corrected_video_frames"], nodes._inverse_gamma_compute_to_srgb),
        ))

    def test_preview_reuses_live_cache_status_for_timeline_underlines(self):
        """The cache button's manifest count must also drive its timeline marks."""
        source = (PLUGIN_ROOT / "web" / "unlimited_preview.js").read_text(encoding="utf-8")
        self.assertIn("if (cacheStatus?.has_cache)", source)
        self.assertIn("cachedChunkIndices = new Set(cachedChunks", source)
        self.assertIn("cachedChunkCount = cachedChunkIndices.size;", source)
        self.assertIn("offset += spans[index];\n                    const end", source)
        self.assertIn("if (!cachedChunkIndices.has(index)) continue;", source)
        self.assertIn("renderTransport();\n                } catch (error)", source)

    def test_preview_marks_replaced_tail_and_preloads_the_next_chunk_audio(self):
        """The timeline and audio transport expose native continuation ownership."""
        source = (PLUGIN_ROOT / "web" / "unlimited_preview.js").read_text(encoding="utf-8")
        self.assertIn("replacement_overlap_frames", source)
        self.assertIn("renderOverlapReplacementLines", source)
        self.assertIn("const color = chunkColors[(index + 1) % chunkColors.length];", source)
        self.assertIn('const alpha = available(index + 1) ? "" : "35";', source)
        self.assertIn("function preloadAudio(group)", source)
        self.assertIn("audioStandbyPlayer", source)
        self.assertIn("const shotNumber = Number(shot?.shot) || 1;", source)

    def test_preview_inverse_gamma_toggle_applies_to_every_preview_image(self):
        """The browser-only curve covers latent step previews and decoded chunks alike."""
        source = (PLUGIN_ROOT / "web" / "unlimited_preview.js").read_text(encoding="utf-8")
        self.assertIn('linearDisplayButton.textContent = "L";', source)
        self.assertIn('filter.setAttribute("color-interpolation-filters", "sRGB");', source)
        self.assertIn('image.style.filter = inverseGammaDisplay ? `url(#${inverseGammaFilterId})` : "none";', source)
        self.assertIn("function renderInverseGammaDisplay() {", source)
        self.assertIn("function displaySource(source, valid, displayed) {", source)
        # Latent previews, step-graph inspection and decoded chunks all honor the
        # toggle, so no display path may gate the curve on a finalized chunk.
        self.assertNotIn("Boolean(group.finalized),", source)
        calls = [
            line.strip() for line in source.splitlines()
            if "renderInverseGammaDisplay" in line and "function" not in line
        ]
        self.assertEqual(calls, ["renderInverseGammaDisplay();"] * 3, calls)
        # The paused-frame path must not hand a finalized flag to displaySource.
        self.assertIn("() => { framePending = false; },\n                    );", source)

    def test_finished_video_player_inverse_gamma_toggle_covers_both_videos(self):
        """Save/Load/Compare share one player, and its L button curves both videos."""
        source = (PLUGIN_ROOT / "web" / "finished_video_player.js").read_text(encoding="utf-8")
        self.assertIn('linearDisplayButton.textContent = "L";', source)
        # node.id is still -1 inside onNodeCreated, so the filter id may not use it:
        # a shared id would go dangling the moment one owner node was deleted, and a
        # dangling filter reference renders its element invisible.
        self.assertIn("let inverseGammaFilterSerial = 0;", source)
        self.assertIn("const inverseGammaFilterId = `hr-endless-player-inverse-gamma-${++inverseGammaFilterSerial}`;", source)
        self.assertIn('filter.setAttribute("color-interpolation-filters", "sRGB");', source)
        self.assertIn("function renderInverseGammaDisplay() {", source)
        # An animated wipe shows two videos at once, so both must carry the curve.
        self.assertIn("media.style.filter = displayCurve;", source)
        self.assertIn("compareMedia.style.filter = displayCurve;", source)
        # A comparison's clip-path must survive the filter write, or the wipe
        # would either stop clipping or lose its curve.
        self.assertIn("compareMedia.style.clipPath = polygon.length", source)
        # The button must outrank the wide wipe hit line it overlaps.
        self.assertIn("z-index:7;", source)
        # The toggle survives a browser or workflow reload with the player state.
        self.assertIn("let inverseGammaDisplay = Boolean(savedPlayerState.inverseGammaDisplay);", source)
        self.assertIn("muted: audioMuted,\n                    inverseGammaDisplay,", source)
        calls = [
            line.strip() for line in source.splitlines()
            if "renderInverseGammaDisplay" in line and "function" not in line
        ]
        self.assertEqual(calls, ["renderInverseGammaDisplay();"] * 2, calls)

    def test_preview_cache_context_menu_targets_the_clicked_chunk(self):
        """Global reconnect remains available beside a local cache action."""
        source = (PLUGIN_ROOT / "web" / "unlimited_preview.js").read_text(encoding="utf-8")
        self.assertIn('root.addEventListener("contextmenu"', source)
        self.assertIn("chunkTooltip.hide();", source)
        self.assertIn('reconnectButton.textContent = "Reconnect"', source)
        self.assertIn("await restoreServerState(0, true);", source)
        self.assertIn('divider.style.cssText = "height:1px', source)
        self.assertIn("showPreviewContextMenu(chunkIndex, event);", source)
        self.assertIn("replay_cache_chunk?chunk=${chunkNumber}", source)
        self.assertIn("Delete cached chunk", source)

    def test_preview_names_the_exact_reused_chunks_in_cache_green(self):
        """The on-image cache notice must report the actual reused chunk list."""
        source = (PLUGIN_ROOT / "web" / "unlimited_preview.js").read_text(encoding="utf-8")
        self.assertIn("color:#69b76f", source)
        self.assertIn("reusing cached chunks ${chunks}", source)
        self.assertIn("data.reused_chunk_numbers", source)

    def test_connected_save_video_prefix_comes_from_this_sampler_timeline(self):
        class DynamicPrompt:
            @staticmethod
            def get_original_prompt():
                return {
                    "141": {"class_type": "HREndlessSampler", "inputs": {}},
                    "144": {
                        "class_type": "HREndlessSamplerSaveVideo",
                        "inputs": {
                            "timeline": ["141", 3],
                            "filename_prefix": "movies/my_workflow",
                        },
                    },
                    "145": {
                        "class_type": "HREndlessSamplerSaveVideo",
                        "inputs": {
                            "timeline": ["999", 3],
                            "filename_prefix": "wrong_sampler",
                        },
                    },
                }

        self.assertEqual(
            nodes._connected_save_video_prefix(DynamicPrompt(), "141"),
            "movies/my_workflow",
        )

    def test_connected_save_video_prefix_resolves_a_string_primitive(self):
        class DynamicPrompt:
            original_prompt = {
                "12": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": "film/scene"}},
                "20": {
                    "class_type": "HREndlessSamplerSaveVideo",
                    "inputs": {"timeline": ["7", 3], "filename_prefix": ["12", 0]},
                },
            }

        self.assertEqual(nodes._connected_save_video_prefix(DynamicPrompt(), 7), "film/scene")

    def test_only_last_dialogue_terminal_punctuation_is_normalized_for_h3(self):
        cases = (
            (
                "Tila says: <d>[English] Wait...</d> Heman says: <d>[English] Run...</d>",
                "Tila says: <d>[English] Wait...</d> Heman says: <d>[English] Run.</d>",
            ),
            (
                "Heman says: <d>[English] Keep moving,</d>",
                "Heman says: <d>[English] Keep moving.</d>",
            ),
            (
                "Heman says: <d>[English] I understand…</d>",
                "Heman says: <d>[English] I understand.</d>",
            ),
            (
                "Heman says: <d>[English] Are you sure?</d>",
                "Heman says: <d>[English] Are you sure?</d>",
            ),
            (
                "Heman says: <d>[English] Stop!</d>",
                "Heman says: <d>[English] Stop!</d>",
            ),
            (
                "Heman says: <d>[English] Keep moving</d>",
                "Heman says: <d>[English] Keep moving</d>",
            ),
        )
        for source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual(
                    nodes._normalize_last_dialogue_terminal_punctuation(source),
                    expected,
                )

    def test_replay_preview_uses_full_vae_frames_and_decoded_audio(self):
        decoded, retained, waveform, sample_rate, overlap = nodes._decode_replay_preview_media(
            _IndexedFakeVAE(),
            _FakeAudioVAE(),
            torch.zeros((1, 24, 11, 1, 1), dtype=torch.float32),
            torch.zeros((1, 1, 1, 16), dtype=torch.float32),
            output_trim_frames=5,
            context_audio_t=2,
            output_frames=22,
            fps=24.0,
        )

        self.assertEqual(decoded.shape[0], 39)
        self.assertEqual(retained.shape[0], 22)
        self.assertEqual(retained[0, 0, 0, 0].item(), 5.0)
        self.assertEqual(retained[-1, 0, 0, 0].item(), 26.0)
        self.assertEqual(sample_rate, 8000)
        self.assertEqual(waveform.shape, (1, 2, round(22 * 8000 / 24.0)))
        self.assertIsNone(overlap)

    def test_replay_masked_audio_is_split_into_retroactive_overlap_and_retained_output(self):
        _, _, waveform, sample_rate, overlap = nodes._decode_replay_preview_media(
            _IndexedFakeVAE(),
            _FakeAudioVAE(),
            torch.zeros((1, 24, 11, 1, 1), dtype=torch.float32),
            torch.zeros((1, 1, 1, 16), dtype=torch.float32),
            output_trim_frames=5,
            context_audio_t=8,
            output_frames=22,
            fps=24.0,
            masked_audio_overlap_frames=5,
        )

        self.assertEqual(sample_rate, 8000)
        self.assertEqual(overlap.shape[-1], round(5 * 8000 / 24.0))
        self.assertEqual(waveform.shape[-1], round(22 * 8000 / 24.0))

    def test_replay_native_audio_tail_uses_exact_audio_latent_ticks(self):
        _, _, waveform, sample_rate, overlap = nodes._decode_replay_preview_media(
            _IndexedFakeVAE(),
            _FakeAudioVAE(),
            torch.zeros((1, 24, 11, 1, 1), dtype=torch.float32),
            torch.zeros((1, 1, 1, 16), dtype=torch.float32),
            output_trim_frames=5,
            context_audio_t=8,
            output_frames=22,
            fps=24.0,
            replace_audio_tail_ticks=True,
        )
        self.assertEqual(sample_rate, 8000)
        self.assertEqual(overlap.shape[-1], round(8 * 8000 / nodes.AUDIO_LATENT_FPS))
        self.assertEqual(waveform.shape[-1], round(22 * 8000 / 24.0))

    def test_masked_av_prefix_inspection_keeps_the_locked_prefix(self):
        decoded, retained, waveform, sample_rate, overlap = nodes._decode_replay_preview_media(
            _IndexedFakeVAE(),
            _FakeAudioVAE(),
            torch.zeros((1, 24, 11, 1, 1), dtype=torch.float32),
            torch.zeros((1, 1, 1, 16), dtype=torch.float32),
            output_trim_frames=5,
            context_audio_t=0,
            output_frames=27,
            fps=24.0,
            masked_audio_overlap_frames=0,
            keep_masked_av_prefix=True,
        )

        self.assertEqual(sample_rate, 8000)
        self.assertIsNone(overlap)
        self.assertEqual(decoded.shape[0], 39)
        self.assertEqual(retained.shape[0], 32)
        self.assertEqual(waveform.shape[-1], round(32 * 8000 / 24.0))

    def test_preview_execution_ids_survive_wrapper_and_server_recreation(self):
        """Fresh wrappers and restarted counters cannot reuse an older render ID."""
        first = preview._AccumulatedPreviewWrapper("restart", 0, 80, 24, 1, "none")
        second = preview._AccumulatedPreviewWrapper("restart", 0, 80, 24, 1, "none")
        with patch.object(preview, "_send"), patch.object(preview, "_PREVIEW_EXECUTION_ID", 0), patch.object(preview.time, "time_ns", return_value=1800000000000000000):
            a = first.begin(1)
            b = first.begin(1)
            c = second.begin(1)
            self.assertLess(a, b)
            self.assertLess(b, c)
            # Simulate a new process with its counter reset and a later clock.
            preview._PREVIEW_EXECUTION_ID = 0
            with patch.object(preview.time, "time_ns", return_value=1800000001000000000):
                d = second.begin(1)
            self.assertLess(c, d)
            self.assertLess(d, 2 ** 53)

    def test_preview_audio_overlap_replaces_prior_groups_and_updates_cached_final_audio(self):
        wrapper = preview._AccumulatedPreviewWrapper(
            node_id="preview-audio-overlap-test",
            max_resolution=0,
            quality=80,
            fps=24.0,
            frame_stride=1,
            tiny_vae="none",
        )
        payloads = []
        with patch.object(preview, "_send", side_effect=lambda payload: payloads.append(payload)):
            ranges = [
                {"chunk": 1, "start": 0, "end": 3},
                {"chunk": 2, "start": 4, "end": 5},
                {"chunk": 3, "start": 6, "end": 8},
            ]
            execution_id = wrapper.begin(ranges, reusing_cached_chunks=True, cached_chunk_count=2, reused_chunk_numbers=(1, 3))
            wrapper.final_audio = {
                0: torch.zeros((1, 1, 4), dtype=torch.float32),
                1: torch.ones((1, 1, 2), dtype=torch.float32),
            }
            wrapper.final_audio_rates = {0: 8000, 1: 8000}
            replacement = torch.arange(10, 15, dtype=torch.float32).reshape(1, 1, 5)
            wrapper.replace_audio_tail(execution_id, 2, replacement, 8000)

        self.assertEqual(wrapper.final_audio[0].flatten().tolist(), [0.0, 10.0, 11.0, 12.0])
        self.assertEqual(wrapper.final_audio[1].flatten().tolist(), [13.0, 14.0])
        updates = [payload for payload in payloads if payload.get("action") == "chunk_audio_update"]
        self.assertEqual([payload["chunk"] for payload in updates], [0, 1])
        reset = next(payload for payload in payloads if payload.get("action") == "reset")
        self.assertTrue(reset["reusing_cached_chunks"])
        self.assertEqual(reset["cached_chunk_count"], 2)
        self.assertEqual(reset["reused_chunk_numbers"], [1, 3])

    def test_preview_shift_tooltip_receives_exact_h3_prompt(self):
        wrapper = preview._AccumulatedPreviewWrapper(
            node_id="preview-h3-prompt-test",
            max_resolution=0,
            quality=80,
            fps=24.0,
            frame_stride=1,
            tiny_vae="none",
        )
        payloads = []
        with patch.object(preview, "_send", side_effect=lambda payload: payloads.append(payload)):
            execution_id = wrapper.begin([{"chunk": 1, "start": 0, "end": 4}])
            wrapper.set_chunk(execution_id, 0, 0, 4, 0, 4, 0, "short description", None, "complete H3 prompt")

        metadata = next(payload for payload in payloads if payload.get("action") == "chunk_metadata")
        self.assertEqual(metadata["h3_prompt"], "complete H3 prompt")
        source = (PLUGIN_ROOT / "web" / "unlimited_preview.js").read_text(encoding="utf-8")
        # The sub-chunk under the pointer owns the prompt text, so no key shows that
        # sub-chunk's detailed_description and Shift its whole prompt; Ctrl keeps the
        # teacher-audio attempts, and Ctrl+Shift clears the prompt text.
        self.assertIn('const fullPrompt = String(subchunkBody?.prompt || plannedVideoText || "").trim();', source)
        self.assertIn('const plannedVideoText = Boolean(range.h3_prompt_planned) ? "" : String(range.h3_prompt || "").trim();', source)
        self.assertIn('const showAttempts = Boolean(event.ctrlKey || ctrlPromptVisible);', source)
        self.assertIn('const showFullPrompt = Boolean(!showAttempts && (event.shiftKey || shiftPromptVisible));', source)
        self.assertIn('const showNothing = Boolean((event.ctrlKey || ctrlPromptVisible) && (event.shiftKey || shiftPromptVisible));', source)
        self.assertNotIn('showSubchunk', source)
        self.assertIn('if (event.key !== "Shift" && event.key !== "Control") return;', source)
        self.assertIn('range.audio_teacher_attempts = data.audio_teacher_attempts.map', source)
        self.assertIn('range.subchunk_silent_numbers = data.subchunk_silent_numbers.map', source)
        self.assertNotIn('"Chunk prompt (audio and video):"', source)
        # A single prompt needs no label: its sections carry their own headers, and only the
        # two prompts of a diverging teacher take keep their names.
        # Each stage text carries its own name, and says whether that stage has run yet.
        self.assertIn('stageLabel("Audio prompt", audioPlanned), teacherAudioPrompt], [stageLabel("Video prompt", videoPlanned), fullPrompt]', source)
        self.assertIn('const videoPlanned = Boolean(range.h3_prompt_planned);', source)
        self.assertIn('const audioPlanned = Boolean(range.audio_teacher_prompt_planned);', source)

        node_id = "preview-audio-prompt-cache-test"
        with preview._PREVIEW_CACHE_LOCK:
            preview._PREVIEW_CACHE.pop(node_id, None)
        preview._cache_payload({"node_id": node_id, "execution": 1, "action": "reset", "chunk_ranges": [{"chunk": 1, "start": 0, "end": 3}]})
        preview._cache_payload({"node_id": node_id, "execution": 1, "action": "chunk_metadata", "chunk": 0, "h3_prompt": "audio words", "audio_teacher_prompt": "audio words", "subtitle": "audio words"})
        preview._cache_payload({"node_id": node_id, "execution": 1, "action": "chunk_metadata", "chunk": 0, "h3_prompt": "revised video words"})
        stored = preview._cached_snapshot(node_id)["reset"]["chunk_ranges"][0]
        self.assertEqual((stored["audio_teacher_prompt"], stored["h3_prompt"], stored["subtitle"]), ("audio words", "revised video words", "audio words"))

        node_id = "preview-audio-attempt-cache-test"
        with preview._PREVIEW_CACHE_LOCK:
            preview._PREVIEW_CACHE.pop(node_id, None)
        preview._cache_payload({"node_id": node_id, "execution": 1, "action": "reset", "chunk_ranges": [{"chunk": 1, "start": 0, "end": 3}]})
        preview._cache_payload({
            "node_id": node_id,
            "execution": 1,
            "action": "chunk_metadata",
            "chunk": 0,
            "h3_prompt": "retry one",
            "audio_teacher_prompt": "retry one",
            "audio_teacher_attempts": ["take one", " retry one ", ""],
            "audio_teacher_attempt_transcripts": [" heard one ", ""],
        })
        cached_range = preview._cached_snapshot(node_id)["reset"]["chunk_ranges"][0]
        self.assertEqual(cached_range["audio_teacher_attempts"], ["take one", "retry one"])
        # The empty second slot stays, so the first hearing cannot drift onto it.
        self.assertEqual(cached_range["audio_teacher_attempt_transcripts"], ["heard one", ""])

        node_id = "preview-audio-update-cache-test"
        with preview._PREVIEW_CACHE_LOCK:
            preview._PREVIEW_CACHE.pop(node_id, None)
        try:
            preview._cache_payload({
                "node_id": node_id,
                "execution": 1,
                "action": "reset",
                "chunk_ranges": [{"chunk": 1, "start": 0, "end": 3}],
            })
            preview._cache_payload({
                "node_id": node_id,
                "execution": 1,
                "action": "chunk_final",
                "chunk": 0,
                "frames": ["frame0"],
                "audio": "old-wav",
            })
            preview._cache_payload({
                "node_id": node_id,
                "execution": 1,
                "action": "chunk_audio_update",
                "chunk": 0,
                "audio": "new-wav",
                "audio_sample_rate": 8000,
            })
            cached = preview._cached_snapshot(node_id)["chunks"][0]
            self.assertEqual(cached["frames"], ["frame0"])
            self.assertEqual(cached["audio"], "new-wav")
            self.assertEqual(cached["audio_sample_rate"], 8000)
        finally:
            with preview._PREVIEW_CACHE_LOCK:
                preview._PREVIEW_CACHE.pop(node_id, None)

    def test_a_retry_keeps_the_take_it_replaced_and_reaches_the_preview(self):
        """Ctrl-hover shows the first take and every retry, in the order sampled."""
        range_item = {"audio_teacher_prompt": "take one", "h3_prompt": "take one"}
        self.assertEqual(nodes._remember_audio_teacher_attempt(range_item, "retry one", "heard one"), ["take one", "retry one"])
        self.assertEqual(range_item["audio_teacher_attempt_transcripts"], ["heard one", ""])
        # The prompt of record is overwritten by the retry, so the sequence survives it.
        range_item["audio_teacher_prompt"] = "retry one"
        self.assertEqual(nodes._remember_audio_teacher_attempt(range_item, "retry two", "heard two"), ["take one", "retry one", "retry two"])
        # One hearing per attempt, aligned with the prompts: the take a retry replaced gets
        # the transcript that caused it, and the newest retry has no hearing of its own yet.
        self.assertEqual(range_item["audio_teacher_attempt_transcripts"], ["heard one", "heard two", ""])
        self.assertEqual(nodes._remember_audio_teacher_attempt({"h3_prompt": "only"}, "retry"), ["only", "retry"])
        bare = {}
        nodes._remember_audio_teacher_attempt(bare, "retry with no hearing")
        self.assertEqual((bare["audio_teacher_attempts"], bare["audio_teacher_attempt_transcripts"]), (["retry with no hearing"], [""]))
        nodes._remember_audio_teacher_attempt(bare, "second retry", "heard now")
        self.assertEqual(bare["audio_teacher_attempt_transcripts"], ["heard now", ""])
        # A take transcribed after the retry fills the retry's own slot.
        nodes._remember_audio_teacher_transcript(bare, 1, "the retry spoke")
        self.assertEqual(bare["audio_teacher_attempt_transcripts"], ["heard now", "the retry spoke"])

        wrapper = preview._AccumulatedPreviewWrapper(
            node_id="preview-attempts-test",
            max_resolution=0,
            quality=80,
            fps=24.0,
            frame_stride=1,
            tiny_vae="none",
        )
        payloads = []
        with patch.object(preview, "_send", side_effect=lambda payload: payloads.append(payload)):
            execution = preview._PreviewExecution([wrapper], [{"chunk": 1, "start": 0, "end": 4}, {"chunk": 2, "start": 5, "end": 9}], [])
            execution.set_audio_prompt(0, "retry one", "spoken words", ["take one", "retry one"], ["heard one"])
            execution.set_audio_prompt(1, "plain prompt", "spoken words")

        retried = next(payload for payload in payloads if payload.get("chunk") == 0 and payload.get("action") == "chunk_metadata")
        plain = next(payload for payload in payloads if payload.get("chunk") == 1 and payload.get("action") == "chunk_metadata")
        self.assertEqual(retried["audio_teacher_attempts"], ["take one", "retry one"])
        self.assertEqual(retried["audio_teacher_attempt_transcripts"], ["heard one"])
        self.assertEqual(retried["audio_teacher_prompt"], "retry one")
        # A chunk that was never retried publishes no attempt list at all.
        self.assertNotIn("audio_teacher_attempts", plain)
        self.assertNotIn("audio_teacher_attempt_transcripts", plain)

        # A take transcribed on its own publishes its hearing at once: a chunk accepted on
        # the first take has no retry to carry it, and a retry's words arrive the same way.
        listened = preview._PreviewExecution([wrapper], [{"chunk": 1, "start": 0, "end": 4}], [])
        through = []
        with patch.object(preview, "_send", side_effect=lambda payload: through.append(payload)):
            listened.set_audio_attempt_transcripts(0, ["heard one", ""])
            listened.set_audio_attempt_transcripts(0, [])
        self.assertEqual(len(through), 1)
        self.assertEqual(through[0]["audio_teacher_attempt_transcripts"], ["heard one", ""])
        self.assertNotIn("audio_teacher_attempts", through[0])

        # The stored pass is what a refresh restores, so it carries the sequence.
        nodes_source = (PLUGIN_ROOT / "nodes.py").read_text(encoding="utf-8")
        self.assertIn('"attempts": [str(item) for item in (preview_chunk_ranges[audio_index].get("audio_teacher_attempts") or [])]', nodes_source)
        self.assertIn('"attempt_transcripts": [str(item or "") for item in (preview_chunk_ranges[audio_index].get("audio_teacher_attempt_transcripts") or [])]', nodes_source)
        # Every take publishes its own hearing as soon as it is transcribed, and a chunk kept
        # from the teacher-audio cache inherits its stored attempts and hearings.
        self.assertIn('preview_execution.set_audio_attempt_transcripts(audio_index, heard)', nodes_source)
        self.assertIn('stored_heard = [str(item or "").strip() for item in (stored.get("attempt_transcripts") or stored.get("retry_transcripts") or ())]', nodes_source)
        self.assertIn('preview_chunk_ranges[audio_index]["audio_teacher_attempt_transcripts"] = stored_heard', nodes_source)

    def test_a_silent_sub_chunk_publishes_the_prompt_it_is_sampled_with(self):
        """Ctrl+Shift names the sub-chunk under the pointer, so its prompt must be known."""
        range_item = {}
        # A chunk whose every sub-chunk speaks has nothing to publish: the base prompt is
        # the chunk's own.
        nodes._publish_subchunk_prompts(None, range_item, 0, None, {}, None)
        self.assertEqual(range_item, {})
        nodes._publish_subchunk_prompts(None, range_item, 0, {3: " no dialogue here ", 1: "no dialogue here"}, {}, None)
        self.assertEqual(range_item["subchunk_silent_numbers"], [1, 3])
        self.assertEqual(range_item["subchunk_silent_prompt"], "no dialogue here")
        # And what each sub-chunk is prompted with, whenever it departs from the chunk's own text:
        # the editor's wording, or the dialogue-less text of a silent window. A phase that ends up
        # with the chunk's text is left out, because the tooltip falls back to it anyway.
        nodes._publish_subchunk_prompts(None, range_item, 0, None, {}, None, {1: "  written by hand  ", 2: "chunk text"}, "chunk text")
        self.assertEqual(range_item["subchunk_prompts"], {"1": "written by hand"})

        # The teacher audio transcript is cut to each sub-chunk's own audio window. Audio
        # runs at AUDIO_LATENT_FPS (40) frames per second, so two phases of forty frames
        # own one second each and every word lands in the window it was spoken in.
        chunk = {
            "audio_start": 0,
            "phases": [
                {"audio_start": 0, "audio_end": 40},
                {"audio_start": 40, "audio_end": 80},
            ],
        }
        transcript = {"text": "one two three four", "words": [
            {"word": "one", "start": 0.1, "end": 0.4},
            {"word": "two", "start": 0.6, "end": 0.9},
            {"word": "three", "start": 1.1, "end": 1.4},
            {"word": "four", "start": 1.6, "end": 1.9},
        ]}
        heard = {}
        nodes._publish_subchunk_prompts(None, heard, 0, None, chunk, transcript)
        self.assertEqual(heard["subchunk_transcripts"], ["one two", "three four"])
        self.assertNotIn("subchunk_silent_numbers", heard)
        # A word straddling a boundary belongs to both windows, exactly as it does for the
        # speech test, and a window with no word reports nothing.
        straddling = {"words": [{"word": "bridge", "start": 0.9, "end": 1.1}]}
        nodes._publish_subchunk_prompts(None, heard, 0, None, chunk, straddling)
        self.assertEqual(heard["subchunk_transcripts"], ["bridge", "bridge"])
        silent = {"words": [{"word": "later", "start": 1.6, "end": 1.9}]}
        nodes._publish_subchunk_prompts(None, heard, 0, None, chunk, silent)
        self.assertEqual(heard["subchunk_transcripts"], ["", "later"])
        # A transcript that never arrived, or holds no words, publishes none at all: the
        # tooltip must not claim a silence it cannot know about.
        for absent in (None, {}, {"text": "nothing"}):
            bare = {}
            nodes._publish_subchunk_prompts(None, bare, 0, None, chunk, absent)
            self.assertNotIn("subchunk_transcripts", bare)
            self.assertEqual(bare, {})

        wrapper = preview._AccumulatedPreviewWrapper(
            node_id="preview-subchunks-test",
            max_resolution=0,
            quality=80,
            fps=24.0,
            frame_stride=1,
            tiny_vae="none",
        )
        payloads = []
        with patch.object(preview, "_send", side_effect=lambda payload: payloads.append(payload)):
            execution = preview._PreviewExecution([wrapper], [{"chunk": 1, "start": 0, "end": 4}], [])
            execution.set_subchunk_prompts(0, [3, 1], "no dialogue here", ["", "heard two"])
            execution.set_subchunk_prompts(0, [], "never published")
            # A chunk that speaks throughout still has transcripts worth reading.
            execution.set_subchunk_prompts(1, [], "", ["only words"])

        published = [payload for payload in payloads if payload.get("action") == "chunk_metadata"]
        self.assertEqual(len(published), 2)
        self.assertEqual(published[0]["subchunk_silent_numbers"], [1, 3])
        self.assertEqual(published[0]["subchunk_silent_prompt"], "no dialogue here")
        self.assertEqual(published[0]["subchunk_transcripts"], ["", "heard two"])
        self.assertEqual(published[1]["subchunk_transcripts"], ["only words"])
        self.assertNotIn("subchunk_silent_numbers", published[1])

        # The preview cache is what a refresh replays, so it keeps the same answer.
        node_id = "preview-subchunk-cache-test"
        with preview._PREVIEW_CACHE_LOCK:
            preview._PREVIEW_CACHE.pop(node_id, None)
        try:
            preview._cache_payload({"node_id": node_id, "execution": 1, "action": "reset", "chunk_ranges": [{"chunk": 1, "start": 0, "end": 4}]})
            preview._cache_payload({"node_id": node_id, "execution": 1, "action": "chunk_metadata", "chunk": 0, "subchunk_silent_numbers": [2], "subchunk_silent_prompt": "no dialogue here", "subchunk_transcripts": ["heard one", ""]})
            cached = preview._cached_snapshot(node_id)["reset"]["chunk_ranges"][0]
            self.assertEqual((cached["subchunk_silent_numbers"], cached["subchunk_silent_prompt"]), ([2], "no dialogue here"))
            # The empty second slot stays, so the first transcript cannot drift onto it.
            self.assertEqual(cached["subchunk_transcripts"], ["heard one", ""])
        finally:
            with preview._PREVIEW_CACHE_LOCK:
                preview._PREVIEW_CACHE.pop(node_id, None)

    def test_gemma_preproduction_uses_full_plan_when_render_is_debug_limited(self):
        full_plan = [
            {
                "frame_start": start,
                "frame_end": end,
                "output_trim_frames": 0 if index == 0 else 39,
            }
            for index, (start, end) in enumerate(
                (
                    (0, 243),
                    (204, 447),
                    (408, 651),
                    (612, 855),
                    (816, 1059),
                    (1020, 1263),
                    (1224, 1450),
                )
            )
        ]
        debug_limited_plan = full_plan[:3]
        shots = [(0, 0, 1450, "A sixty-second monologue.")]

        source_shots, request = nodes._gemma_preproduction_request(
            "detailed_description: [Shot 1] A sixty-second monologue.",
            shots,
            full_plan,
            24.0,
            True,
        )

        self.assertEqual(len(debug_limited_plan), 3)
        self.assertEqual(request["chunk_count"], 7)
        self.assertEqual(len(request["chunks"]), 7)
        self.assertEqual(request["chunks"][-1]["output_end"], 1450)
        self.assertEqual(request["chunks"][1]["output_start"], 243)
        self.assertEqual(source_shots[0]["shot_end"], 1450)

    def test_hr_endless_sampler_schema_hides_retired_experiments_and_puts_debug_last(self):
        schema = nodes.HREndlessSampler.define_schema()
        input_ids = [item.id for item in schema.inputs]

        self.assertEqual(schema.node_id, "HREndlessSampler")
        self.assertEqual(schema.display_name, "HR Endless Sampler")
        self.assertIn("video_continuation", input_ids)
        self.assertIn("audio_vae", input_ids)
        self.assertEqual(input_ids[input_ids.index("video_continuation") + 1], "video_continuation_method")
        self.assertEqual(input_ids[input_ids.index("video_continuation_method") + 1], "video_continuation_res")
        video_continuation_input = next(item for item in schema.inputs if item.id == "video_continuation")
        self.assertEqual(video_continuation_input.default, 39)
        continuation_method_input = next(item for item in schema.inputs if item.id == "video_continuation_method")
        self.assertEqual(continuation_method_input.default, nodes.VIDEO_CONTINUATION_METHOD_TAOMATE)
        self.assertEqual(tuple(continuation_method_input.options), nodes.VIDEO_CONTINUATION_METHODS)
        self.assertIn("pre_production", input_ids)
        linear_color_input = next(item for item in schema.inputs if item.id == "linear_color_compute")
        self.assertFalse(linear_color_input.default)
        audio_feather_input = next(item for item in schema.inputs if item.id == "audio_feathered_overlap")
        self.assertFalse(audio_feather_input.default)
        self.assertNotIn("cache_gemma_preproduction", input_ids)
        self.assertNotIn("gemma4_mtp", input_ids)
        self.assertFalse(nodes.ENABLE_GEMMA4_MTP)
        self.assertNotIn("pytorch_memory_fraction", input_ids)
        self.assertNotIn("video_continuation_enable", input_ids)
        self.assertFalse({
            "context_keyframes_enable",
            "context_keyframes",
            "guide_overlap_enable",
            "guide_overlap",
            "qwen_full_history",
            "prompt_preview_only",
        } & set(input_ids))
        # New widgets are appended at the bottom of the pile; the UI groups them, so the
        # schema's own order only has to keep the retired experiments hidden and the debug
        # trio where the owner expects it.
        prompt_pre_production_input = next(item for item in schema.inputs if item.id == "prompt-pre-production")
        self.assertFalse(prompt_pre_production_input.default)
        taomate_audio_teacher_input = next(item for item in schema.inputs if item.id == "taomate_audio_teacher")
        self.assertTrue(taomate_audio_teacher_input.default)
        self.assertEqual(input_ids[-8:], ["pre_production", "debug", "debug_stop_chunk", "debug_start_chunk", "attention_backend", "chunk_type", "prompt-pre-production", "taomate_audio_teacher"])
        # The panel is what puts it above chunk_frames; the schema only appends it.
        self.assertIn('{ title: "Chunking", fields: ["fps", "chunk_type", "chunk_frames"], open: true }', (PLUGIN_ROOT / "web" / "endless_sampler_ui.js").read_text(encoding="utf-8"))

        execute_params = inspect.signature(nodes.HREndlessSampler.execute).parameters
        self.assertNotIn("video_continuation_enable", execute_params)
        self.assertNotIn("context_keyframes_enable", execute_params)
        self.assertNotIn("guide_overlap_enable", execute_params)
        self.assertNotIn("qwen_full_history", execute_params)
        self.assertNotIn("prompt_preview_only", execute_params)
        self.assertIn("debug_start_chunk", execute_params)
        self.assertNotIn("cache_gemma_preproduction", execute_params)
        self.assertNotIn("gemma4_mtp", execute_params)
        self.assertIsNone(execute_params["pre_production"].default)
        self.assertFalse(execute_params["audio_feathered_overlap"].default)
        self.assertNotIn("pytorch_memory_fraction", execute_params)
        self.assertEqual(execute_params["video_continuation"].default, 39)
        self.assertEqual(
            execute_params["video_continuation_method"].default,
            nodes.VIDEO_CONTINUATION_METHOD_TAOMATE,
        )
        self.assertEqual(
            nodes.VIDEO_CONTINUATION_RESOLUTIONS,
            (
                "full",
                "0.98mp (1344x768 native)",
                "0.90mp (1280x736)",
                "0.80mp (1216x672)",
                "0.70mp (1152x640)",
                "0.60mp (1056x608)",
                "0.50mp (960x544)",
                "0.40mp (864x480)",
                "0.30mp (736x416)",
                "0.20mp (608x352)",
                "0.10mp (448x256)",
            ),
        )

    def test_pytorch_memory_fraction_sets_explicit_cuda_allocator_limit(self):
        properties = type("DeviceProperties", (), {"total_memory": 16 * 1024 ** 3})()
        with patch.object(nodes.torch.cuda, "is_available", return_value=True), \
                patch.object(nodes.torch.cuda, "set_per_process_memory_fraction") as setter, \
                patch.object(nodes.torch.cuda, "get_device_properties", return_value=properties), \
                patch.object(nodes.torch.cuda, "get_allocator_backend", return_value="cudaMallocAsync"):
            result = nodes._set_pytorch_memory_fraction(0.85, torch.device("cuda:0"))

        setter.assert_called_once_with(0.85, device=torch.device("cuda:0"))
        self.assertEqual(result["fraction"], 0.85)
        self.assertEqual(result["limit_bytes"], int(16 * 1024 ** 3 * 0.85))
        self.assertEqual(result["backend"], "cudaMallocAsync")

    def test_pytorch_memory_fraction_skips_non_cuda_runtime(self):
        with patch.object(nodes.torch.cuda, "is_available", return_value=False), \
                patch.object(nodes.torch.cuda, "set_per_process_memory_fraction") as setter:
            self.assertIsNone(nodes._set_pytorch_memory_fraction(0.85, torch.device("cpu")))
        setter.assert_not_called()

    def test_last_run_replay_cache_keeps_exact_latents_and_moves_decodes_to_proxy(self):
        video = torch.arange(24, dtype=torch.float16).reshape(1, 1, 2, 3, 4)
        audio = torch.arange(16, dtype=torch.float16).reshape(1, 1, 2, 8)
        plan = [{
            "frame_start": 0,
            "frame_end": 5,
            "video_start": 0,
            "video_end": 2,
            "audio_start": 0,
            "audio_end": 8,
            "context_video_t": 0,
            "context_audio_t": 0,
            "output_trim_frames": 0,
            "synthetic_prefix": False,
        }]
        fingerprint = nodes._replay_fingerprint(
            video,
            audio,
            plan,
            fps=24.0,
            chunk_frames=5,
            context_keyframes=0,
            guide_overlap=0,
            video_continuation=0,
            video_continuation_res="full",
            ref2va=False,
        )
        self.assertEqual(
            fingerprint["video_continuation_method"],
            nodes.VIDEO_CONTINUATION_METHOD_VIDEO1,
        )
        decoded_frames = torch.arange(60, dtype=torch.float32).reshape(5, 2, 2, 3)
        corrected_frames = decoded_frames + 0.25
        decoded_audio = torch.arange(100, dtype=torch.float32).reshape(1, 2, 50)
        with tempfile.TemporaryDirectory() as temp_root, \
                patch.object(nodes.tempfile, "gettempdir", return_value=temp_root), \
                patch.object(nodes, "save_replay_preview_proxy") as save_proxy:
            cache = nodes._LastRunReplayCache()
            cache.create(
                fingerprint,
                "original prompt",
                {
                    "video": video,
                    "audio": audio,
                    "video_noise": video + 1,
                    "audio_noise": audio + 1,
                    "noise_seed": 123,
                },
            )
            cache.save_chunk(1, {
                "sampled_video": video,
                "sampled_audio": audio,
                "previous_frame_count": 5,
                "output_video": video,
                "output_audio": audio,
                "denoised_video": video,
                "denoised_audio": audio,
                "output_template": {"batch_index": torch.tensor([0])},
                "denoised_template": {},
                "gemma_description": "directed prompt",
                "gemma_timing_plan": "timing",
                "gemma_end_state": "end",
                "debug_prompt": "chunk debug",
                "prefix_video_noise": None,
                "prefix_audio_noise": None,
                "decoded_video_frames": decoded_frames,
                "corrected_video_frames": corrected_frames,
                "decoded_preview_start": 0,
                "decoded_preview_end": 4,
                "decoded_preview_offset": 0,
                "decoded_preview_audio": decoded_audio,
                "decoded_preview_audio_rate": 48000,
                "decoded_preview_overlap_audio": None,
            }, fps=24.0)
            loaded, reason = cache.load_if_compatible(fingerprint)
            self.assertIsNone(reason)
            self.assertEqual(loaded["initial"]["noise_seed"], 123)
            self.assertEqual(loaded["initial"]["video"].device.type, "cpu")
            cached_chunk = cache.load_chunk(1)
            self.assertTrue(torch.equal(cached_chunk["sampled_video"], video.cpu()))
            self.assertNotIn("decoded_video_frames", cached_chunk)
            self.assertNotIn("corrected_video_frames", cached_chunk)
            self.assertNotIn("decoded_preview_audio", cached_chunk)
            self.assertTrue(torch.equal(save_proxy.call_args.args[1], corrected_frames))
            self.assertTrue(torch.equal(save_proxy.call_args.kwargs["audio_waveform"], decoded_audio))
            self.assertIsNone(cache.load_if_compatible({"different": True})[0])
            cache.truncate_from(1)
            self.assertFalse(cache.has_chunk(1))

    def test_replay_cache_lifecycle_selects_only_interrupted_runs_for_automatic_resume(self):
        with tempfile.TemporaryDirectory() as temp_root, \
                patch.object(nodes.tempfile, "gettempdir", return_value=temp_root):
            cache = nodes._LastRunReplayCache()
            cache.create({"geometry": "stable"}, "original prompt", {"video": torch.zeros(1)})
            loaded, reason = cache.load_if_compatible({"geometry": "stable"})
            self.assertIsNone(reason)
            self.assertEqual(
                cache.automatic_resume_chunk(loaded["manifest"], 3),
                1,
            )

            cache.save_chunk(1, {"sampled_video": torch.zeros(1)})
            loaded, _reason = cache.load_if_compatible({"geometry": "stable"})
            self.assertEqual(loaded["manifest"]["status"], "recording")
            self.assertEqual(
                cache.automatic_resume_chunk(loaded["manifest"], 3),
                2,
            )

            cache.mark_debug_stop(1)
            loaded, _reason = cache.load_if_compatible({"geometry": "stable"})
            self.assertIsNone(cache.automatic_resume_chunk(loaded["manifest"], 3))

            cache.mark_interrupted(1)
            loaded, _reason = cache.load_if_compatible({"geometry": "stable"})
            self.assertEqual(
                cache.automatic_resume_chunk(loaded["manifest"], 3),
                2,
            )

            # Sampling can finish before final decoding, grading, or output
            # assembly crashes. One-past-end restores every cached chunk and
            # enters finalization without running H3 again.
            cache.mark_interrupted(3)
            loaded, _reason = cache.load_if_compatible({"geometry": "stable"})
            self.assertEqual(
                cache.automatic_resume_chunk(loaded["manifest"], 3),
                4,
            )

            cache.mark_complete(3)
            loaded, _reason = cache.load_if_compatible({"geometry": "stable"})
            self.assertIsNone(cache.automatic_resume_chunk(loaded["manifest"], 3))

    def test_deleting_cached_chunk_preserves_later_replay_entries(self):
        with tempfile.TemporaryDirectory() as temp_root, \
                patch.object(nodes.tempfile, "gettempdir", return_value=temp_root):
            cache = nodes._LastRunReplayCache()
            cache.create({"geometry": "stable"}, "prompt", {"video": torch.zeros(1)})
            for chunk_number in range(1, 4):
                cache.save_chunk(chunk_number, {"sampled_video": torch.zeros(1)})
            cache.mark_complete(3)

            cache.delete_chunk(2)

            loaded, reason = cache.load_if_compatible({"geometry": "stable"})
            self.assertIsNone(reason)
            self.assertTrue(cache.has_chunk(1))
            self.assertFalse(cache.has_chunk(2))
            self.assertTrue(cache.has_chunk(3))
            self.assertEqual(loaded["manifest"]["status"], "interrupted")
            self.assertEqual(loaded["manifest"]["completed_chunks"], 1)
            self.assertEqual(cache.automatic_resume_chunk(loaded["manifest"], 3), 2)
            self.assertEqual(nodes._replay_cache_ui_status()["cached_chunks"], [1, 3])

    def test_preview_cache_toggle_status_preserves_interrupted_cache_visibility(self):
        with tempfile.TemporaryDirectory() as temp_root, \
                patch.object(nodes.tempfile, "gettempdir", return_value=temp_root):
            cache = nodes._LastRunReplayCache()
            original_enabled = nodes.REPLAY_CACHE_ENABLED
            stored_audio_state = dict(nodes._TEACHER_AUDIO_CACHE_STATE)
            nodes.REPLAY_CACHE_ENABLED = True
            # The teacher-audio decision is a module global, so this test states
            # the value it is pinning instead of depending on test order.
            nodes._set_teacher_audio_cache_state("idle")
            self.assertEqual(
                nodes._replay_cache_ui_status(),
                {
                    "has_cache": False,
                    "enabled": True,
                    "active": False,
                    "status": "",
                    "completed_chunks": 0,
                    "cached_chunks": [],
                    # TaoMate has no video chunk cache, so the same endpoint
                    # reports its teacher-audio entry beside the replay state.
                    "audio_cache": {
                        "has_cache": False,
                        "chunks": 0,
                        "bytes": 0,
                        "created": "",
                        "recorded": 0,
                        "kv_chunks": [],
                        "interrupted": False,
                        "reused_chunks": 0,
                        "run_reason": "",
                        "run_state": "idle",
                    },
                },
            )

            cache.create({"geometry": "stable"}, "prompt", {"video": torch.zeros(1)})
            self.assertFalse(nodes._replay_cache_ui_status()["has_cache"])
            cache.mark_interrupted(0)
            status = nodes._replay_cache_ui_status()
            self.assertTrue(status["has_cache"])
            self.assertTrue(status["enabled"])

            cache.create({"geometry": "stable"}, "prompt", {"video": torch.zeros(1)})
            cache.save_chunk(1, {"sampled_video": torch.zeros(1)})
            self.assertTrue(nodes._replay_cache_ui_status()["has_cache"])

            nodes._replay_cache_activity(True)
            try:
                status = nodes._replay_cache_ui_status()
                self.assertTrue(status["has_cache"])
                self.assertTrue(status["active"])
            finally:
                nodes._replay_cache_activity(False)

            cache.mark_interrupted(1)
            nodes._replay_cache_activity(True)
            try:
                status = nodes._replay_cache_ui_status()
                self.assertTrue(status["active"])
                self.assertTrue(status["has_cache"])
            finally:
                nodes._replay_cache_activity(False)

            nodes.REPLAY_CACHE_ENABLED = False
            self.assertFalse(nodes._replay_cache_ui_status()["enabled"])
            self.assertFalse(nodes._replay_cache_enabled())
            nodes.REPLAY_CACHE_ENABLED = original_enabled
            nodes._set_teacher_audio_cache_state(stored_audio_state["run_state"], stored_audio_state["run_reason"], stored_audio_state["reused_chunks"])
            cache.clear()
            self.assertFalse(nodes._replay_cache_ui_status()["has_cache"])

    def test_rebuilt_replay_timing_plan_updates_the_source_prompt_hash(self):
        with tempfile.TemporaryDirectory() as temp_root, \
                patch.object(nodes.tempfile, "gettempdir", return_value=temp_root), \
                patch.object(nodes, "_timing_plan_payload", return_value={"plan": "rebuilt"}):
            cache = nodes._LastRunReplayCache()
            cache.create({"geometry": "stable"}, "old source prompt", {"video": torch.zeros(1)})
            cache.save_timing_plan(object(), source_prompt="edited source prompt")

            manifest = json.loads(cache.manifest_path.read_text(encoding="utf-8"))
            timing = json.loads(cache.timing_path.read_text(encoding="utf-8"))
            self.assertEqual(
                manifest["source_prompt_sha256"],
                hashlib.sha256(b"edited source prompt").hexdigest(),
            )
            self.assertEqual(timing, {"plan": "rebuilt"})

    def test_preview_chunk_metadata_survives_a_server_state_restore(self):
        node_id = "preview-tooltip-test"
        with preview._PREVIEW_CACHE_LOCK:
            preview._PREVIEW_CACHE.pop(node_id, None)
        try:
            preview._cache_payload({
                "node_id": node_id,
                "execution": 1,
                "action": "reset",
                "chunk_ranges": [
                    {"chunk": 1, "start": 0, "end": 38},
                    {"chunk": 2, "start": 39, "end": 72},
                ],
            })
            preview._cache_payload({
                "node_id": node_id,
                "execution": 1,
                "action": "phase",
                "phase": "Gemma 4 is planning 4 source shots before H3 sampling",
                "chunk": 0,
            })
            preview._cache_payload({
                "node_id": node_id,
                "execution": 1,
                "action": "chunk_metadata",
                "chunk": 0,
                "gemma_detailed_description": "  [Shot 1] The tiger runs.  ",
                "gemma_retention_analysis": "  Gemma last-seen state for Tila.  ",
                "h3_render_seconds": 42.5,
                "gemma_seconds": 3.25,
                "gemma_preproduction_seconds": 2.0,
                "chunk_total_seconds": 48.75,
            })
            snapshot = preview._cached_snapshot(node_id)
            self.assertEqual(
                snapshot["reset"]["chunk_ranges"][0]["gemma_detailed_description"],
                "[Shot 1] The tiger runs.",
            )
            self.assertEqual(
                snapshot["reset"]["chunk_ranges"][0]["gemma_retention_analysis"],
                "Gemma last-seen state for Tila.",
            )
            self.assertEqual(snapshot["reset"]["chunk_ranges"][0]["h3_render_seconds"], 42.5)
            self.assertEqual(snapshot["reset"]["chunk_ranges"][0]["gemma_seconds"], 3.25)
            self.assertEqual(
                snapshot["reset"]["chunk_ranges"][0]["gemma_preproduction_seconds"],
                2.0,
            )
            self.assertEqual(snapshot["reset"]["chunk_ranges"][0]["chunk_total_seconds"], 48.75)
            self.assertEqual(
                snapshot["phase"]["phase"],
                "Gemma 4 is planning 4 source shots before H3 sampling",
            )
            self.assertNotIn("gemma_detailed_description", snapshot["reset"]["chunk_ranges"][1])
        finally:
            with preview._PREVIEW_CACHE_LOCK:
                preview._PREVIEW_CACHE.pop(node_id, None)

    def test_replay_chunk_latent_is_rebuilt_as_a_playable_preview_group(self):
        class LatentFormat:
            latent_rgb_factors = [[0.0, 0.0, 0.0] for _index in range(24)]
            latent_rgb_factors_bias = None
            latent_rgb_factors_reshape = None

        wrapper = preview._AccumulatedPreviewWrapper(
            "replay-preview-test",
            max_resolution=0,
            quality=80,
            fps=24.0,
            frame_stride=1,
            tiny_vae="none",
        )
        payloads = []
        with patch.object(preview, "_send", side_effect=lambda payload: payloads.append(payload)):
            execution_id = wrapper.begin([
                {"chunk": 1, "start": 0, "end": 38},
                {"chunk": 2, "start": 39, "end": 72},
            ])
            wrapper.restore_chunk(
                execution_id,
                index=0,
                video=torch.zeros((1, 24, 12, 2, 2), dtype=torch.float32),
                sampled_start=0,
                sampled_end=38,
                output_start=0,
                output_end=38,
                trim_steps=0,
                latent_format=LatentFormat(),
                gemma_detailed_description="[Shot 1] The tiger runs.",
                gemma_retention_analysis="Preserve the established jungle lighting.",
            )

        restored = payloads[-1]
        self.assertEqual(restored["action"], "chunk")
        self.assertEqual(restored["chunk"], 0)
        self.assertEqual(restored["step"], 0)
        self.assertEqual(restored["frame_numbers"][0], 0)
        self.assertEqual(len(restored["frames"]), 12)
        self.assertEqual(restored["gemma_detailed_description"], "[Shot 1] The tiger runs.")
        self.assertEqual(
            restored["gemma_retention_analysis"],
            "Preserve the established jungle lighting.",
        )

    def test_final_vae_chunk_replaces_latent_preview_with_every_pixel_frame_and_audio(self):
        wrapper = preview._AccumulatedPreviewWrapper(
            "final-preview-test",
            max_resolution=0,
            quality=80,
            fps=24.0,
            frame_stride=4,
            tiny_vae="none",
        )
        payloads = []
        with patch.object(preview, "_send", side_effect=lambda payload: payloads.append(payload)):
            execution_id = wrapper.begin([{"chunk": 1, "start": 10, "end": 13}])
            wrapper.finalize_chunk(
                execution_id,
                0,
                torch.linspace(0, 1, 4 * 2 * 2 * 3, dtype=torch.float32).reshape(4, 2, 2, 3),
                10,
                13,
                audio_waveform=torch.zeros((1, 2, 1000), dtype=torch.float32),
                audio_sample_rate=8000,
                gemma_detailed_description="The final directed prompt.",
            )

        finalized = payloads[-1]
        self.assertEqual(finalized["action"], "chunk_final")
        self.assertTrue(finalized["finalized"])
        # Final VAE publishing deliberately ignores the live latent stride so
        # browser arrows advance one real output frame at a time.
        self.assertEqual(finalized["frame_numbers"], [10, 11, 12, 13])
        self.assertEqual(len(finalized["frames"]), 4)
        self.assertEqual(finalized["previewer"], "Full VAE (final)")
        self.assertEqual(finalized["audio_mime"], "audio/wav")
        self.assertTrue(base64.b64decode(finalized["audio"]).startswith(b"RIFF"))

    def test_final_chunk_payload_replaces_cached_latent_group_for_browser_refresh(self):
        node_id = "final-preview-cache-test"
        with preview._PREVIEW_CACHE_LOCK:
            preview._PREVIEW_CACHE.pop(node_id, None)
        try:
            preview._cache_payload({
                "node_id": node_id,
                "execution": 3,
                "action": "reset",
                "chunk_ranges": [{"chunk": 1, "start": 0, "end": 1}],
            })
            preview._cache_payload({
                "node_id": node_id,
                "execution": 3,
                "action": "chunk",
                "chunk": 0,
                "frames": ["latent"],
            })
            preview._cache_payload({
                "node_id": node_id,
                "execution": 3,
                "action": "chunk_final",
                "chunk": 0,
                "frames": ["frame0", "frame1"],
                "frame_numbers": [0, 1],
                "audio": "wav",
            })
            snapshot = preview._cached_snapshot(node_id)
            self.assertEqual(snapshot["chunks"][0]["action"], "chunk_final")
            self.assertEqual(snapshot["chunks"][0]["frames"], ["frame0", "frame1"])
            self.assertEqual(snapshot["chunks"][0]["audio"], "wav")
        finally:
            with preview._PREVIEW_CACHE_LOCK:
                preview._PREVIEW_CACHE.pop(node_id, None)

    def test_late_latent_payload_cannot_replace_cached_final_chunk(self):
        node_id = "final-preview-late-latent-test"
        with preview._PREVIEW_CACHE_LOCK:
            preview._PREVIEW_CACHE.pop(node_id, None)
        try:
            preview._cache_payload({
                "node_id": node_id,
                "execution": 4,
                "action": "reset",
                "chunk_ranges": [{"chunk": 1, "start": 0, "end": 1}],
            })
            preview._cache_payload({
                "node_id": node_id,
                "execution": 4,
                "action": "chunk_final",
                "chunk": 0,
                "frames": ["frame0", "frame1"],
                "frame_numbers": [0, 1],
                "audio": "wav",
            })
            # Simulate a live-preview websocket/encoder payload arriving after
            # the browser has begun restoring the completed server snapshot.
            preview._cache_payload({
                "node_id": node_id,
                "execution": 4,
                "action": "chunk",
                "chunk": 0,
                "frames": ["latent"],
            })
            snapshot = preview._cached_snapshot(node_id)
            self.assertEqual(snapshot["chunks"][0]["action"], "chunk_final")
            self.assertEqual(snapshot["chunks"][0]["frames"], ["frame0", "frame1"])
            self.assertEqual(snapshot["chunks"][0]["audio"], "wav")
        finally:
            with preview._PREVIEW_CACHE_LOCK:
                preview._PREVIEW_CACHE.pop(node_id, None)

    def test_audio_preview_decode_trims_latent_prefix_and_exact_video_duration(self):
        class FakeAudioVAE:
            audio_sample_rate = 8000

            def decode(self, _latent):
                # VAE output layout is [B,S,C].
                return torch.ones((1, 2000, 2), dtype=torch.float32)

        waveform, sample_rate = nodes._decode_audio_preview(
            FakeAudioVAE(),
            torch.zeros((1, 32, 2, 10), dtype=torch.float32),
            trim_latent_steps=2,
            output_frames=2,
            fps=20,
        )
        self.assertEqual(sample_rate, 8000)
        self.assertEqual(tuple(waveform.shape), (1, 2, 800))

    def test_preparation_progress_reports_to_console_and_preview(self):
        phases = []

        class FakePreview:
            def set_phase(self, phase, *, chunk=None):
                phases.append((phase, chunk))

        with patch.object(nodes.logging, "info") as logged:
            with nodes._PreparationProgress(
                "Gemma 4 is planning source shots",
                FakePreview(),
                chunk=2,
                interval=60,
            ):
                pass

        self.assertEqual(len(phases), 2)
        self.assertEqual(phases[0][1], 2)
        self.assertIn("still working", phases[0][0])
        self.assertIn("complete", phases[1][0])
        self.assertEqual(logged.call_count, 2)

    def test_gemma_directing_preparation_uses_an_indeterminate_live_tqdm_bar(self):
        bars = []

        class FakeBar:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)
                self.n = 0
                self.disable = False
                self.refresh_count = 0
                self.closed = False

            def refresh(self):
                self.refresh_count += 1

            def close(self):
                self.closed = True

        def fake_tqdm(**kwargs):
            bar = FakeBar(**kwargs)
            bars.append(bar)
            return bar

        with patch.object(nodes, "tqdm", fake_tqdm), patch.object(nodes.logging, "info"):
            with nodes._PreparationProgress(
                "Chunk 4/10: directing chunk",
                interval=60,
                live_console_bar=True,
            ):
                pass

        self.assertEqual(len(bars), 1)
        self.assertEqual(bars[0].unit, "gemma")
        self.assertEqual(bars[0].total, 30)
        self.assertGreaterEqual(bars[0].refresh_count, 2)
        self.assertTrue(bars[0].closed)

    def test_gemma_progress_displays_live_decode_tokens_per_second(self):
        phases = []

        class FakePreview:
            def set_phase(self, phase, *, chunk=None):
                phases.append((phase, chunk))

        class FakeBar:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)
                self.n = 0
                self.disable = False
                self.postfix = ""

            def set_postfix_str(self, postfix, refresh=False):
                self.postfix = postfix

            def refresh(self):
                pass

            def close(self):
                pass

        with patch.object(nodes, "tqdm", lambda **kwargs: FakeBar(**kwargs)), \
                patch.object(nodes.logging, "info"):
            with nodes._PreparationProgress(
                "Chunk 2/8: directing chunk",
                FakePreview(),
                chunk=1,
                interval=60,
                live_console_bar=True,
            ) as progress:
                progress.update_token_progress(96, 127.45, 1)
                self.assertIn("96 tokens, 127.5 tokens/sec", progress._bar.postfix)

        self.assertTrue(any("127.5 tokens/sec" in phase for phase, _chunk in phases))

    def test_timing_preproduction_is_logged_before_chunk_transcripts(self):
        with tempfile.TemporaryDirectory() as temp_root, \
                patch.object(nodes.tempfile, "gettempdir", return_value=temp_root), \
                patch.object(nodes.logging, "info"):
            path = nodes._begin_last_gemma_prompt_log(
                39, 0, 0, 22, nodes.VIDEO_CONTINUATION_METHOD_VIDEO1, "full", 24.0, 3
            )
            nodes._append_gemma_timing_plan(
                path,
                "Source Shot 1: immutable preproduction timing schedule",
                system_prompt="preproduction system",
                planning_prompt="preproduction request",
                gemma_response='{"shots": []}',
            )
            nodes._append_last_gemma_prompt(
                path,
                "=== Chunk 1 ===",
                "first H3 prompt",
                observation_prompt="first Gemma request",
                gemma_response='{"detailed_description":"first response"}',
            )
            content = path.read_text(encoding="utf-8")
            self.assertIn("=== GEMMA PREPRODUCTION SYSTEM PROMPT ===", content)
            self.assertIn("=== GEMMA SHOT TIMING PREPRODUCTION ===", content)
            self.assertLess(content.index("preproduction request"), content.index("=== Chunk 1 ==="))
            self.assertLess(content.index("Source Shot 1: immutable"), content.index("=== Chunk 1 ==="))

    def test_last_gemma_prompt_log_is_replaced_then_flushed_per_chunk(self):
        with tempfile.TemporaryDirectory() as temp_root, \
                patch.object(nodes.tempfile, "gettempdir", return_value=temp_root), \
                patch.object(nodes.logging, "info"):
            path = nodes._begin_last_gemma_prompt_log(
                39, 0, 0, 22, nodes.VIDEO_CONTINUATION_METHOD_VIDEO1, "full", 24.0, 3
            )
            nodes._append_last_gemma_prompt(
                path,
                "=== Chunk 1 ===",
                "first H3 prompt",
                system_prompt="system instructions",
                observation_prompt="first Gemma request",
                gemma_response='{"detailed_description":"first response"}',
            )
            nodes._append_last_gemma_prompt(
                path,
                "=== Chunk 2 ===",
                "second H3 prompt",
                observation_prompt="second Gemma request",
                gemma_response='{"detailed_description":"second response"}',
                validation_warnings=("Gemma 4 returned 2 shot markers; this chunk requires 3",),
            )

            self.assertEqual(path.name, nodes.GEMMA_PROMPT_LOG_FILENAME)
            content = path.read_text(encoding="utf-8")
            self.assertIn("Configuration: chunk_frames=39, context_keyframes=0", content)
            self.assertEqual(content.count("=== GEMMA SYSTEM PROMPT ==="), 1)
            self.assertIn("=== GEMMA SYSTEM PROMPT ===\nsystem instructions", content)
            separator = "=" * 200
            self.assertIn(f"{separator}\n=== Chunk 1 ===", content)
            self.assertIn(f"{separator}\n=== Chunk 2 ===", content)
            self.assertLess(content.index("first Gemma request"), content.index("first response"))
            self.assertLess(content.index("first response"), content.index("first H3 prompt"))
            self.assertLess(content.index("second Gemma request"), content.index("second response"))
            self.assertLess(content.index("second response"), content.index("second H3 prompt"))
            self.assertIn("=== GEMMA VALIDATION WARNINGS ===", content)
            self.assertIn("Gemma 4 returned 2 shot markers; this chunk requires 3", content)

            replacement = nodes._begin_last_gemma_prompt_log(
                56, 5, 0, 0, nodes.VIDEO_CONTINUATION_METHOD_VIDEO1, "full", 24.0, 2
            )
            replacement_content = replacement.read_text(encoding="utf-8")
            self.assertIn("Configuration: chunk_frames=56, context_keyframes=5", replacement_content)
            self.assertNotIn("first Gemma request", replacement_content)

            image_directory = nodes._reset_last_gemma_image_log()
            stale_image = image_directory / "stale.jpg"
            stale_image.write_bytes(b"stale")
            replacement_image_directory = nodes._reset_last_gemma_image_log()
            self.assertEqual(replacement_image_directory, image_directory)
            self.assertFalse(stale_image.exists())

    def test_observation_samples_only_retained_previous_output(self):
        frames, indices = nodes._decoded_video_frames(
            _FakeVAE(),
            object(),
            include_final=True,
            start_frame=5,
        )
        self.assertEqual(indices, [5, 17, 29, 38])
        self.assertEqual(frames.shape[0], 4)

    def test_generated_video_observations_match_stock_h3_reference_video_canvas(self):
        self.assertEqual(nodes._reference_video_canvas(1920, 1088), (1344, 768))
        self.assertEqual(nodes._reference_video_canvas(2048, 1152), (1344, 768))
        self.assertEqual(nodes._reference_video_canvas(640, 352), (640, 352))
        self.assertEqual(nodes._reference_video_canvas(1088, 1920), (768, 1344))

    def test_continuation_reference_is_resized_in_pixels_and_vae_encoded(self):
        class RecordingVAE:
            def __init__(self):
                self.encoded_shape = None

            def encode(self, frames):
                self.encoded_shape = tuple(frames.shape)
                return torch.zeros((1, 24, 7, frames.shape[1] // 16, frames.shape[2] // 16))

        frames = torch.zeros((22, 64, 128, 3), dtype=torch.float32)
        vae = RecordingVAE()
        with patch.dict(nodes.VIDEO_CONTINUATION_CANVASES, {"test": (64, 32)}):
            latent, canvas = nodes._encode_resized_continuation_reference(vae, frames, "test")

        self.assertEqual(canvas, (64, 32))
        self.assertEqual(vae.encoded_shape, (22, 32, 64, 3))
        self.assertEqual(tuple(latent.shape), (1, 24, 7, 2, 4))

    def test_full_continuation_reference_keeps_original_latent_without_reencoding(self):
        class FailingVAE:
            def encode(self, _frames):
                raise AssertionError("full must not re-encode Video1")

        frames = torch.zeros((22, 64, 128, 3), dtype=torch.float32)
        latent, canvas = nodes._encode_resized_continuation_reference(FailingVAE(), frames, "full")
        self.assertIsNone(latent)
        self.assertEqual(canvas, (128, 64))

    def test_continuation_payload_reports_raw_bytes_and_attention_rows(self):
        reference = torch.zeros((1, 24, 7, 34, 60), dtype=torch.bfloat16)
        audio = torch.zeros((1, 32, 2, 37), dtype=torch.bfloat16)
        boundary = torch.zeros((1, 24, 2, 68, 120), dtype=torch.bfloat16)
        target_video = torch.zeros((1, 24, 17, 68, 120), dtype=torch.bfloat16)
        target_audio = torch.zeros((1, 32, 2, 93), dtype=torch.bfloat16)
        full_reference = torch.zeros((1, 24, 7, 68, 120), dtype=torch.bfloat16)

        metrics = nodes._continuation_payload_metrics(
            reference,
            audio,
            boundary,
            target_video,
            target_audio,
            full_reference,
        )

        self.assertEqual(metrics["video_bytes"], 685440)
        self.assertEqual(metrics["audio_bytes"], 4736)
        self.assertEqual(metrics["boundary_bytes"], 783360)
        self.assertEqual(metrics["total_bytes"], 1473536)
        self.assertEqual(metrics["video_rows"], 3570)
        self.assertEqual(metrics["audio_rows"], 74)
        self.assertEqual(metrics["boundary_rows"], 4080)
        self.assertEqual(metrics["total_rows"], 7724)
        self.assertEqual(metrics["target_rows"], 34866)
        self.assertEqual(metrics["full_reference_rows"], 14280)

    def test_observation_can_return_exact_full_resolution_final_frame(self):
        frames, indices, final_frame = nodes._decoded_video_frames(
            _IndexedFakeVAE(),
            object(),
            include_final=True,
            start_frame=5,
            return_final_frame=True,
        )
        self.assertEqual(indices, [5, 17, 29, 38])
        self.assertEqual(frames.shape[0], 4)
        self.assertEqual(final_frame.shape, (1, 2, 2, 3))
        self.assertTrue(torch.all(final_frame == 38))
        self.assertEqual(final_frame.device.type, "cpu")

    def test_target_shots_omit_opening_marker_for_mid_shot_and_keep_real_local_cut(self):
        shots = [
            (0, 0, 68, "Tiger approaches the temple."),
            (1, 68, 117, "Tiger enters the temple and stops."),
        ]
        records = nodes._gemma_shot_records(
            shots,
            range_start=50,
            range_end=89,
            sampled_start=50,
            fps=24.0,
            target=True,
        )
        self.assertEqual([record["source_body"] for record in records], [shot[3] for shot in shots])
        self.assertIsNone(records[0]["required_marker"])
        self.assertEqual(records[1]["required_marker"], "[Shot 2] At 00:00.750,")

    def test_target_shots_use_opening_marker_only_at_real_physical_shot_start(self):
        shots = [
            (0, 0, 68, "Tiger approaches the temple."),
            (1, 68, 117, "Tiger enters the temple and stops."),
        ]
        at_real_start = nodes._gemma_shot_records(
            shots,
            range_start=68,
            range_end=107,
            sampled_start=68,
            fps=24.0,
            target=True,
        )
        self.assertEqual(at_real_start[0]["required_marker"], "[Shot 2]")

        after_carried_prefix = nodes._gemma_shot_records(
            shots,
            range_start=68,
            range_end=107,
            sampled_start=63,
            fps=24.0,
            target=True,
        )
        self.assertEqual(after_carried_prefix[0]["required_marker"], "[Shot 2] At 00:00.208,")

    def test_target_shots_omit_cut_that_is_complete_inside_discarded_prefix(self):
        shots = [
            (4, 259, 359, "Heman warns the others."),
            (5, 359, 414, "Cut to Tila reacting inside the temple."),
        ]
        records = nodes._gemma_shot_records(
            shots,
            range_start=362,
            range_end=413,
            sampled_start=357,
            fps=24.0,
            target=True,
        )

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["shot_number"], 6)
        self.assertIsNone(records[0]["required_marker"])

    def test_prompt_preview_omits_shot_one_for_mid_shot_continuation(self):
        prompt = (
            "detailed_description: [Shot 1] The tiger runs through the jungle. "
            "[Shot 2] At 00:02.833, The tiger enters the temple."
        )
        rewritten = nodes._prompt_for_chunk(
            prompt,
            frame_start=34,
            frame_end=73,
            total_frames=73,
            fps=24.0,
            content_start=39,
            continuation=True,
        )
        description = rewritten.split("detailed_description:", 1)[1]
        self.assertNotIn("[Shot 1]", description)
        self.assertIn("[Shot 2] At 00:01.417,", description)

        boundary = nodes._prompt_for_chunk(
            prompt,
            frame_start=0,
            frame_end=39,
            total_frames=73,
            fps=24.0,
        )
        self.assertIn("[Shot 1]", boundary)

    def test_chunk_prompt_preserves_only_global_retention_and_ignores_dynamic_values(self):
        prompt = (
            "subject_definitions:\nTila is <Subject 2>.\nHeman is <Subject 1>.\n\n"
            "retention_analysis:\nKeep identities consistent.\n\n"
            "detailed_description: [Shot 1] Original description.\n\n"
            "overall_soundscape: temple ambience"
        )
        retention_value = (
            "Tila (<Subject 2>) is mounted behind Heman on the tiger inside the temple, leaning forward; "
            "Heman (<Subject 1>) is mounted in front of Tila, holding the harness as the tiger moves."
        )

        rewritten = nodes._prompt_with_gemma_description(
            prompt,
            "In a closeup, Tila (<Subject 2>) reacts to an off-screen roar.",
            continuation_video_label="<Video 1>",
            continuation_audio_label="<Audio 1>",
            retention_analysis=retention_value,
        )

        self.assertFalse(nodes.INCLUDE_PER_CHUNK_RETENTION_ANALYSIS)
        self.assertEqual(rewritten.count("retention_analysis:"), 1)
        self.assertIn("retention_analysis:\nKeep identities consistent.", rewritten)
        self.assertIn(
            "<Audio 1>: reference - its audible continuity guides the new audio without copying the original signal.",
            rewritten,
        )
        self.assertNotIn(retention_value, rewritten)
        self.assertNotIn("fully_preserved", rewritten)
        self.assertNotIn("continuation starting point for this chunk", rewritten)
        # Video continuation remains declared in its established sections. The
        # full Audio reference is intentionally retained even when dynamic
        # Gemma character-state retention prose is disabled.
        self.assertIn("<Video 1>", rewritten)
        self.assertIn("<Audio 1>", rewritten)
        self.assertIn(
            "<Audio 1> is the previous video's full audio reference for seamless continuation in this video.",
            rewritten,
        )
        self.assertEqual(nodes._chunk_retention_analysis(retention_value), retention_value)

    def test_audio_only_reference_names_previous_speakers_and_languages(self):
        prompt = (
            "subject_definitions:\nTila is <Subject 2>.\n\n"
            "retention_analysis:\nKeep Tila consistent.\n\n"
            "detailed_description: [Shot 1] Tila continues.\n\n"
            "overall_soundscape: temple ambience"
        )
        previous = (
            "<Subject 2> (S1) says: <d>[English] Stay close!</d> "
            "<Subject 1> (S2) replies: <d>[Spanish] Vamos.</d>"
        )
        speakers = nodes._audio_reference_speakers(previous)
        rewritten = nodes._prompt_with_gemma_description(
            prompt,
            "Tila continues walking.",
            continuation_audio_label="<Audio 1>",
            audio_speakers=speakers,
        )

        self.assertEqual(speakers, (
            ("<Subject 2>", "S1", ("English",)),
            ("<Subject 1>", "S2", ("Spanish",)),
        ))
        self.assertIn("voice-timbre reference for <Subject 2> (S1) and <Subject 1> (S2)", rewritten)
        self.assertIn("containing spoken English and Spanish vocal layers", rewritten)
        self.assertIn("vocal timbres guide the dialogue delivery of <Subject 2> and <Subject 1>", rewritten)
        self.assertNotIn("<Video 1>", rewritten)

    def test_masked_av_native_boundary_uses_selected_continuation_duration(self):
        """The synthetic native boundary follows the selected overlap duration."""
        self.assertFalse(nodes.ENABLE_MASKED_AV_OVERLAP)
        plan = nodes._chunk_plan_without_overlap(
            nodes._video_steps(73),
            nodes._audio_steps(73),
            39,
            22,
        )
        boundary, start = nodes._video_continuation_boundary_guide(
            torch.zeros((1, 24, 12, 1, 1)), plan[1], 0, True,
        )
        self.assertEqual(start, 0)
        self.assertEqual(plan[1]["output_trim_frames"], 22)
        self.assertEqual(plan[1]["context_video_t"], nodes._video_steps(22))
        self.assertEqual(plan[1]["context_audio_t"], nodes._audio_steps(22))
        self.assertEqual(boundary.shape[2], nodes._video_steps(22))
        context = nodes._gemma_conditioning_context(
            True, 0, 0, 22, None, "<Audio 1>", False,
            nodes.VIDEO_CONTINUATION_METHOD_MASKED_AV, False,
        )
        self.assertIn("22-frame video/audio boundary", context)
        self.assertIn("discarded temporal packing prefix", context)
        self.assertIn("without a separate Audio reference", context)

    def test_whole_previous_chunk_audio_uses_a_standalone_h3_audio_reference(self):
        audio = torch.zeros((1, 32, 2, 207), dtype=torch.float32)
        block = nodes._audio_ref_block(audio)
        self.assertEqual(block["kind"], "audio")
        self.assertEqual(block["ref_audio_t"], 207)
        self.assertIs(block["audio_latent"], audio)

    def test_keyframes_use_truthful_physical_overlap_geometry(self):
        total_frames = 56
        plan = nodes._chunk_plan(
            nodes._video_steps(total_frames),
            nodes._audio_steps(total_frames),
            39,
            22,
        )
        self.assertEqual(len(plan), 2)
        self.assertEqual((plan[1]["frame_start"], plan[1]["frame_end"]), (17, 56))
        self.assertEqual(plan[1]["output_trim_frames"], 22)
        self.assertEqual(plan[1]["context_video_t"], nodes._video_steps(22))
        self.assertNotIn("synthetic_prefix", plan[1])
        keyframes, guide, video, keyframe_t = nodes._continuation_controls(22, 0, 0, 39)
        self.assertEqual((keyframes, guide, video, keyframe_t), (22, 0, 0, nodes._video_steps(22)))

    def test_keyframe_overlap_must_be_smaller_than_chunk(self):
        with self.assertRaisesRegex(ValueError, "must be smaller"):
            nodes._continuation_controls(39, 0, 0, 39)

    def test_video_continuation_allows_equal_chunk_and_clamps_a_larger_request(self):
        self.assertEqual(
            nodes._continuation_controls(0, 0, 22, 22)[:3],
            (0, 0, 22),
        )

    def test_masked_av_continuation_uses_requested_overlap_inside_chunk_capacity(self):
        plan = nodes._chunk_plan(
            nodes._video_steps(107),
            nodes._audio_steps(107),
            56,
            22,
        )
        self.assertEqual(plan[0]["output_trim_frames"], 0)
        self.assertEqual(plan[1]["output_trim_frames"], 22)
        self.assertEqual(plan[1]["context_video_t"], nodes._video_steps(22))
        self.assertEqual(plan[1]["frame_end"] - plan[1]["frame_start"], 56)
        self.assertEqual(
            plan[1]["frame_end"] - (plan[1]["frame_start"] + plan[1]["output_trim_frames"]),
            34,
        )
        self.assertNotIn("synthetic_prefix", plan[1])

    def test_masked_av_target_copies_tail_and_feathers_only_audio_endpoint(self):
        chunk_video = torch.full((1, 2, 7, 2, 2), -1.0)
        chunk_audio = torch.full((1, 3, 2, 20), -1.0)
        previous_video = torch.arange(10, dtype=torch.float32).reshape(1, 1, 10, 1, 1).expand(1, 2, 10, 2, 2)
        previous_audio = torch.arange(30, dtype=torch.float32).reshape(1, 1, 1, 30).expand(1, 3, 2, 30)

        target_video, target_audio, nested_mask = nodes._masked_av_overlap_target(
            chunk_video,
            chunk_audio,
            previous_video,
            previous_audio,
            context_video_t=2,
            context_audio_t=10,
            feather_ticks=8,
        )
        video_mask, audio_mask = nested_mask.unbind()
        self.assertTrue(torch.equal(target_video[:, :, :2], previous_video[:, :, -2:]))
        self.assertTrue(torch.equal(target_audio[..., :10], previous_audio[..., -10:]))
        self.assertEqual(torch.count_nonzero(video_mask[:, :, :2]).item(), 0)
        self.assertEqual(video_mask[:, :, 2:].min().item(), 1.0)
        self.assertEqual(torch.count_nonzero(audio_mask[..., :2]).item(), 0)
        expected = torch.tensor([
            0.0380602, 0.1464466, 0.3086583, 0.5,
            0.6913417, 0.8535534, 0.9619398, 1.0,
        ])
        self.assertTrue(torch.allclose(audio_mask[0, 0, 0, 2:10], expected, atol=1e-5))
        self.assertEqual(audio_mask[..., 10:].min().item(), 1.0)

    def test_masked_av_default_audio_overlap_is_fully_frozen(self):
        chunk_video = torch.zeros((1, 2, 7, 2, 2), dtype=torch.float32)
        chunk_audio = torch.zeros((1, 3, 2, 20), dtype=torch.float32)
        previous_video = torch.ones((1, 2, 10, 2, 2), dtype=torch.float32)
        previous_audio = torch.ones((1, 3, 2, 30), dtype=torch.float32)

        _video, _audio, nested_mask = nodes._masked_av_overlap_target(
            chunk_video, chunk_audio, previous_video, previous_audio, 2, 10
        )
        _video_mask, audio_mask = nested_mask.unbind()
        self.assertEqual(nodes.MASKED_AV_AUDIO_FEATHER_TICKS, 0)
        self.assertEqual(torch.count_nonzero(audio_mask[..., :10]).item(), 0)
        self.assertEqual(audio_mask[..., 10:].min().item(), 1.0)

    def test_native_audio_boundary_seeds_only_audio_and_linearly_releases_it(self):
        chunk_video = torch.zeros((1, 2, 7, 2, 2), dtype=torch.float32)
        chunk_audio = torch.full((1, 3, 2, 20), -1.0)
        previous_audio = torch.arange(30, dtype=torch.float32).reshape(1, 1, 1, 30).expand(1, 3, 2, 30)
        target_audio, nested_mask = nodes._native_audio_boundary_target(
            chunk_video, chunk_audio, previous_audio, 10,
        )
        video_mask, audio_mask = nested_mask.unbind()
        positions = torch.linspace(0.0, 1.0, 10)
        expected = positions
        self.assertTrue(torch.equal(target_audio[..., :10], previous_audio[..., -10:]))
        self.assertTrue(torch.equal(target_audio[..., 10:], chunk_audio[..., 10:]))
        self.assertEqual(video_mask.min().item(), 1.0)
        self.assertTrue(torch.allclose(audio_mask[0, 0, 0, :10], expected))
        self.assertEqual(audio_mask[..., 10:].min().item(), 1.0)

    def test_native_audio_boundary_releases_only_final_word_ticks(self):
        chunk_video = torch.zeros((1, 2, 7, 2, 2), dtype=torch.float32)
        chunk_audio = torch.full((1, 3, 2, 20), -1.0)
        previous_audio = torch.arange(30, dtype=torch.float32).reshape(1, 1, 1, 30).expand(1, 3, 2, 30)

        target_audio, nested_mask = nodes._native_audio_boundary_target(chunk_video, chunk_audio, previous_audio, 10, 3)
        _video_mask, audio_mask = nested_mask.unbind()

        self.assertTrue(torch.equal(target_audio[..., :10], previous_audio[..., -10:]))
        self.assertEqual(torch.count_nonzero(audio_mask[..., :7]).item(), 0)
        self.assertTrue(torch.allclose(audio_mask[0, 0, 0, 7:10], torch.tensor([0.0, 0.5, 1.0])))
        self.assertEqual(audio_mask[..., 10:].min().item(), 1.0)

    def test_native_av_boundary_copies_tail_and_releases_both_streams(self):
        """The 39-frame prefix uses temporal weights and leaves the suffix free."""
        video = torch.zeros((1, 2, 17, 2, 2))
        audio = torch.zeros((1, 3, 2, 100))
        tail = torch.ones((1, 2, 12, 2, 2))
        audio_tail = torch.ones((1, 3, 2, 65))
        out_video, out_audio, masks = nodes._native_audio_boundary_target(video, audio, audio_tail, 65, 20, previous_video=tail)
        vm, am = masks.unbind()
        self.assertTrue(torch.equal(out_video[:, :, :12], tail))
        self.assertTrue(torch.equal(out_audio[..., :65], audio_tail))
        self.assertEqual(out_video[:, :, 12:].count_nonzero().item(), 0)
        self.assertEqual(video.count_nonzero().item(), 0)
        self.assertEqual(vm[0, 0, 0, 0, 0].item(), 0)
        self.assertEqual(vm[0, 0, 11, 0, 0].item(), 1)
        self.assertEqual(am[0, 0, 0, 64].item(), 1)
        self.assertEqual(vm[:, :, 12:].min().item(), 1)
        self.assertEqual(am[..., 65:].min().item(), 1)
        position = ((34.0 / 38.0 * 64.0) - 45.0) / 19.0
        self.assertAlmostEqual(vm[0, 0, 10, 0, 0].item(), position, places=5)

    def test_last_dialogue_word_feather_ticks_uses_only_terminal_word(self):
        with patch.object(nodes, "_dialogue_word_weights", return_value=((None, 0.165),)):
            ticks = nodes._last_dialogue_word_feather_ticks("<d>[English] Earlier words. The</d>", 66)

        self.assertEqual(ticks, 7)
        self.assertEqual(nodes._last_dialogue_word_feather_ticks("plain narrative", 66), 0)

    def test_masked_av_replaces_frozen_video_prefix_with_corrected_reencode(self):
        chunk_video = torch.zeros((1, 24, 12, 2, 3), dtype=torch.float32)
        corrected_reencode = torch.full((1, 24, 12, 2, 3), 0.75, dtype=torch.float32)

        updated = nodes._replace_masked_av_video_prefix(chunk_video, corrected_reencode, 12)

        self.assertTrue(torch.equal(updated, corrected_reencode))
        self.assertTrue(torch.equal(chunk_video, torch.zeros_like(chunk_video)))
        with self.assertRaisesRegex(ValueError, "shape"):
            nodes._replace_masked_av_video_prefix(chunk_video, corrected_reencode[:, :, :-1], 12)

    def test_masked_av_boundary_guides_encode_every_overlap_image_separately(self):
        class DummyVAE:
            def __init__(self):
                self.encoded = []

            def encode(self, frames):
                self.encoded.append(frames.clone())
                return torch.full((1, 24, 1, 2, 2), float(len(self.encoded)))

        vae = DummyVAE()
        decoded = torch.linspace(0.0, 0.9, 30 * 3 * 2 * 3, dtype=torch.float32).reshape(30, 3, 2, 3)
        guides = nodes._masked_av_boundary_guides(vae, decoded, 5)

        self.assertEqual([item["resolved_frame_index"] for item in guides], [0, 1, 2, 3, 4])
        self.assertEqual(len(vae.encoded), 5)
        # This helper faithfully encodes the caller-selected decoded frames.
        self.assertTrue(torch.equal(vae.encoded[0], decoded[25:26]))
        self.assertTrue(torch.equal(vae.encoded[1], decoded[26:27]))
        self.assertTrue(torch.equal(vae.encoded[2], decoded[27:28]))
        self.assertTrue(torch.equal(vae.encoded[3], decoded[28:29]))
        self.assertTrue(torch.equal(vae.encoded[4], decoded[29:30]))
        self.assertTrue(all(tuple(item["latent"].shape) == (1, 24, 1, 2, 2) for item in guides))

    def test_h3_context_frames_uses_corrected_tail_when_experiment_enabled(self):
        raw = torch.zeros((2, 2, 2, 3), dtype=torch.float32)
        corrected = torch.ones((2, 2, 2, 3), dtype=torch.float32)
        original = nodes.USE_COLOR_CORRECTED_H3_CONTEXT
        try:
            nodes.USE_COLOR_CORRECTED_H3_CONTEXT = True
            selected, label = nodes._h3_context_frames(raw, corrected)
            self.assertIs(selected, corrected)
            self.assertEqual(label, "color-corrected")
            nodes.USE_COLOR_CORRECTED_H3_CONTEXT = False
            selected, label = nodes._h3_context_frames(raw, corrected)
            self.assertIs(selected, raw)
            self.assertEqual(label, "raw")
        finally:
            nodes.USE_COLOR_CORRECTED_H3_CONTEXT = original

    def test_conditioning_appends_sparse_masked_av_boundary_guides(self):
        prompt = (torch.ones((1, 2, 3)), {})
        sparse = (
            {"resolved_frame_index": 0, "latent": torch.ones((1, 24, 1, 2, 2))},
            {"resolved_frame_index": 10, "latent": torch.full((1, 24, 1, 2, 2), 2.0)},
            {"resolved_frame_index": 21, "latent": torch.full((1, 24, 1, 2, 2), 3.0)},
        )
        conds = nodes._conditioning_for_chunk(
            {"positive": [{"cross_attn": None}]},
            0,
            56,
            prompt,
            video_contexts=sparse,
        )
        keyframes = conds["positive"][0]["minimax_keyframes"]
        self.assertEqual([item["resolved_frame_index"] for item in keyframes], [0, 10, 21])

    def test_masked_audio_assembly_replaces_accumulated_tail_across_parts(self):
        parts = [
            torch.tensor([[[[0.0, 1.0, 2.0]]]]),
            torch.tensor([[[[3.0, 4.0]]]]),
        ]
        replacement = torch.tensor([[[[20.0, 30.0, 40.0, 50.0]]]])
        nodes._replace_stream_tail(parts, replacement)
        self.assertTrue(
            torch.equal(torch.cat(parts, dim=-1), torch.tensor([[[[0.0, 20.0, 30.0, 40.0, 50.0]]]]))
        )

    def test_decoded_frame_before_tail_uses_the_last_frame_that_will_remain(self):
        parts = [
            torch.arange(3, dtype=torch.float32).reshape(3, 1, 1, 1),
            torch.arange(3, 7, dtype=torch.float32).reshape(4, 1, 1, 1),
        ]
        reference = nodes._decoded_frame_before_tail(parts, 3)
        self.assertEqual(reference[:, 0, 0, 0].tolist(), [3.0])
        self.assertIsNone(nodes._decoded_frame_before_tail(parts, 7))

    def test_decoded_tail_replacement_keeps_duration_and_uses_new_chunk_prefix(self):
        parts = [
            torch.arange(3, dtype=torch.float32).reshape(3, 1, 1, 1),
            torch.arange(3, 7, dtype=torch.float32).reshape(4, 1, 1, 1),
        ]
        replacement = torch.tensor([20.0, 30.0, 40.0], dtype=torch.float32).reshape(3, 1, 1, 1)
        nodes._replace_decoded_frame_tail(parts, replacement)
        self.assertEqual(torch.cat(parts, dim=0)[:, 0, 0, 0].tolist(), [0.0, 1.0, 2.0, 3.0, 20.0, 30.0, 40.0])

    def test_masked_av_gemma_context_never_claims_video1_reference(self):
        context = nodes._gemma_conditioning_context(
            True,
            0,
            0,
            22,
            "<Video 1>",
            "<Audio 1>",
            False,
            nodes.VIDEO_CONTINUATION_METHOD_MASKED_AV,
            True,
        )
        self.assertIn("22-frame physical video/audio overlap", context)
        self.assertIn("not a Video/Audio reference", context)
        self.assertNotIn("<Video 1>", context)

    def test_masked_av_planned_prompt_does_not_inject_video_continuation_summary(self):
        prompt = (
            "summary: original task\n\n"
            "detailed_description: [Shot 1] A tiger runs through the jungle.\n\n"
            "overall_soundscape: jungle"
        )
        plan = nodes._chunk_plan(
            nodes._video_steps(73),
            nodes._audio_steps(73),
            56,
            22,
        )
        planned = nodes._planned_chunk_prompts(
            prompt,
            plan,
            plan,
            24.0,
            22,
            False,
            False,
            True,
            1,
            1,
        )
        second_prompt = planned[1][0]
        self.assertIn("summary: original task", second_prompt)
        self.assertNotIn("[video continuation]", second_prompt)
        self.assertNotIn("<Video 1>", second_prompt)
        self.assertNotIn("<Audio 1>", second_prompt)
        self.assertEqual(
            nodes._continuation_controls(0, 0, 56, 22)[:3],
            (0, 0, 22),
        )

    def test_video1_boundary_keyframe_uses_complete_discarded_packing_prefix(self):
        plan = nodes._chunk_plan_without_overlap(
            nodes._video_steps(73),
            nodes._audio_steps(73),
            39,
        )
        previous = torch.arange(12, dtype=torch.float32).reshape(1, 1, 12, 1, 1)
        boundary_latent, boundary_start = nodes._video_continuation_boundary_guide(previous, plan[1], 0, True)
        self.assertEqual(boundary_start, 0)
        self.assertEqual(boundary_latent.shape[2], nodes._video_steps(5))
        self.assertTrue(torch.equal(boundary_latent, previous[:, :, -2:]))
        self.assertNotEqual(boundary_latent.data_ptr(), previous.data_ptr())

        no_boundary, no_boundary_start = nodes._video_continuation_boundary_guide(previous, plan[1], 22, True)
        self.assertIsNone(no_boundary)
        self.assertEqual(no_boundary_start, 0)
        no_boundary, no_boundary_start = nodes._video_continuation_boundary_guide(previous, plan[1], 0, False)
        self.assertIsNone(no_boundary)
        self.assertEqual(no_boundary_start, 0)

        boundary_latent = torch.zeros((1, 24, 2, 2, 2), dtype=torch.float32)
        conds = nodes._conditioning_for_chunk(
            {"positive": [{"minimax_keyframes": []}]},
            34,
            73,
            (torch.zeros((1, 1, 1)), {}),
            video_context=boundary_latent,
            video_context_start=0,
        )
        keyframe = conds["positive"][0]["minimax_keyframes"][0]
        self.assertEqual(keyframe["resolved_frame_index"], 0)
        self.assertIs(keyframe["latent"], boundary_latent)

        audio_boundary = torch.zeros((1, 32, 2, nodes._audio_steps(5)), dtype=torch.float32)
        conds = nodes._conditioning_for_chunk(
            {"positive": [{"minimax_keyframes": []}]},
            34,
            73,
            (torch.zeros((1, 1, 1)), {}),
            audio_context=audio_boundary,
            audio_end_frame=audio_boundary.shape[-1] / nodes.FRAME_RESCALE,
        )
        audio_keyframe = conds["positive"][0]["minimax_keyframes"][0]
        self.assertEqual(nodes._audio_steps(5), 8)
        self.assertEqual(audio_keyframe["resolved_frame_index"], 0)
        self.assertIs(audio_keyframe["audio_latent"], audio_boundary)

    def test_debug_memory_preflight_uses_at_most_three_real_sigma_steps(self):
        sigmas = torch.arange(21, dtype=torch.float32)
        probe, steps = nodes._debug_preflight_sigmas(sigmas)

        self.assertEqual(steps, 3)
        self.assertTrue(torch.equal(probe, sigmas[:4]))

        short_probe, short_steps = nodes._debug_preflight_sigmas(sigmas[:3])
        self.assertEqual(short_steps, 2)
        self.assertTrue(torch.equal(short_probe, sigmas[:3]))

    def test_debug_memory_preflight_payload_matches_continuation_geometry(self):
        video = torch.zeros((1, 24, nodes._video_steps(56), 68, 120))
        audio = torch.zeros((1, 32, nodes._audio_steps(56)))

        payload = nodes._debug_preflight_continuation_payload(
            video,
            audio,
            22,
            "0.30mp (736x416)",
            1920,
            1088,
        )

        self.assertEqual(
            payload["reference_video"].shape,
            (1, 24, nodes._video_steps(22), 416 // 16, 736 // 16),
        )
        self.assertEqual(payload["full_reference_video"].shape, (1, 24, nodes._video_steps(22), 68, 120))
        self.assertEqual(payload["reference_audio"].shape[-1], nodes._audio_steps(22))
        self.assertEqual(payload["boundary_video"].shape[2], nodes._video_steps(5))
        self.assertEqual(len(payload["qwen_items"]), 2)
        self.assertEqual(payload["qwen_items"][1]["data"].shape[0], 2)

        full_payload = nodes._debug_preflight_continuation_payload(
            video,
            audio,
            22,
            "full",
            1920,
            1088,
        )
        self.assertIs(full_payload["full_reference_video"], full_payload["reference_video"])

    def test_debug_memory_preflight_cleanup_forces_model_and_allocator_release(self):
        patcher_a = object()
        patcher_b = object()
        backend = unittest.mock.MagicMock()
        with patch.object(nodes, "_memory_backend", return_value=backend), \
                patch.object(nodes.comfy.model_management, "unload_model_and_clones") as unload, \
                patch.object(nodes.comfy.model_management, "soft_empty_cache") as empty, \
                patch.object(nodes.gc, "collect") as collect:
            nodes._release_debug_preflight(torch.device("cuda:0"), patcher_a, None, patcher_b)

        self.assertEqual(unload.call_args_list, [unittest.mock.call(patcher_a), unittest.mock.call(patcher_b)])
        empty.assert_called_once_with(force=True)
        backend.synchronize.assert_called_once_with(torch.device("cuda:0"))
        backend.empty_cache.assert_called_once_with()
        self.assertEqual(collect.call_count, 2)

    def test_color_diagnostics_measure_chunk_tone_and_adjacent_boundary_shift(self):
        first_frames = torch.empty((4, 18, 32, 3), dtype=torch.float32)
        first_frames[..., 0] = 0.2
        first_frames[..., 1] = 0.4
        first_frames[..., 2] = 0.6
        second_frames = first_frames + 0.1

        first = nodes._video_color_diagnostics(first_frames)
        second = nodes._video_color_diagnostics(second_frames)
        boundary = nodes._boundary_color_diagnostics(first, second)

        self.assertEqual(first["frame_count"], 4)
        self.assertEqual(first["sampled_frame_count"], 4)
        for actual, expected in zip(first["rgb_mean"], (0.2, 0.4, 0.6)):
            self.assertAlmostEqual(actual, expected, places=5)
        self.assertAlmostEqual(first["luma_std"], 0.0, places=6)
        self.assertGreater(second["luma_mean"], first["luma_mean"])
        self.assertAlmostEqual(boundary["luma_mean_delta"], 0.1, places=5)
        self.assertEqual(len(first["luma_histogram"]), 32)
        self.assertIn("Chunk 1", nodes._format_color_diagnostics(1, first))
        self.assertIn("Chunk 1->2", nodes._format_boundary_color_diagnostics(1, 2, boundary))

    def test_fixed_output_color_correction_preserves_raw_prefix_and_matches_boundary_statistics(self):
        torch.manual_seed(7)
        base = torch.rand((1, 18, 32, 3), dtype=torch.float32) * 0.65 + 0.08
        reference = base.expand(5, -1, -1, -1).clone()
        darker = nodes._linear_rgb_to_srgb(nodes._srgb_to_linear_rgb(reference) * 0.8)
        protected_prefix = reference.clone()
        physical_chunk = torch.cat((protected_prefix, darker), dim=0)

        corrected, transform, corrected_frames = nodes._correct_decoded_chunk_color(
            reference,
            physical_chunk,
            5,
            5,
        )

        self.assertEqual(corrected_frames, 5)
        self.assertIsNotNone(transform)
        self.assertTrue(torch.equal(corrected[:5], protected_prefix))
        raw_stats = nodes._display_color_statistics(darker[:1])
        corrected_stats = nodes._display_color_statistics(corrected[5:6])
        reference_stats = nodes._display_color_statistics(reference[:1])
        self.assertLess(
            abs(float(corrected_stats["luma_median"] - reference_stats["luma_median"])),
            abs(float(raw_stats["luma_median"] - reference_stats["luma_median"])),
        )

    def test_float_color_path_preserves_negative_and_hdr_decoded_pixels(self):
        frames = torch.tensor([[[[-0.10, -0.10, -0.10], [1.20, 1.20, 1.20]]]], dtype=torch.float32)
        linear = nodes._srgb_to_linear_rgb(frames)
        restored = nodes._linear_rgb_to_srgb(linear)
        self.assertTrue(torch.allclose(restored, frames, atol=1e-5, rtol=1e-5))

        corrected = nodes._apply_display_tone_curve(
            frames,
            [-0.20, 0.00, 0.50, 1.00, 1.20],
            [-0.20, 0.00, 0.50, 1.00, 1.20],
        )
        self.assertTrue(torch.allclose(corrected, frames, atol=1e-5, rtol=1e-5))

    def test_inverse_gamma_compute_transfer_round_trips_rgb_and_preserves_alpha(self):
        frames = torch.tensor([[[[0.25, 0.50, 0.75, 0.30]]]], dtype=torch.float32)
        linear = nodes._convert_image_transfer(frames, nodes._srgb_to_inverse_gamma_compute_rgb)
        restored = nodes._convert_image_transfer(linear, nodes._inverse_gamma_compute_to_srgb)

        self.assertTrue(torch.allclose(restored, frames, atol=1e-5, rtol=1e-5))
        self.assertAlmostEqual(float(linear[..., 3].item()), 0.30, places=6)

    def test_linear_ref2va_images_are_reencoded_from_original_pixels(self):
        images = torch.full((1, 32, 48, 3), 0.5, dtype=torch.float32)
        original_latent = torch.zeros((1, 24, 1, 2, 3), dtype=torch.float32)
        vae = Mock()
        vae.encode.return_value = torch.ones_like(original_latent)

        original_ref = {"kind": "image", "latent_h": 2, "latent_w": 3, "latent": original_latent}
        refs = nodes._linear_ref2va_image_refs([original_ref], images, vae)

        self.assertTrue(torch.equal(refs[0]["latent"], torch.ones_like(original_latent)))
        self.assertIsNot(refs[0], original_ref)
        encoded_image = vae.encode.call_args.args[0]
        self.assertEqual(tuple(encoded_image.shape[1:3]), (32, 48))
        self.assertAlmostEqual(float(encoded_image[..., :3].mean()), float(nodes._srgb_to_inverse_gamma_compute_rgb(images).mean()), places=2)

    def test_sampler_h3_decode_restores_finalizer_without_clipping_float_pixels(self):
        class FakeStage:
            pixel_mean = torch.zeros((1, 3, 1, 1, 1))
            pixel_std = torch.ones((1, 3, 1, 1, 1))

            @staticmethod
            def _finalize_pixels(part):
                return part.clamp(0, 1)

        class FakeVAE:
            def __init__(self):
                self.first_stage_model = FakeStage()

            def decode(self, _latent):
                part = torch.tensor([[[[[-1.0]]], [[[2.0]]], [[[0.5]]]]])
                return self.first_stage_model._finalize_pixels(part).movedim(1, -1)

        vae = FakeVAE()
        original = vae.first_stage_model._finalize_pixels
        decoded = nodes._decode_video_frames(vae, torch.empty(0))
        self.assertEqual(tuple(decoded.shape), (1, 1, 1, 3))
        self.assertEqual(decoded[0, 0, 0, 0].item(), -1.0)
        self.assertEqual(decoded[0, 0, 0, 1].item(), 2.0)
        self.assertIs(vae.first_stage_model._finalize_pixels, original)

    def test_final_stable_light_shot_grade_uses_first_chunk_without_touching_it(self):
        images = torch.full((4, 4, 4, 3), 0.6, dtype=torch.float32)
        images[2:] = 0.4
        timing_plan = SimpleNamespace(shots=(SimpleNamespace(source_shot=1, light_change=False),))
        corrected, reports = nodes._final_shot_color_correction(
            images,
            [(0, 0, 4, "stable lighting")],
            timing_plan,
            [{"start": 0, "end": 1}, {"start": 2, "end": 3}],
        )
        self.assertTrue(torch.equal(corrected[:2], images[:2]))
        self.assertGreater(float(corrected[2:].mean()), float(images[2:].mean()))
        self.assertIn("applied", reports[0][1])

    def test_final_all_chunks_grade_uses_mkl_without_gemma_preproduction(self):
        images = torch.full((4, 4, 4, 3), 0.6, dtype=torch.float32)
        images[2:] = 0.4
        corrected, reports = nodes._final_shot_color_correction(
            images,
            [(0, 0, 4, "stable lighting")],
            None,
            [{"start": 0, "end": 1}, {"start": 2, "end": 3}],
        )
        self.assertTrue(torch.equal(corrected[:2], images[:2]))
        self.assertGreater(float(corrected[2:].mean()), float(images[2:].mean()))
        self.assertIn("applied", reports[0][1])

    def test_ready_entire_shot_grade_uses_the_first_frame_and_grades_chunk_one(self):
        frames = torch.full((3, 4, 4, 3), 0.6, dtype=torch.float32)
        frames[1:] = 0.4
        corrected = nodes._correct_ready_entire_shot_frames(
            frames, 0, [(0, 0, 3, "stable lighting")], None, {},
        )

        self.assertTrue(torch.equal(corrected[:1], frames[:1]))
        self.assertGreater(float(corrected[1:].mean()), float(frames[1:].mean()))

    def test_final_shot_grade_skips_prompted_lighting_change(self):
        images = torch.full((4, 2, 2, 3), 0.4, dtype=torch.float32)
        images[2:] = 0.7
        timing_plan = SimpleNamespace(shots=(SimpleNamespace(source_shot=1, light_change=True),))
        corrected, reports = nodes._final_shot_color_correction(
            images,
            [(0, 0, 4, "sunrise brightens")],
            timing_plan,
            [{"start": 0, "end": 1}, {"start": 2, "end": 3}],
        )
        self.assertTrue(torch.equal(corrected, images))
        self.assertIn("permits lighting change", reports[0][1])

    def test_fixed_output_color_correction_does_not_introduce_a_temporal_gain_curve(self):
        torch.manual_seed(9)
        base = torch.rand((1, 18, 32, 3), dtype=torch.float32) * 0.45 + 0.10
        previous = base.expand(5, -1, -1, -1).clone()
        retained = torch.cat([
            nodes._linear_rgb_to_srgb(nodes._srgb_to_linear_rgb(base) * (1.0 - index * 0.05))
            for index in range(5)
        ], dim=0)
        physical_chunk = torch.cat((previous, retained), dim=0)

        corrected, transform, corrected_frames = nodes._correct_decoded_chunk_color(
            previous,
            physical_chunk,
            5,
            5,
        )

        self.assertEqual(corrected_frames, 5)
        self.assertIsNotNone(transform)
        self.assertTrue(torch.equal(corrected[:5], previous))
        from color_matcher import ColorMatcher
        expected = torch.stack([
            torch.from_numpy(ColorMatcher().transfer(src=frame.numpy(), ref=previous[-1].numpy(), method="mkl"))
            for frame in retained
        ]).to(torch.float32).clamp_(0, 1)
        self.assertEqual(transform["method"], "mkl")
        self.assertTrue(torch.allclose(corrected[5:], expected, atol=2e-5, rtol=2e-5))

    def test_adaptive_overlap_color_correction_is_identity_without_overlap(self):
        frames = torch.full((3, 4, 4, 3), 0.25, dtype=torch.float32)
        corrected, transform, corrected_frames = nodes._correct_decoded_chunk_color(None, frames, 0)
        self.assertIs(corrected, frames)
        self.assertIsNone(transform)
        self.assertEqual(corrected_frames, 0)

    def test_decoded_frame_tail_spans_parts_without_joining_the_full_render(self):
        parts = [
            torch.arange(4, dtype=torch.float32).reshape(4, 1, 1, 1),
            torch.arange(4, 7, dtype=torch.float32).reshape(3, 1, 1, 1),
        ]
        tail = nodes._decoded_frame_tail(parts, 5)
        self.assertEqual(tail[:, 0, 0, 0].tolist(), [2.0, 3.0, 4.0, 5.0, 6.0])

    def test_same_shot_color_correction_stops_at_next_cut_and_skips_cut_boundaries(self):
        shots = [
            (0, 0, 100, "first"),
            (1, 100, 200, "second"),
        ]
        self.assertEqual(nodes._same_shot_correction_frames(shots, 50, 150), 50)
        self.assertEqual(nodes._same_shot_correction_frames(shots, 100, 150), 0)
        self.assertEqual(nodes._same_shot_correction_frames([], 50, 150), 100)

    def test_debug_redraw_leaves_sampling_steps_after_chunk_bar(self):
        refreshed = []

        class FakeBar:
            disable = False

            def __init__(self, unit):
                self.unit = unit

            def refresh(self):
                refreshed.append(self.unit)

        class FakeTqdm:
            _instances = (FakeBar("steps"), FakeBar("chunk"))

        with patch.object(nodes, "tqdm", FakeTqdm), patch.object(nodes, "_cli_tqdm", FakeTqdm):
            nodes._refresh_console_progress()

        self.assertEqual(refreshed, ["chunk", "steps"])

    def test_peak_time_interpolates_time_closer_to_peak_than_average(self):
        gib = 1024 ** 3
        with patch.object(nodes, "_memory_backend", return_value=None):
            timing = nodes._SamplerTiming(torch.device("cpu"))

        timing._snapshot_count = 4
        timing._snapshot_sum = 4 * 8 * gib
        timing.max_device_used = 14 * gib
        timing.device_total = 16 * gib
        timing._physical_samples = [
            (0.0, 8 * gib),
            (10.0, 14 * gib),
            (20.0, 14 * gib),
            (30.0, 8 * gib),
        ]

        physical = timing._physical_summary()

        self.assertEqual(physical["threshold"], 11 * gib)
        self.assertAlmostEqual(physical["peak_time"], 20.0)

    def test_sampler_timing_has_final_output_shot_color_bucket(self):
        with patch.object(nodes, "_memory_backend", return_value=None):
            timing = nodes._SamplerTiming(torch.device("cpu"))

        self.assertEqual(timing.seconds["output_shot_color"], 0.0)
        self.assertEqual(timing.calls["output_shot_color"], 0)

    def test_non_debug_monitor_still_collects_report_samples(self):
        class FakeTiming:
            def __init__(self):
                self.observations = []

            def observe_memory(self, **kwargs):
                self.observations.append(kwargs)

        timing = FakeTiming()
        monitor = nodes._VRAMMonitor(timing, torch.device("cpu"), [], 1, debug=False)
        with patch.object(nodes, "_vram_report") as detailed_report:
            monitor.report("sampling", sample_group="dit")

        self.assertEqual(timing.observations, [{"sample_group": "dit", "chunk_index": 0}])
        detailed_report.assert_not_called()

    def test_always_on_report_puts_peak_time_directly_after_peak(self):
        gib = 1024 ** 3
        with patch.object(nodes, "_memory_backend", return_value=None):
            timing = nodes._SamplerTiming(torch.device("cpu"))
        timing.started -= 30.0
        timing._snapshot_count = 4
        timing._snapshot_sum = 4 * 8 * gib
        timing._dit_snapshot_count = 2
        timing._dit_snapshot_sum = 2 * 10 * gib
        timing._later_dit_snapshot_count = 1
        timing._later_dit_snapshot_sum = 10 * gib
        timing.max_device_used = 14 * gib
        timing.device_total = 16 * gib
        timing._physical_samples = [
            (0.0, 8 * gib),
            (10.0, 14 * gib),
            (20.0, 14 * gib),
            (30.0, 8 * gib),
        ]
        timing.chunk_seconds = {0: 15.0, 1: 15.0}
        timing.seconds["h3_sampling"] = 20.0
        timing.calls["h3_sampling"] = 2
        run = {
            "chunk_frames": 39,
            "context_keyframes": 5,
            "guide_overlap": 0,
            "video_continuation": 22,
            "width": 864,
            "height": 480,
            "sampling_steps": 20,
            "rendered_frames": 73,
            "full_frames": 73,
            "full_chunks": 2,
        }
        first_color = nodes._video_color_diagnostics(torch.full((2, 8, 8, 3), 0.25))
        second_color = nodes._video_color_diagnostics(torch.full((2, 8, 8, 3), 0.35))
        second_color["boundary_from_previous"] = nodes._boundary_color_diagnostics(
            first_color,
            second_color,
        )
        run["color_diagnostics"] = {0: first_color, 1: second_color}

        with patch.object(nodes.logging, "info") as log_info:
            timing.report("complete", 2, run)

        report = log_info.call_args.args[0]
        self.assertIn("HR Endless Sampler run report:", report)
        self.assertIn("Baseline from this run:", report)
        self.assertIn("VRAM baseline:", report)
        self.assertIn("  Peak Time: 20.00s (VRAM closer to Peak than Average; above 11.00 GiB)", report)
        self.assertIn("Time baseline:", report)
        self.assertIn("Breakdown:", report)
        self.assertIn("Decoded color/contrast baseline:", report)
        self.assertIn("Chunk 1 -> Chunk 2 whole-chunk drift:", report)
        peak_line = report.index("  Peak:")
        peak_time_line = report.index("  Peak Time:")
        torch_line = report.index("  PyTorch VRAM high-water:")
        self.assertLess(peak_line, peak_time_line)
        self.assertLess(peak_time_line, torch_line)


    def test_a_second_retry_moves_the_seam_one_phrase_deeper(self):
        """Stage two puts the last two phrases together, stage one the last phrase alone."""
        prompt = "<Subject 1> (S1) says: <d>[English] One two. Three four. Five six.</d>"
        # The last phrase failed: stage 1 leaves it alone, stage 2 puts it with "Three four.".
        last = {"text": "One two. Three four."}
        self.assertIn("<d>[English] One two. Three four.</d> <d>[English] Five six.</d>", nodes._dialogue_retry_prompt(prompt, last, 1))
        self.assertIn("<d>[English] One two.</d> <d>[English] Three four. Five six.</d>", nodes._dialogue_retry_prompt(prompt, last, 2))
        # A garbled middle phrase: the same two stages, the same seam.
        middle = {"text": "One two. Three... five six."}
        self.assertIn("<d>[English] One two. Three four.</d> <d>[English] Five six.</d>", nodes._dialogue_retry_prompt(prompt, middle, 1))
        self.assertIn("<d>[English] One two.</d> <d>[English] Three four. Five six.</d>", nodes._dialogue_retry_prompt(prompt, middle, 2))
        # The first phrase failed: stage 1 isolates it, stage 2 keeps its neighbour with it.
        first = {"text": "Two. Three four. Five six."}
        self.assertIn("<d>[English] One two.</d> <d>[English] Three four. Five six.</d>", nodes._dialogue_retry_prompt(prompt, first, 1))
        self.assertIn("<d>[English] One two. Three four.</d> <d>[English] Five six.</d>", nodes._dialogue_retry_prompt(prompt, first, 2))
        # Whatever the stage, a group never becomes more than two groups and no word moves.
        for stage in (1, 2, 3):
            for transcript in (last, middle, first, {"text": "Something else."}):
                retry = nodes._dialogue_retry_prompt(prompt, transcript, stage)
                self.assertLessEqual(retry.count("<d>"), 2)
                self.assertEqual(nodes._preview_subtitle(retry), nodes._preview_subtitle(prompt))

    def test_every_retry_regroups_the_prompt_the_owner_wrote(self):
        """The attempt bookkeeping names the owner's text, not a previous retry's output."""
        range_item = {"h3_prompt": "owner prompt", "audio_teacher_prompt": "owner prompt"}
        self.assertEqual(nodes._audio_teacher_retries_used(range_item), 0)
        self.assertEqual(nodes._audio_teacher_original_prompt(range_item), "owner prompt")
        # The rejected take is recorded first, then one entry per retry.
        nodes._remember_audio_teacher_attempt(range_item, "retry one", "heard one")
        self.assertEqual(nodes._audio_teacher_retries_used(range_item), 1)
        self.assertEqual(nodes._audio_teacher_original_prompt(range_item), "owner prompt")
        nodes._remember_audio_teacher_attempt(range_item, "retry two", "heard two")
        self.assertEqual(nodes._audio_teacher_retries_used(range_item), 2)
        self.assertEqual(nodes._audio_teacher_original_prompt(range_item), "owner prompt")


    def test_the_attention_backend_widget_is_appended_and_kept_in_step(self):
        """New widgets go at the end of the pile; the UI groups them, the code must agree."""
        source = (PLUGIN_ROOT / "nodes.py").read_text(encoding="utf-8")
        backend = source.index('io.Combo.Input("attention_backend"')
        self.assertGreater(backend, source.index('io.Int.Input("debug_start_chunk"'))
        self.assertLess(backend, source.index('outputs=['))
        self.assertIn('options=list(ATTENTION_BACKEND_OPTIONS), default=ATTENTION_BACKEND_OPTIONS[0]', source)
        self.assertIn('logging.info("%s.", attention_backend_report())', source)
        self.assertIn("set_attention_backend(attention_backend)", source)
        self.assertIn('attention_backend="auto",', source)
        # The menu and the module that resolves it must name the same backends.
        taomate = importlib.import_module(PLUGIN_ROOT.name + ".python.taomate")
        labels = tuple(nodes.ATTENTION_BACKEND_OPTIONS)
        self.assertEqual(labels[0], "auto")
        self.assertEqual(labels[1:], tuple(taomate.TAOMATE_ATTENTION_BACKENDS))
        self.assertEqual(len(set(labels)), len(labels))


    def test_a_teacher_audio_prompt_gains_the_sources_sound_sections(self):
        """The audio render needs the soundscape, the music and the non-diegetic audio."""
        source = (
            "subject_definitions:\n<Subject 1> is the character.\n\n"
            "summary: something\n\n"
            "overall_soundscape: Clear dry English speech in a quiet room.\n\n"
            "non_diegetic_music: N/A\n\n"
            "non_diegetic_audio: N/A\n"
        )
        stale = (
            "subject_definitions:\n<Subject 1> is the character.\n\n"
            "detailed_description: [Shot 1] She talks.\n"
            "<Subject 1> (S1) says: <d>[English] Hello.</d>\n\n"
            "overall_soundscape: florest sounds\n\n"
            "non_diegetic_music: N/A"
        )
        fixed = nodes._preserve_audio_prompt_sections(stale, source, "Chunk 1")
        # The stale copy is replaced by the source's own text, verbatim...
        self.assertIn("overall_soundscape: Clear dry English speech in a quiet room.", fixed)
        self.assertNotIn("florest sounds", fixed)
        # ...the section the prompt never had is appended in canonical order...
        self.assertIn("non_diegetic_music: N/A\n\nnon_diegetic_audio: N/A", fixed)
        # ...and nothing else moves: the dialogue and the description stay byte-identical.
        self.assertIn("<Subject 1> (S1) says: <d>[English] Hello.</d>", fixed)
        self.assertIn("detailed_description: [Shot 1] She talks.", fixed)
        self.assertEqual(fixed.index("overall_soundscape"), stale.index("overall_soundscape"))
        # A prompt that already carries the source's sections is returned unchanged, so a
        # render whose audio prompt is whole behaves exactly as it did before.
        self.assertEqual(nodes._preserve_audio_prompt_sections(source, source), source)
        self.assertEqual(nodes._preserve_audio_prompt_sections(fixed, source), fixed)
        # A source prompt with no sound sections leaves the prompt alone, and an empty
        # prompt is returned as it came.
        self.assertEqual(nodes._preserve_audio_prompt_sections(stale, "summary: nothing"), stale)
        self.assertEqual(nodes._preserve_audio_prompt_sections("", source), "")
        # Both teacher-audio paths ask for the sections, and the video prompt is untouched.
        text = (PLUGIN_ROOT / "nodes.py").read_text(encoding="utf-8")
        self.assertEqual(text.count("_preserve_audio_prompt_sections(chunk_audio_prompt, prompt, _chunk_span(index + 1, index + 1))"), 1)
        self.assertEqual(text.count("_preserve_audio_prompt_sections(teacher_prompt, prompt, _chunk_span(audio_index + 1, audio_index + 1))"), 1)
        self.assertNotIn("_preserve_audio_prompt_sections(chunk_prompt", text)
        self.assertEqual(nodes.AUDIO_PROMPT_SECTIONS, ("overall_soundscape", "non_diegetic_music", "non_diegetic_audio"))


    def test_chunk_type_offers_shot_sized_chunks_and_feeds_the_plan(self):
        """The shot-sized mode is a schema choice, and the plan receives the prompt's shots."""
        source = (PLUGIN_ROOT / "nodes.py").read_text(encoding="utf-8")
        self.assertEqual(nodes.CHUNK_TYPE_MODES, ("chunk_frames", "shot size"))
        self.assertIn('io.Combo.Input("chunk_type", options=list(CHUNK_TYPE_MODES), default=CHUNK_TYPE_MODES[0]', source)
        self.assertIn('chunk_type="chunk_frames",', source)
        # The plan is asked for the shots, and only when the mode asks for them.
        self.assertIn("if chunk_type == CHUNK_TYPE_SHOT_SIZE:", source)
        # The layout lives in one shared planner now, which is what keeps the baker honest.
        self.assertIn("plan = TaoMateStreaming.request_plan(video_t, audio_t, chunk_frames, video_continuation, shot_frames)", source)
        self.assertEqual(source.count("def _chunk_prompt_layout("), 1)
        self.assertEqual(source.count("layout = _chunk_prompt_layout("), 1)
        self.assertIn("shot_frames = [(start, end) for _number, start, end, _body in _parse_prompt_shots(prompt, source_frames, fps)[1]]", source)
        # A short shot is the owner's problem under TaoMate, but masked packing copies the overlap
        # inside the chunk, so that combination is refused with the chunks named and their lengths.
        self.assertIn("if short_chunks and use_masked_av_mode:", source)
        self.assertIn("smaller than video_continuation", source)
        self.assertIn('", ".join("%d (%d frames)" % item for item in short_chunks)', source)


    def test_no_diagnostic_hands_text_to_a_numeric_conversion(self):
        """A malformed diagnostic raises inside the logger and kills the render.

        `logging.warning("Chunk%s %d frame(s)", "s", "s 4, 6")` has two conversions for two
        arguments and still raises, because %d is handed text — that is the crash a short
        shot-mode chunk produced. Every format string in the plugin is checked for a numeric
        conversion whose argument is visibly text.
        """
        problems = []
        for path in sorted([PLUGIN_ROOT / "nodes.py", PLUGIN_ROOT / "preview.py"] + sorted((PLUGIN_ROOT / "python").glob("*.py"))):
            problems.extend(_format_string_problems(path))
        self.assertEqual(problems, [], "\n".join(problems))


    def test_shot_mode_chunks_carry_one_unstamped_shot_and_nothing_else(self):
        """A shot-mode chunk is its own shot: one marker, no timestamp, no sampler prose."""
        prompt = (
            "summary: A test render.\n"
            "integrated_multimodal_description: Style first.\n"
            "subject_definitions:\n<Subject 1> is the runner.\n"
            "detailed_description: [Shot 1] She runs down the lane.\n"
            "[Shot 2] At 00:01.667, The camera cuts to her face.\n"
            "[Shot 3] At 00:03.333, She stops.\n"
            "overall_soundscape: Wind and cicadas.\n"
            "non_diegetic_music: N/A\n"
        )
        markers, shots, _end = nodes._parse_prompt_shots(prompt, 120, 24.0)
        self.assertEqual([shot[1] for shot in shots], [0, 40, 80])
        chunk = nodes._shot_size_chunk_prompt(prompt, shots, 40, 80)
        # The source's own number stays, and no timestamp is invented for it.
        self.assertIn("[Shot 2]", chunk)
        self.assertNotRegex(chunk, r"\[\s*Shot\s+\d+\s*\]\s*At\b")
        self.assertNotIn("At 00:", chunk)
        # One shot only, and the global sections stand as the owner wrote them.
        self.assertNotIn("[Shot 1]", chunk)
        self.assertNotIn("[Shot 3]", chunk)
        self.assertIn("The camera cuts to her face.", chunk)
        self.assertIn("summary: A test render.", chunk)
        self.assertIn("overall_soundscape: Wind and cicadas.", chunk)
        # The plan's seam is the shot start snapped to H3's token grid, so the chunk's first
        # content frame can sit a frame or two before the frame the prompt names.
        snapped = nodes._shot_size_chunk_prompt(prompt, shots, 38, 82)
        self.assertIn("[Shot 2]", snapped)
        self.assertNotIn("[Shot 1]", snapped)

        # The real seam: a shot chunk carries the five-frame halo of the previous chunk, so its
        # window reaches past the next shot's start. The plain planner then stamps that next shot
        # into the chunk and names the continuation reference, which is what shot mode keeps out.
        plan = [
            {"frame_start": 0, "frame_end": 40, "output_trim_frames": 0},
            {"frame_start": 35, "frame_end": 82, "output_trim_frames": 5},
            {"frame_start": 75, "frame_end": 120, "output_trim_frames": 5},
        ]
        plain = nodes._planned_chunk_prompts(prompt, plan, plan, 24.0, 0, 39, True, False, 1, 1, legacy=True)
        self.assertEqual(plain[1][0].count("[Shot"), 2, "the plain planner puts the next shot in the chunk")
        self.assertIn("At 00:", plain[1][0])
        self.assertIn("Preserve the supplied opening frames", plain[1][0])
        self.assertIn("Continue the established shot without additional dialogue", plain[2][0])

        planned = nodes._planned_chunk_prompts(prompt, plan, plan, 24.0, 0, 39, True, False, 1, 1, legacy=True, shot_size=True)
        banned = (
            "Preserve the supplied opening frames",
            "Continue directly from",
            "The camera stays fixed",
            "Continue the established shot without additional dialogue",
            "continuation source",
            "<Audio 1>",
        )
        expected = ("[Shot 1] She runs down the lane.", "[Shot 2] The camera cuts to her face.", "[Shot 3] She stops.")
        for index, (chunk_prompt, _debug_prompt) in enumerate(planned):
            flattened = " ".join(chunk_prompt.split())
            self.assertEqual(chunk_prompt.count("[Shot"), 1, "chunk %d must hold exactly one shot" % (index + 1))
            self.assertNotIn("At 00:", chunk_prompt, "chunk %d must not be stamped" % (index + 1))
            self.assertIn(expected[index], flattened, "chunk %d must be its own shot's prose" % (index + 1))
            for sentence in banned:
                self.assertNotIn(sentence, chunk_prompt, "chunk %d must not carry %r" % (index + 1, sentence))


    def test_a_take_without_dialogue_is_not_transcribed(self):
        """Whisper is paid for only where the prompt asks for words."""
        class _RecordingTranscriber:
            def __init__(self):
                self.calls = 0

            def transcribe(self, _waveform, _sample_rate):
                self.calls += 1
                return {"text": "noise", "words": ({"word": "noise", "probability": 0.9},), "language": "en"}

        silent = "detailed_description: [Shot 4] Heman dismounts."
        spoken = 'detailed_description: [Shot 3] Tila (S2) says: <d>[English]He-man!</d>'
        self.assertFalse(nodes._prompt_asks_for_speech(silent))
        self.assertTrue(nodes._prompt_asks_for_speech(spoken))
        recorder = _RecordingTranscriber()
        recognized = nodes._transcribe_teacher_take(recorder, silent, None, 16000)
        self.assertEqual(recorder.calls, 0)
        self.assertEqual(recognized["text"], "")
        self.assertEqual(tuple(recognized["words"]), ())
        # The placeholder is a take that matches the no-dialogue prompt, so a chunk with no words
        # is never re-sampled for wording it was never asked to speak.
        self.assertTrue(nodes._teacher_take_matches_dialogue(nodes._preview_subtitle(silent), recognized["text"]))
        self.assertIsNone(nodes._silent_subchunk_prompts({"frame_start": 0, "frame_end": 39}, recognized, silent))
        spoken_take = nodes._transcribe_teacher_take(recorder, spoken, None, 16000)
        self.assertEqual(recorder.calls, 1)
        self.assertEqual(spoken_take["text"], "noise")

    def test_prompt_pre_production_disabled_passes_raw_prompt_verbatim_across_chunks_and_stages(self):
        """Disabling prompt-pre-production leaves the raw source prompt untouched across every chunk, audio pass, and sub-chunk."""
        raw_prompt = "subject_definitions:\n<Subject 1> is Alice.\n\nsummary: Opening summary.\n\nretention_analysis:\nKeep Alice.\n\ndetailed_description: [Shot 1] Alice enters. <Subject 1> (S1) says: <d>[English] First line.</d> [Shot 2] At 00:02.000, Alice turns. <Subject 1> (S1) says: <d>[English] Second line.</d>\n\noverall_soundscape: Soft wind."
        # Disabled mode must not slice shots, rewrite summary, or inject continuation instructions.
        disabled_layout = nodes._chunk_prompt_layout(32, nodes._audio_steps(107), 24, 56, 22, nodes.VIDEO_CONTINUATION_METHOD_TAOMATE, "chunk_frames", raw_prompt, (), prompt_pre_production=False)
        self.assertGreater(len(disabled_layout["active_plan"]), 1)
        self.assertEqual([item[0] for item in disabled_layout["planned_prompts"]], [raw_prompt for _chunk in disabled_layout["active_plan"]])
        bundle = disabled_layout["bundle"]
        for chunk_index, chunk in enumerate(disabled_layout["active_plan"], start=1):
            self.assertEqual(bundle.video(chunk_index), raw_prompt.strip())
            self.assertEqual(bundle.audio(chunk_index), raw_prompt.strip())
            self.assertEqual(bundle.subchunks(chunk_index), [raw_prompt.strip() for _phase in (chunk.get("phases") or (chunk,))])
        # Enabled mode preserves existing chunk slicing and continuation summary rewriting.
        enabled_layout = nodes._chunk_prompt_layout(22, nodes._audio_steps(73), 24, 39, 5, nodes.VIDEO_CONTINUATION_METHOD_MASKED_AV, "chunk_frames", raw_prompt, (), prompt_pre_production=True)
        self.assertNotEqual(enabled_layout["bundle"].video(2), raw_prompt.strip())

    def test_prompt_pre_production_disabled_bypasses_connected_provider_and_taomate_prompt_edits(self):
        """When prompt-pre-production is False (default), connected pre_production is ignored and TaoMate prompt-mangling hooks stay off."""
        source = (PLUGIN_ROOT / "nodes.py").read_text(encoding="utf-8")
        # Confirm the execute path reads the hyphenated switch defaulting to False and bypasses pre_production when disabled.
        self.assertIn('prompt_pre_production = bool(_deprecated_inputs.get("prompt-pre-production", False))', source)
        self.assertIn("if not prompt_pre_production:", source)
        self.assertIn("on_audio_candidate=retry_audio_first_candidate if prompt_pre_production and TOGGLE_TAOMATE_DIVERGENCY_AUDIO_TRANSCRIPT_RETRY and audio_vae is not None else None", source)
        self.assertIn("on_audio_candidate=retry_chunk_teacher_audio if prompt_pre_production and audio_teacher_enabled and TOGGLE_TAOMATE_DIVERGENCY_AUDIO_TRANSCRIPT_RETRY and audio_vae is not None and not audio_first_enabled else None", source)
        self.assertIn("silent_prompts = _silent_subchunk_prompts(chunk, transcript, chunk_prompt) if prompt_pre_production else {}", source)
        self.assertIn("silent_prompts = _silent_subchunk_prompts(chunk, recognized, chunk_prompt) if prompt_pre_production else {}", source)

    def test_reusable_positive_conditioning_preserves_video_ref2va_without_qwen(self):
        """Reusing pre-encoded positive conditioning preserves video Ref2VA refs and skips Qwen when prompt and refs are unchanged."""
        cross_attn = torch.ones((1, 4, 8))
        token_tags = torch.tensor([[1, 2, 3, 4]])
        video_ref = {"kind": "video", "latent": torch.zeros((1, 24, 2, 2, 2))}
        positive = [{"cross_attn": cross_attn, "minimax_token_tags": token_tags, "minimax_refs": [video_ref]}]
        reused = nodes._reusable_positive_conditioning(positive, "A sunlit room.", "A sunlit room.", ())
        self.assertIsNotNone(reused)
        self.assertIs(reused[0], cross_attn)
        self.assertIs(reused[1]["minimax_token_tags"], token_tags)
        # Applying reused conditioning to a chunk keeps the original video Ref2VA reference intact.
        conds = nodes._conditioning_for_chunk({"positive": [positive[0].copy()]}, 0, 56, reused)
        self.assertIs(conds["positive"][0]["cross_attn"], cross_attn)
        self.assertIs(conds["positive"][0]["minimax_token_tags"], token_tags)
        self.assertEqual(conds["positive"][0]["minimax_refs"], [video_ref])
        # Appending a Video1 reference or changing the chunk prompt requires fresh Qwen encoding.
        self.assertIsNone(nodes._reusable_positive_conditioning(positive, "A sunlit room.", "A sunlit room.", ({"type": "video"},)))
        self.assertIsNone(nodes._reusable_positive_conditioning(positive, "A sunlit room.", "A different prompt.", ()))

    def test_taomate_audio_teacher_disabled_skips_teacher_and_runs_normal_joint_sigmas(self):
        """Disabling taomate_audio_teacher skips Base10AudioTeacher so TaoMate accepts partial-denoise sigmas."""
        taomate_module = importlib.import_module("ComfyUI-HR-Endless-Sampler.python.taomate")
        streaming = taomate_module.TaoMateStreaming(audio_teacher=False)
        self.assertFalse(streaming.enable_audio_teacher)
        self.assertIsNone(streaming.audio_teacher)
        # Verify sample() passes the raw model and partial-denoise sigmas directly without invoking TeacherGuidedModel.
        captured = {}
        fake_video_shape = (1, 24, 1, 2, 2)
        streaming.video_shape = fake_video_shape
        streaming.renormalize = lambda packed: packed

        def fake_solver(model, x, sigmas, extra_args=None, callback=None, disable=None, **opts):
            captured["model"] = model
            captured["sigmas"] = sigmas.tolist()
            return x

        def fake_model(x, timestep, **kwargs):
            captured["clean_timestep"] = timestep.tolist()
            return x

        partial_sigmas = torch.tensor([0.909375, 0.85714, 0.66667, 0.0], dtype=torch.float32)
        packed = torch.zeros((1, 24 * 1 * 2 * 2 + 32 * 4), dtype=torch.float32)
        out = streaming.sample(fake_model, packed, partial_sigmas, sampler_function=fake_solver)
        self.assertIs(captured["model"], fake_model)
        self.assertEqual([round(v, 5) for v in captured["sigmas"]], [0.90938, 0.85714, 0.66667, 0.0])
        self.assertEqual(captured["clean_timestep"], [0.0])
        self.assertEqual(tuple(out.shape), tuple(packed.shape))
        # Verify nodes.py wires taomate_audio_teacher cleanly into TaoMateStreaming and guards fp32 override.
        source = (PLUGIN_ROOT / "nodes.py").read_text(encoding="utf-8")
        self.assertIn("audio_teacher_enabled = bool(taomate_audio_teacher)", source)
        self.assertIn("audio_first_enabled = bool(TOGGLE_TAOMATE_DIVERGENCY_AUDIO_FIRST) if audio_teacher_enabled else False", source)
        self.assertIn("taomate_backend = TaoMateStreaming(kv_cache_compression=kv_cache_compression, kv_remember=kv_remember, audio_teacher=audio_teacher_enabled)", source)
        self.assertIn("if taomate_backend is not None and taomate_backend.audio_teacher is not None:", source)


_CONVERSION = re.compile(r"%[-#0 +]*(?:\d+|\*)?(?:\.(?:\d+|\*))?[hlL]?([diouxXeEfFgGcrsa%])")
_NUMERIC_CONVERSIONS = set("diouxXeEfFgG")
_LOG_METHODS = {"debug", "info", "warning", "error", "critical", "exception", "warn", "log"}


def _argument_kind(node):
    """Name the statically visible kind of one format argument, or None when it is unknown."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, str):
            return "text"
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return "number"
        return None
    if isinstance(node, ast.JoinedStr):
        return "text"
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return "text" if "text" in (_argument_kind(node.left), _argument_kind(node.right)) else None
    if isinstance(node, ast.Call):
        name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        if name in ("join", "str", "format", "lower", "strip", "replace", "capitalize"):
            return "text"
    return None


def _format_problem(path, line, fmt, arguments):
    """Report one format string whose conversions its arguments cannot satisfy."""
    conversions = [match.group(1) for match in _CONVERSION.finditer(fmt) if match.group(1) != "%"]
    if len(conversions) != len(arguments):
        return "%s:%d: %d conversion(s) for %d argument(s): %s" % (path.name, line, len(conversions), len(arguments), fmt[:70])
    for conversion, argument in zip(conversions, arguments):
        if conversion in _NUMERIC_CONVERSIONS and _argument_kind(argument) == "text":
            return "%s:%d: %%%s is handed text: %s" % (path.name, line, conversion, fmt[:70])
    return None


def _format_string_problems(path):
    """Check both the `%` operator and the logging-argument form of every format string."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    problems = []
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod) and isinstance(node.left, ast.Constant) and isinstance(node.left.value, str) and isinstance(node.right, ast.Tuple) and not any(isinstance(item, ast.Starred) for item in node.right.elts):
            found = _format_problem(path, node.lineno, node.left.value, node.right.elts)
            if found:
                problems.append(found)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in _LOG_METHODS and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
            rest = node.args[1:]
            if len(rest) >= 2 and not isinstance(rest[0], ast.Dict) and not any(isinstance(item, ast.Starred) for item in rest):
                found = _format_problem(path, node.lineno, node.args[0].value, rest)
                if found:
                    problems.append(found)
    return problems


if __name__ == "__main__":
    unittest.main()
