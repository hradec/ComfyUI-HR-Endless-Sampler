"""Unit tests for HREndlessChunkPerLayerPatch (layer-major chunked full/window attention)."""

import importlib
import os
import sys
import unittest

import torch
import torch.nn.functional as F

PLUGIN_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY_ROOT = os.path.dirname(os.path.dirname(PLUGIN_ROOT))
for path in (COMFY_ROOT, os.path.dirname(PLUGIN_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

import comfy.ldm.minimax.model as h3_model
import comfy.ops
import comfy.patcher_extension


def _load_module():
    """Import layer_major_h3 via the plugin package name."""
    pkg = os.path.basename(PLUGIN_ROOT)
    return importlib.import_module("%s.python.layer_major_h3" % pkg)


def _tiny_h3_model(device, dtype, pdd_steps=1):
    """Build a small real MiniMaxH3Model for exact mathematical equivalence tests."""
    torch.manual_seed(1234)
    model = h3_model.MiniMaxH3Model(
        hidden_size=128,
        num_layers=2,
        token_refiner_num_layers=1,
        num_attention_heads=4,
        attention_head_dim=32,
        ffn_hidden_size=256,
        latents_dim=24,
        audio_latents_dim=32,
        patch_size=(1, 2, 2),
        text_dim=128,
        timestep_input_dim=32,
        time_embed_hidden_size=128,
        time_embed_dim=32,
        rope_inv_freq_len=4,
        pdd_steps=pdd_steps,
        dtype=dtype,
        device=device,
        operations=comfy.ops.disable_weight_init,
    )
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name:
                param.fill_(1.0)
            elif "bias" in name:
                param.normal_(0.0, 0.02)
            else:
                param.normal_(0.0, 0.08)
    model.requires_grad_(False)
    model.eval()
    return model


class _FakeExecutor:
    """Minimal stand-in for ComfyUI's WrapperExecutor exposing class_obj."""

    def __init__(self, model):
        self.class_obj = model
        self.fallback_called = False

    def __call__(self, *args, **kwargs):
        self.fallback_called = True
        return "passthrough"


class LayerMajorH3Test(unittest.TestCase):
    """Verify mathematical equivalence, chunking, storage modes, and node registration."""

    def test_node_registered_with_requested_display_name(self):
        """HREndlessChunkPerLayerPatch is registered with display name HR Endless Chunk per Layer Patch."""
        pkg = os.path.basename(PLUGIN_ROOT)
        plugin = importlib.import_module(pkg)
        self.assertIn("HREndlessChunkPerLayerPatch", plugin.NODE_CLASS_MAPPINGS)
        self.assertEqual(plugin.NODE_DISPLAY_NAME_MAPPINGS["HREndlessChunkPerLayerPatch"], "HR Endless Chunk per Layer Patch")
        schema = plugin.NODE_CLASS_MAPPINGS["HREndlessChunkPerLayerPatch"].INPUT_TYPES()
        required = schema["required"]
        self.assertIn("model", required)
        self.assertIn("chunk_frames", required)
        self.assertIn("attention_scope", required)
        self.assertIn("window_chunks", required)
        self.assertIn("kv_storage", required)
        self.assertIn("offload_hidden", required)

    def test_latent_frame_chunking_covers_all_tokens_without_overlap(self):
        """Temporal chunk spans partition latent_t contiguously using H3 FRAME_PER_TOKEN."""
        mod = _load_module()
        spans = mod._latent_frames_for_video_frames(11, 13)
        self.assertGreater(len(spans), 1)
        self.assertEqual(spans[0][0], 0)
        self.assertEqual(spans[-1][1], 11)
        for idx in range(1, len(spans)):
            self.assertEqual(spans[idx][0], spans[idx - 1][1])

    def test_streamed_online_softmax_matches_single_shot_sdpa(self):
        """CPU-streamed online-softmax FlashAttention matches exact single-shot SDPA."""
        mod = _load_module()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        torch.manual_seed(77)
        q = torch.randn((1, 4, 29, 64), device=device, dtype=dtype)
        k_parts = [torch.randn((1, 4, n, 64), device=device, dtype=dtype) for n in (17, 23, 19)]
        v_parts = [torch.randn((1, 4, n, 64), device=device, dtype=dtype) for n in (17, 23, 19)]
        k_full = torch.cat(k_parts, dim=2)
        v_full = torch.cat(v_parts, dim=2)
        ref = F.scaled_dot_product_attention(q, k_full, v_full).squeeze(0).transpose(0, 1).contiguous().reshape(29, -1)
        k_cpu = [t.cpu() for t in k_parts]
        v_cpu = [t.cpu() for t in v_parts]
        out = mod._streamed_exact_attention(q, k_cpu, v_cpu, [0, 1, 2], device, dtype)
        tol = 3e-2 if dtype == torch.bfloat16 else 1e-5
        max_err = (out.float() - ref.float()).abs().max().item()
        self.assertLess(max_err, tol, "streamed LSE max_err=%s exceeded %s" % (max_err, tol))

    def test_full_attention_matches_unchunked_minimax_h3_gpu_and_cpu_stream(self):
        """Layer-major full attention matches stock MiniMaxH3Model._forward across GPU and CPU-streamed KV."""
        mod = _load_module()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        model = _tiny_h3_model(device, dtype, pdd_steps=1)
        torch.manual_seed(42)
        # 8 latent frames -> 3+ video chunks when chunk_frames=9; partial-denoise sigma 0.85714.
        video_x = torch.randn((1, 24, 8, 4, 4), device=device, dtype=dtype)
        audio_x = torch.randn((1, 32, 2, 12), device=device, dtype=dtype)
        context = torch.randn((1, 10, 128), device=device, dtype=dtype)
        timestep = torch.tensor([857.14], device=device, dtype=torch.float32)
        # Include a ref_video payload and per-token denoise_mask to exercise every layout branch.
        ref_video = torch.randn((1, 24, 3, 4, 4), device=device, dtype=dtype)
        payload = {
            "refs": [{"kind": "video", "latent_t": 3, "latent_h": 4, "latent_w": 4, "ref_audio_t": 0}],
            "cond_video_latents": [ref_video],
            "visual_cond_noise_aug": 0.999,
            "seed": 5,
        }
        denoise_mask = torch.ones((1, 1, 8, 4, 4), device=device, dtype=torch.float32)
        denoise_mask[:, :, :2] = 0.0
        with torch.inference_mode():
            ref_v, ref_a = model._forward([video_x, audio_x], timestep, context, transformer_options={}, minimax_payload=payload, denoise_mask=denoise_mask)
            for kv_mode, hidden_mode in (("gpu", "gpu"), ("cpu", "cpu"), ("cpu", "gpu")):
                wrapper = mod.LayerMajorH3Wrapper(chunk_frames=9, attention_scope="full", kv_storage=kv_mode, offload_hidden=hidden_mode)
                out_v, out_a = wrapper(_FakeExecutor(model), [video_x, audio_x], timestep, context, {}, minimax_payload=payload, denoise_mask=denoise_mask)
                tol = 5e-2 if dtype == torch.bfloat16 else 1e-4
                err_v = (out_v.float() - ref_v.float()).abs().max().item()
                err_a = (out_a.float() - ref_a.float()).abs().max().item()
                self.assertLess(err_v, tol, "mode=(%s,%s) video max_err=%s" % (kv_mode, hidden_mode, err_v))
                self.assertLess(err_a, tol, "mode=(%s,%s) audio max_err=%s" % (kv_mode, hidden_mode, err_a))

    def test_pdd_multi_head_and_window_scope_and_non_h3_passthrough(self):
        """PDD multi-head FinalLayer matches stock H3; window scope runs cleanly; non-H3 passes through."""
        mod = _load_module()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        model = _tiny_h3_model(device, dtype, pdd_steps=3)
        torch.manual_seed(99)
        video_x = torch.randn((1, 24, 9, 4, 4), device=device, dtype=dtype)
        audio_x = torch.randn((1, 32, 2, 10), device=device, dtype=dtype)
        context = torch.randn((1, 6, 128), device=device, dtype=dtype)
        sigmas = torch.tensor([0.909375, 0.85714, 0.66667, 0.0], device=device, dtype=torch.float32)
        timestep = torch.tensor([909.375], device=device, dtype=torch.float32)
        with torch.inference_mode():
            ref_v, ref_a = model._forward([video_x, audio_x], timestep, context, transformer_options={"sample_sigmas": sigmas})
            full_wrapper = mod.LayerMajorH3Wrapper(chunk_frames=9, attention_scope="full", kv_storage="cpu", offload_hidden="cpu")
            out_v, out_a = full_wrapper(_FakeExecutor(model), [video_x, audio_x], timestep, context, {"sample_sigmas": sigmas})
            tol = 5e-2 if dtype == torch.bfloat16 else 1e-4
            self.assertLess((out_v.float() - ref_v.float()).abs().max().item(), tol)
            self.assertLess((out_a.float() - ref_a.float()).abs().max().item(), tol)
            # Sliding-window bidirectional mode runs without error and preserves output shapes.
            win_wrapper = mod.LayerMajorH3Wrapper(chunk_frames=9, attention_scope="window", window_chunks=1, kv_storage="cpu", offload_hidden="cpu")
            win_v, win_a = win_wrapper(_FakeExecutor(model), [video_x, audio_x], timestep, context, {"sample_sigmas": sigmas})
            self.assertEqual(tuple(win_v.shape), tuple(video_x.shape))
            self.assertEqual(tuple(win_a.shape), tuple(audio_x.shape))
            # Non-H3 or single-tensor calls fall through untouched.
            fake = _FakeExecutor(object())
            self.assertEqual(full_wrapper(fake, video_x, timestep, context, {}), "passthrough")
            self.assertTrue(fake.fallback_called)

    def test_standalone_preview_auto_session_and_layer_phase_updates(self):
        """Standalone sampler runs emit full HR Endless Preview events plus live per-layer phase updates."""
        mod = _load_module()
        pkg = os.path.basename(PLUGIN_ROOT)
        preview_mod = importlib.import_module("%s.preview" % pkg)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        model = _tiny_h3_model(device, dtype, pdd_steps=1)

        sent_events = []
        original_send = preview_mod._send
        preview_mod._send = lambda payload: sent_events.append(dict(payload))
        try:
            preview_wrapper = preview_mod._AccumulatedPreviewWrapper("preview-99", max_resolution=64, quality=75, fps=24.0, frame_stride=1, tiny_vae="none")
            layer_wrapper = mod.LayerMajorH3Wrapper(chunk_frames=9, attention_scope="full", kv_storage="cpu", offload_hidden="cpu")
            bridge = mod._PreviewBridgeWrapper(layer_wrapper)

            class _FakeLatentFormat:
                latent_rgb_factors = [[0.1, 0.1, 0.1]] * 24

            class _FakeModelPatcher:
                class model:
                    latent_format = _FakeLatentFormat()

                def get_wrappers(self, wrapper_type, key=None):
                    if wrapper_type == comfy.patcher_extension.WrappersMP.OUTER_SAMPLE and key == preview_mod.PREVIEW_WRAPPER_KEY:
                        return [preview_wrapper]
                    return []

            class _FakeGuider:
                model_patcher = _FakeModelPatcher()

            video_x = torch.randn((1, 24, 6, 4, 4), device=device, dtype=dtype)
            audio_x = torch.randn((1, 32, 2, 10), device=device, dtype=dtype)
            context = torch.randn((1, 6, 128), device=device, dtype=dtype)
            sigmas = torch.tensor([0.9, 0.5, 0.0], device=device, dtype=torch.float32)

            class _InnerSamplerExecutor:
                class_obj = _FakeGuider()

                def __call__(self, noise, latent_image, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, latent_shapes=None):
                    with torch.inference_mode():
                        layer_wrapper(_FakeExecutor(model), [video_x, audio_x], torch.tensor([900.0], device=device), context, {})
                    callback(0, video_x, video_x, 2)
                    return video_x

            class _BridgeExecutor:
                class_obj = _FakeGuider()

                def __call__(self, *args, **kwargs):
                    return preview_wrapper(_InnerSamplerExecutor(), *args, **kwargs)

            # Standalone run: current_chunk is None -> preview auto-opens, streams frames + layer phases, and closes.
            out = bridge(_BridgeExecutor(), video_x, video_x, None, sigmas, None, None, True, 0, latent_shapes=None)
            self.assertEqual(tuple(out.shape), tuple(video_x.shape))
            self.assertEqual(layer_wrapper._active_preview_wrappers, ())
            self.assertIsNone(preview_wrapper.current_chunk)
            actions = [event.get("action") for event in sent_events]
            self.assertIn("reset", actions)
            self.assertIn("sample_start", actions)
            self.assertIn("phase", actions)
            self.assertIn("progress", actions)
            self.assertIn("chunk", actions)
            self.assertIn("complete", actions)
            phase_events = [event for event in sent_events if event.get("action") == "phase"]
            phase_labels = [event.get("phase") for event in phase_events]
            self.assertTrue(any("Layer 1/2" in label for label in phase_labels), phase_labels)
            self.assertTrue(any("Layer 2/2" in label and "s/L" in label and "2L ETA" in label for label in phase_labels), phase_labels)
            timed_phases = [event for event in phase_events if "layer_step_ms" in event]
            self.assertGreaterEqual(len(timed_phases), 2, phase_events)
            self.assertGreater(timed_phases[-1]["layer_step_ms"], 0.0)
            self.assertAlmostEqual(timed_phases[-1]["layer_fraction"], 1.0, places=5)
            self.assertAlmostEqual(timed_phases[-1]["layer_eta_ms"], 0.0, places=5)

            # CFG > 1 (two forward passes before step callback): auto-detects 2 passes/step and scales layer_step_ms.
            sent_events.clear()

            class _CfgInnerExecutor:
                class_obj = _FakeGuider()

                def __call__(self, noise, latent_image, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, latent_shapes=None):
                    with torch.inference_mode():
                        layer_wrapper(_FakeExecutor(model), [video_x, audio_x], torch.tensor([900.0], device=device), context, {})
                        layer_wrapper(_FakeExecutor(model), [video_x, audio_x], torch.tensor([900.0], device=device), context, {})
                    callback(0, video_x, video_x, 2)
                    return video_x

            class _CfgBridgeExecutor:
                class_obj = _FakeGuider()

                def __call__(self, *args, **kwargs):
                    return preview_wrapper(_CfgInnerExecutor(), *args, **kwargs)

            bridge(_CfgBridgeExecutor(), video_x, video_x, None, sigmas, None, None, True, 0, latent_shapes=None)
            self.assertEqual(layer_wrapper._passes_per_step, 2)
            cfg_labels = [event.get("phase") for event in sent_events if event.get("action") == "phase"]
            self.assertTrue(any("(p2/2)" in label for label in cfg_labels), cfg_labels)

            # Managed run (HREndlessSampler already owns current_chunk): standalone auto-close must NOT fire.
            sent_events.clear()
            exec_id = preview_wrapper.begin([{"chunk": 1, "start": 0, "end": 20}, {"chunk": 2, "start": 21, "end": 41}])
            preview_wrapper.set_chunk(exec_id, 0, 0, 20, 0, 20, 0)
            sent_events.clear()
            bridge(_BridgeExecutor(), video_x, video_x, None, sigmas, None, None, True, 0, latent_shapes=None)
            managed_actions = [event.get("action") for event in sent_events]
            self.assertNotIn("reset", managed_actions)
            self.assertNotIn("complete", managed_actions)
            self.assertIsNotNone(preview_wrapper.current_chunk)
        finally:
            preview_mod._send = original_send

    def test_sliding_window_eviction_and_pinned_async_pool(self):
        """Sliding-window KV eviction caps live video KV to <= 2W+1 and matches naive window attention on GPU and CPU-streamed paths."""
        lm = _load_module()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        torch.manual_seed(11)
        model = _tiny_h3_model(device, dtype)
        # 12 latent video frames -> 6 video chunks of 2 latent frames (chunk_frames=5 -> latent chunk=2) + 1 prefix chunk.
        video_x = torch.randn((1, 48, 12, 4, 4), device=device, dtype=dtype)
        audio_x = torch.randn((1, 16, 12), device=device, dtype=dtype)
        context = torch.randn((1, 5, 128), device=device, dtype=dtype)
        layout = h3_model.PackedLayout(5, 12, 4, 4, 12)
        chunks, prefix_indices, video_indices = lm._build_token_chunks(layout, 12, 4, 4, chunk_frames=5)
        self.assertGreaterEqual(len(video_indices), 5)

        t_emb = model._time_embedding([0.5], device, dtype)
        mod_segments = [(a, b, h3_model.SEG_TAG[kind]) for a, b, kind in layout.segments]
        h_init = torch.randn((layout.seq_len, model.hidden_size), device=device, dtype=dtype)

        # Build exact naive window reference over all chunks (no eviction) for block 0.
        block = model.blocks[0]
        with torch.inference_mode():
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.adaln_proj(t_emb)
            qs, ks, vs = [], [], []
            for s, e in chunks:
                q_t, k_t, v_t = lm._project_chunk_qkv(block, h_init, s, e, shift_msa, scale_msa, mod_segments, layout, model, device, dtype)
                qs.append(q_t)
                ks.append(k_t)
                vs.append(v_t)
            h_ref = h_init.clone()
            for idx, (s, e) in enumerate(chunks):
                kv_indices = lm._select_kv_indices(idx, prefix_indices, video_indices, "window", window_chunks=1)
                attn_out = lm._streamed_exact_attention(qs[idx], ks, vs, kv_indices, device, dtype)
                lm._finish_chunk_ffn(block, h_ref, s, e, attn_out, gate_msa, shift_mlp, scale_mlp, gate_mlp, mod_segments, device)

            # Evicting GPU path: live video KV count must never exceed 2*1 + 1 = 3.
            peak_gpu = [0]
            h_evict_gpu = lm._run_chunked_block(block, h_init.clone(), t_emb, mod_segments, layout, model, chunks, prefix_indices, video_indices, "window", 1, False, device, dtype, {}, kv_pool=None, peak_live_tracker=peak_gpu)
            self.assertLessEqual(peak_gpu[0], 3)

            # Evicting CPU-streamed path with reusable _PinnedKVPool + CUDA prefetch stream.
            kv_pool = lm._PinnedKVPool(device, dtype, block.attn.heads, block.attn.head_dim)
            peak_cpu = [0]
            h_evict_cpu = lm._run_chunked_block(block, h_init.clone(), t_emb, mod_segments, layout, model, chunks, prefix_indices, video_indices, "window", 1, True, device, dtype, {}, kv_pool=kv_pool, peak_live_tracker=peak_cpu)
            self.assertLessEqual(peak_cpu[0], 3)
            # Reusing the same pinned pool across a second layer must keep identical slot count (zero reallocation churn).
            slots_after_l0 = len(kv_pool._slots)
            lm._run_chunked_block(model.blocks[1], h_evict_cpu.clone(), t_emb, mod_segments, layout, model, chunks, prefix_indices, video_indices, "window", 1, True, device, dtype, {}, kv_pool=kv_pool)
            self.assertEqual(len(kv_pool._slots), slots_after_l0)
            kv_pool.clear()

        tol = 2e-2 if dtype == torch.bfloat16 else 1e-4
        self.assertLess((h_evict_gpu - h_ref).abs().max().item(), tol)
        self.assertLess((h_evict_cpu - h_ref).abs().max().item(), tol)

    def test_auto_storage_reclaims_dynamic_vram_cache_between_steps(self):
        """Auto kv_storage evicts cached DynamicVRAM blocks + PyTorch cache before deciding so Step 2 stays on GPU KV."""
        import types
        import comfy.model_management as mm
        lm = _load_module()
        fake_dev = torch.device("cuda", 0)
        state = {"free": 200 * 1024 * 1024, "soft_calls": 0, "partial_calls": 0}
        active_model = types.SimpleNamespace(hidden_size=3072, blocks=[types.SimpleNamespace(attn=types.SimpleNamespace(heads=24, head_dim=128))])
        layout = types.SimpleNamespace(seq_len=10000)

        class _FakePatcher:
            offload_device = torch.device("cpu")
            model = types.SimpleNamespace(diffusion_model=active_model)

            def is_dynamic(self):
                return True

            def partially_unload(self, dev, mem_to_free):
                state["partial_calls"] += 1
                freed = min(int(mem_to_free), 8 * 1024 * 1024 * 1024)
                state["free"] += freed
                return freed

        class _FakeEntry:
            device = fake_dev
            model = _FakePatcher()

            def is_dead(self):
                return False

        orig_get_free = mm.get_free_memory
        orig_soft = mm.soft_empty_cache
        orig_free_mem = mm.free_memory
        orig_loaded = mm.current_loaded_models
        try:
            mm.get_free_memory = lambda dev: state["free"]
            mm.soft_empty_cache = lambda *a, **kw: state.__setitem__("soft_calls", state["soft_calls"] + 1)
            mm.free_memory = lambda *a, **kw: []
            mm.current_loaded_models = [_FakeEntry()]
            kv_on_cpu, hidden_on_cpu = lm._resolve_storage_modes("auto", "gpu", layout, active_model, torch.bfloat16, fake_dev)
            self.assertFalse(kv_on_cpu)
            self.assertFalse(hidden_on_cpu)
            self.assertGreaterEqual(state["partial_calls"], 1)
            self.assertGreaterEqual(state["soft_calls"], 2)
        finally:
            mm.get_free_memory = orig_get_free
            mm.soft_empty_cache = orig_soft
            mm.free_memory = orig_free_mem
            mm.current_loaded_models = orig_loaded

    def test_gpu_kv_oom_recovers_in_place_without_double_ffn(self):
        """A simulated OOM on GPU KV concat reclaims VBAR cache, finishes via streamed attention, and matches reference."""
        import comfy.model_management as mm
        lm = _load_module()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        torch.manual_seed(19)
        model = _tiny_h3_model(device, dtype)
        layout = h3_model.PackedLayout(5, 12, 4, 4, 12)
        t_emb = model._time_embedding([0.5], device, dtype)
        mod_segments = [(a, b, h3_model.SEG_TAG[kind]) for a, b, kind in layout.segments]
        chunks, prefix_indices, video_indices = lm._build_token_chunks(layout, 12, 4, 4, 5)
        h_init = torch.randn((layout.seq_len, model.hidden_size), device=device, dtype=dtype)

        with torch.no_grad():
            h_ref = lm._run_chunked_block(model.blocks[0], h_init.clone(), t_emb, mod_segments, layout, model, chunks, prefix_indices, video_indices, "window", 1, False, device, dtype, {})
            orig_opt_attn = lm.optimized_attention
            oom_flag = [False]

            def _oom_once(*args, **kwargs):
                raise mm.OOM_EXCEPTION("simulated GPU KV OOM")

            try:
                lm.optimized_attention = _oom_once
                h_rec = lm._run_chunked_block(model.blocks[0], h_init.clone(), t_emb, mod_segments, layout, model, chunks, prefix_indices, video_indices, "window", 1, False, device, dtype, {}, oom_fallback_flag=oom_flag)
            finally:
                lm.optimized_attention = orig_opt_attn

        self.assertTrue(oom_flag[0])
        tol = 2e-2 if dtype == torch.bfloat16 else 1e-4
        self.assertLess((h_rec - h_ref).abs().max().item(), tol)

    def test_finish_chunk_ffn_oom_splits_without_vbar_cleanup_and_multi_prefix_offload(self):
        """Mid-block _finish_chunk_ffn OOM splits token slices without calling cleanup_vbar_casts(), and multi-prefix offload matches exact reference."""
        import comfy.model_management as mm
        lm = _load_module()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        torch.manual_seed(23)
        model = _tiny_h3_model(device, dtype)
        # Large text prefix (20 tokens) + 12 video frames so prefix splits into multiple prefix chunks (>1 like ref_video).
        layout = h3_model.PackedLayout(20, 12, 4, 4, 12)
        t_emb = model._time_embedding([0.5], device, dtype)
        mod_segments = [(a, b, h3_model.SEG_TAG[kind]) for a, b, kind in layout.segments]
        chunks, prefix_indices, video_indices = lm._build_token_chunks(layout, 12, 4, 4, 5)
        self.assertGreater(len(prefix_indices), 1)
        h_init = torch.randn((layout.seq_len, model.hidden_size), device=device, dtype=dtype)

        block = model.blocks[0]
        vbar_cleanup_calls = [0]
        orig_cleanup = getattr(mm, "cleanup_vbar_casts", None)

        def _counting_cleanup():
            vbar_cleanup_calls[0] += 1

        with torch.no_grad():
            h_ref = lm._run_chunked_block(block, h_init.clone(), t_emb, mod_segments, layout, model, chunks, prefix_indices, video_indices, "window", 1, False, device, dtype, {})
            # Simulate OOM whenever block.mlp receives a full chunk (> half size) to force recursive token-slice split.
            orig_mlp = block.mlp
            max_tok = max(e - s for s, e in chunks)
            oom_triggered = [0]

            class _OomOnFullChunkMlp(torch.nn.Module):
                def forward(self, x):
                    if x.shape[0] >= max_tok:
                        oom_triggered[0] += 1
                        raise mm.OOM_EXCEPTION("simulated MLP OOM on full chunk")
                    return orig_mlp(x)

            try:
                mm.cleanup_vbar_casts = _counting_cleanup
                block.mlp = _OomOnFullChunkMlp()
                h_split = lm._run_chunked_block(block, h_init.clone(), t_emb, mod_segments, layout, model, chunks, prefix_indices, video_indices, "window", 1, True, device, dtype, {})
            finally:
                block.mlp = orig_mlp
                if orig_cleanup is not None:
                    mm.cleanup_vbar_casts = orig_cleanup

        self.assertGreater(oom_triggered[0], 0)
        self.assertEqual(vbar_cleanup_calls[0], 0)
        tol = 2e-2 if dtype == torch.bfloat16 else 1e-4
        self.assertLess((h_split - h_ref).abs().max().item(), tol)


if __name__ == "__main__":
    unittest.main()
