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
        self.assertIn("kv_dtype", required)
        self.assertIn("kv_dequant_precision", required)
        self.assertIn("prefix_full_attention", required)
        self.assertEqual(required["window_chunks"][0], "STRING")
        self.assertEqual(required["window_chunks"][1]["default"], "0,-2,-1")
        self.assertEqual(required["prefix_full_attention"][0], "BOOLEAN")
        self.assertEqual(required["prefix_full_attention"][1]["default"], False)
        self.assertEqual(required["kv_dtype"][0], ["bf16", "int8"])
        self.assertEqual(required["kv_dequant_precision"][0], ["triton_fused", "bf16_inplace", "fp32_lowmem", "fp32_fast"])
        self.assertEqual(required["kv_dequant_precision"][1]["default"], "triton_fused")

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
            # Window mode with comma-list spec runs without error and preserves output shapes.
            win_wrapper = mod.LayerMajorH3Wrapper(chunk_frames=9, attention_scope="window", window_chunks="0,-2,-1", kv_storage="cpu", offload_hidden="cpu")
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

    def test_int8_quant_dequant_precisions_and_zero_row_safety(self):
        """All three kv_dequant_precision modes reconstruct accurately, handle zero rows without NaN, and match chunked dequant."""
        mod = _load_module()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        torch.manual_seed(314)
        # Include exact all-zero rows to verify fp16 scale clamping never produces NaN.
        x1 = torch.randn((1, 4, 25, 32), device=device, dtype=dtype)
        x2 = torch.randn((1, 4, 19, 32), device=device, dtype=dtype)
        x1[:, :, 0, :] = 0.0
        x2[:, :, -1, :] = 0.0
        for prec in ("bf16_inplace", "fp32_lowmem", "fp32_fast"):
            c1, s1 = mod._quantize_kv_int8(x1, prec)
            c2, s2 = mod._quantize_kv_int8(x2, prec)
            self.assertEqual(c1.dtype, torch.int8)
            self.assertEqual(s1.dtype, torch.float16)
            self.assertTrue(torch.isfinite(s1).all())
            y1 = mod._dequantize_kv_int8(c1, s1, dtype, prec)
            y_cat = mod._dequantize_kv_int8_chunks([(c1, s1), (c2, s2)], dtype, prec)
            self.assertTrue(torch.isfinite(y1).all())
            self.assertTrue(torch.isfinite(y_cat).all())
            self.assertEqual(tuple(y_cat.shape), (1, 4, 44, 32))
            ref_cat = torch.cat((x1, x2), dim=2)
            # Symmetric per-token int8 max relative step is ~1/127 of row amax; verify bounded error.
            rel_err = (y_cat.float() - ref_cat.float()).abs().max().item() / (ref_cat.float().abs().max().item() + 1e-6)
            self.assertLess(rel_err, 0.03, "precision=%s rel_err=%s" % (prec, rel_err))

    def test_int8_cpu_offload_decoupled_and_end_to_end(self):
        """FIX 1+2 discriminating test: kv_storage=cpu with kv_dtype=int8 really offloads to CPU and runs all precision modes."""
        mod = _load_module()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        model = _tiny_h3_model(device, dtype, pdd_steps=1)
        torch.manual_seed(55)
        video_x = torch.randn((1, 24, 8, 4, 4), device=device, dtype=dtype)
        audio_x = torch.randn((1, 32, 2, 12), device=device, dtype=dtype)
        context = torch.randn((1, 8, 128), device=device, dtype=dtype)
        timestep = torch.tensor([857.14], device=device, dtype=torch.float32)
        seen_devices = []
        orig_streamed = mod._streamed_exact_attention

        def _spy_streamed(q_gpu, k_chunks, v_chunks, kv_indices, dev, out_dtype, kv_dequant_precision="bf16_inplace"):
            for j in kv_indices:
                self.assertIsInstance(k_chunks[j], tuple)
                seen_devices.append(k_chunks[j][0].device.type)
                seen_devices.append(k_chunks[j][1].device.type)
                seen_devices.append(v_chunks[j][0].device.type)
            return orig_streamed(q_gpu, k_chunks, v_chunks, kv_indices, dev, out_dtype, kv_dequant_precision)

        mod._streamed_exact_attention = _spy_streamed
        try:
            with torch.inference_mode():
                ref_v, ref_a = model._forward([video_x, audio_x], timestep, context, transformer_options={})
                for prec in ("triton_fused", "bf16_inplace", "fp32_lowmem", "fp32_fast"):
                    # CPU-streamed int8 full + window must offload every K/V tuple onto CPU.
                    seen_devices.clear()
                    w_cpu = mod.LayerMajorH3Wrapper(chunk_frames=9, attention_scope="full", kv_storage="cpu", offload_hidden="cpu", kv_dtype="int8", kv_dequant_precision=prec)
                    out_v, out_a = w_cpu(_FakeExecutor(model), [video_x, audio_x], timestep, context, {})
                    self.assertTrue(len(seen_devices) > 0)
                    self.assertTrue(all(d == "cpu" for d in seen_devices), "int8 kv_storage=cpu left tensors on GPU: %s" % (set(seen_devices),))
                    self.assertTrue(torch.isfinite(out_v).all())
                    self.assertTrue(torch.isfinite(out_a).all())
                    self.assertLess((out_v.float() - ref_v.float()).abs().mean().item(), 0.05)
                    # GPU int8 full + window runs without intermediate cat and stays finite & close to bf16 ref.
                    w_gpu_full = mod.LayerMajorH3Wrapper(chunk_frames=9, attention_scope="full", kv_storage="gpu", offload_hidden="cpu", kv_dtype="int8", kv_dequant_precision=prec)
                    gv, ga = w_gpu_full(_FakeExecutor(model), [video_x, audio_x], timestep, context, {})
                    self.assertTrue(torch.isfinite(gv).all())
                    self.assertLess((gv.float() - ref_v.float()).abs().mean().item(), 0.05)
                    w_gpu_win = mod.LayerMajorH3Wrapper(chunk_frames=9, attention_scope="window", window_chunks="0,-2,-1", kv_storage="gpu", offload_hidden="cpu", kv_dtype="int8", kv_dequant_precision=prec)
                    wv, wa = w_gpu_win(_FakeExecutor(model), [video_x, audio_x], timestep, context, {})
                    self.assertEqual(tuple(wv.shape), tuple(video_x.shape))
                    self.assertEqual(tuple(wa.shape), tuple(audio_x.shape))
                    self.assertTrue(torch.isfinite(wv).all())
        finally:
            mod._streamed_exact_attention = orig_streamed

    def test_window_chunks_comma_list_and_prefix_full_toggle(self):
        """Comma-separated window_chunks resolves fixed (>=0) and past (<0) video chunks and honors prefix_full_attention."""
        mod = _load_module()
        prefix = [0, 1]
        video = [2, 3, 4, 5, 6, 7]
        # prefix_full_attention=False: prefix chunks attend only to prefix + listed fixed video chunks (0 -> chunk 2).
        self.assertEqual(mod._select_kv_indices(0, prefix, video, "window", "0,-2,-1", prefix_full_attention=False), [0, 1, 2])
        self.assertEqual(mod._select_kv_indices(1, prefix, video, "window", "0,-2,-1", prefix_full_attention=False), [0, 1, 2])
        # prefix_full_attention=True: prefix chunks attend to all chunks.
        self.assertEqual(mod._select_kv_indices(0, prefix, video, "window", "0,-2,-1", prefix_full_attention=True), [0, 1, 2, 3, 4, 5, 6, 7])
        # Video chunks for "0,-2,-1": always prefix + first (v0) + v_pos-2 + v_pos-1 + self, deduped and in-range.
        self.assertEqual(mod._select_kv_indices(2, prefix, video, "window", "0,-2,-1"), [0, 1, 2])
        self.assertEqual(mod._select_kv_indices(3, prefix, video, "window", "0,-2,-1"), [0, 1, 2, 3])
        self.assertEqual(mod._select_kv_indices(4, prefix, video, "window", "0,-2,-1"), [0, 1, 2, 3, 4])
        self.assertEqual(mod._select_kv_indices(5, prefix, video, "window", "0,-2,-1"), [0, 1, 2, 3, 4, 5])
        self.assertEqual(mod._select_kv_indices(6, prefix, video, "window", "0,-2,-1"), [0, 1, 2, 4, 5, 6])
        self.assertEqual(mod._select_kv_indices(7, prefix, video, "window", "0,-2,-1"), [0, 1, 2, 5, 6, 7])
        # Past-only "-1" with prefix_full_attention=False: prefix sees prefix only; video chunk 4 sees prefix + [v3, v4].
        self.assertEqual(mod._select_kv_indices(0, prefix, video, "window", "-1", prefix_full_attention=False), [0, 1])
        self.assertEqual(mod._select_kv_indices(6, prefix, video, "window", "-1", prefix_full_attention=False), [0, 1, 5, 6])
        # Out-of-range fixed indices are skipped; non-integer or '+' tokens raise ValueError.
        self.assertEqual(mod._select_kv_indices(7, prefix, video, "window", "0,99,-1"), [0, 1, 2, 6, 7])
        with self.assertRaises(ValueError):
            mod._parse_window_chunks("0,+1,-1")
        with self.assertRaises(ValueError):
            mod._parse_window_chunks("0,bad")

    def test_gpu_window_and_int8_stream_without_full_kv_duplication(self):
        """Discriminating test: GPU window (bf16/int8) and GPU int8 full stream 1 chunk at a time without duplicating K/V."""
        mod = _load_module()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        model = _tiny_h3_model(device, dtype, pdd_steps=1)
        torch.manual_seed(77)
        video_x = torch.randn((1, 24, 12, 4, 4), device=device, dtype=dtype)
        audio_x = torch.randn((1, 32, 2, 12), device=device, dtype=dtype)
        context = torch.randn((1, 8, 128), device=device, dtype=dtype)
        timestep = torch.tensor([857.14], device=device, dtype=torch.float32)
        stream_calls = []
        orig_streamed = mod._streamed_exact_attention

        def _count_streamed(q_gpu, k_chunks, v_chunks, kv_indices, dev, out_dtype, kv_dequant_precision="bf16_inplace"):
            stream_calls.append(len(kv_indices))
            return orig_streamed(q_gpu, k_chunks, v_chunks, kv_indices, dev, out_dtype, kv_dequant_precision)

        mod._streamed_exact_attention = _count_streamed
        try:
            with torch.inference_mode():
                # bf16 full keeps single-shot GPU cat (zero streamed calls).
                stream_calls.clear()
                w_bf16_full = mod.LayerMajorH3Wrapper(chunk_frames=9, attention_scope="full", kv_storage="gpu", offload_hidden="gpu", kv_dtype="bf16")
                bf_v, _ = w_bf16_full(_FakeExecutor(model), [video_x, audio_x], timestep, context, {})
                self.assertEqual(len(stream_calls), 0)
                # bf16 window streams on GPU (zero full-window duplicate copy) and matches CPU-streamed window exactly.
                stream_calls.clear()
                w_bf16_win = mod.LayerMajorH3Wrapper(chunk_frames=9, attention_scope="window", window_chunks="0,-2,-1", kv_storage="gpu", offload_hidden="gpu", kv_dtype="bf16")
                bw_v, _ = w_bf16_win(_FakeExecutor(model), [video_x, audio_x], timestep, context, {})
                self.assertGreater(len(stream_calls), 0)
                w_cpu_win = mod.LayerMajorH3Wrapper(chunk_frames=9, attention_scope="window", window_chunks="0,-2,-1", kv_storage="cpu", offload_hidden="cpu", kv_dtype="bf16")
                cw_v, _ = w_cpu_win(_FakeExecutor(model), [video_x, audio_x], timestep, context, {})
                self.assertLess((bw_v.float() - cw_v.float()).abs().max().item(), 1e-2)
                # int8 full and int8 window stream 1 chunk at a time on GPU so full K/V is never inflated back to bf16.
                stream_calls.clear()
                w_i8_full = mod.LayerMajorH3Wrapper(chunk_frames=9, attention_scope="full", kv_storage="gpu", offload_hidden="gpu", kv_dtype="int8", kv_dequant_precision="bf16_inplace")
                i8f_v, _ = w_i8_full(_FakeExecutor(model), [video_x, audio_x], timestep, context, {})
                self.assertGreater(len(stream_calls), 0)
                self.assertLess((i8f_v.float() - bf_v.float()).abs().mean().item(), 0.05)
                stream_calls.clear()
                w_i8_win = mod.LayerMajorH3Wrapper(chunk_frames=9, attention_scope="window", window_chunks="0,-2,-1", kv_storage="gpu", offload_hidden="gpu", kv_dtype="int8", kv_dequant_precision="bf16_inplace")
                i8w_v, _ = w_i8_win(_FakeExecutor(model), [video_x, audio_x], timestep, context, {})
                self.assertGreater(len(stream_calls), 0)
                self.assertLess((i8w_v.float() - bw_v.float()).abs().mean().item(), 0.05)
        finally:
            mod._streamed_exact_attention = orig_streamed

    def test_triton_fused_int8_kv_accuracy_and_zero_scratch(self):
        """Sage-style INT8-K + FP8-VT Triton FlashAttention matches bf16 SDPA on GPU & CPU-streamed KV cleanly."""
        mod = _load_module()
        pkg = os.path.basename(PLUGIN_ROOT)
        tk = importlib.import_module("%s.python.triton_kv_int8" % pkg)
        if not (torch.cuda.is_available() and tk.TRITON_AVAILABLE and torch.cuda.get_device_capability(0) >= (8, 9)):
            self.skipTest("CUDA SM89+ + Triton required")
        device = torch.device("cuda:0")
        dtype = torch.bfloat16
        torch.manual_seed(2026)
        for head_dim in (32, 128):
            q = torch.randn((1, 4, 195, head_dim), device=device, dtype=dtype)
            ks = [torch.randn((1, 4, n, head_dim), device=device, dtype=dtype) for n in (131, 203, 97)]
            vs = [torch.randn((1, 4, n, head_dim), device=device, dtype=dtype) for n in (131, 203, 97)]
            # Include all-zero rows to confirm scale clamping stays finite inside Triton.
            ks[0][:, :, 0, :] = 0.0
            vs[2][:, :, -1, :] = 0.0
            k_i8 = [tk.triton_quantize_k_int8(c) for c in ks]
            v_f8 = [tk.triton_quantize_v_fp8(c) for c in vs]
            k_cpu = [(c.cpu(), s.cpu()) for c, s in k_i8]
            v_cpu = [(vt.cpu(), vs_t.cpu(), sk) for vt, vs_t, sk in v_f8]

            out_gpu = tk.triton_flash_attn_int8_chunks(q, k_i8, v_f8, [0, 1, 2], device, dtype)
            out_cpu = tk.triton_flash_attn_int8_chunks(q, k_cpu, v_cpu, [0, 1, 2], device, dtype)
            out_single = tk.triton_flash_attn_int8_chunks(q, k_i8, v_f8, [1], device, dtype)
            # Also verify TritonSageFullKVBuilder 1-shot contiguous full builder across non-aligned chunk boundaries.
            builder = tk.TritonSageFullKVBuilder(sum(c.shape[2] for c in ks), 4, head_dim, device)
            for k_c, v_c in zip(ks, vs):
                builder.append(k_c, v_c)
            k_full, v_full = builder.finish()
            out_builder = tk.triton_flash_attn_int8_chunks(q, [k_full], [v_full], [0], device, dtype)
            out_ref = F.scaled_dot_product_attention(q, torch.cat(ks, dim=2), torch.cat(vs, dim=2)).squeeze(0).transpose(0, 1).contiguous().reshape(195, -1)
            out_ref_1 = F.scaled_dot_product_attention(q, ks[1], vs[1]).squeeze(0).transpose(0, 1).contiguous().reshape(195, -1)
            self.assertTrue(torch.isfinite(out_gpu).all())
            self.assertTrue(torch.isfinite(out_cpu).all())
            self.assertTrue(torch.isfinite(out_single).all())
            self.assertTrue(torch.isfinite(out_builder).all())
            # GPU and CPU-streamed paths must match identically; 1-shot builder and step paths stay tightly close to bf16 SDPA.
            self.assertLess((out_gpu.float() - out_cpu.float()).abs().max().item(), 1e-4)
            self.assertLess((out_gpu.float() - out_ref.float()).abs().mean().item(), 0.01)
            self.assertLess((out_builder.float() - out_ref.float()).abs().mean().item(), 0.01)
            self.assertLess((out_single.float() - out_ref_1.float()).abs().mean().item(), 0.01)

    def test_offloaded_bf16_lowvram_lora_not_reapplied_across_chunks(self):
        """Offloaded BF16 blocks (signature=None) must apply in-place lowvram LoRA once per block, not N times across N chunks."""
        import comfy.memory_management
        mod = _load_module()
        device = torch.device("cpu")
        dtype = torch.bfloat16
        base_w = torch.full((16, 8), 1.0, dtype=dtype, device=device)
        delta_w = torch.full((16, 8), 0.25, dtype=dtype, device=device)

        def _make_offloaded_block():
            block = torch.nn.Sequential(comfy.ops.disable_weight_init.Linear(8, 16, bias=False, dtype=dtype, device=device))
            lin = block[0]
            with torch.no_grad():
                lin.weight.copy_(base_w)
            # Allocate a real aimdo-style gathered xfer_dest buffer holding the raw BF16 weight bytes.
            geom = comfy.memory_management.tensors_to_geometries([lin.weight, lin.bias])
            buf = torch.empty((comfy.memory_management.vram_aligned_size(geom),), dtype=torch.uint8, device=device)
            view_w = comfy.memory_management.interpret_gathered_like(geom, buf)[0]
            view_w.copy_(base_w)
            lin._prefetch = {"signature": None, "resident": False, "xfer_dest": buf, "cast_dest": None, "cast_geometry": geom, "needs_cast": False}
            calls = [0]

            def _inplace_lora(w):
                calls[0] += 1
                # Mirrors comfy/weight_adapter/lora.py:283 (weight += lora_diff in-place!).
                w += delta_w
                return w

            lin.weight_lowvram_function = _inplace_lora
            return block, lin, calls

        # Discriminating baseline: without our freeze helper, 8 chunk calls accumulate 8x LoRA in-place!
        _, lin_bug, bug_calls = _make_offloaded_block()
        for _ in range(8):
            w_bug, _ = comfy.ops.resolve_cast_module_with_vbar(lin_bug, dtype, device, dtype, None, False)
        self.assertEqual(bug_calls[0], 8)
        self.assertAlmostEqual(w_bug.float().mean().item(), 1.0 + 8 * 0.25, places=3)

        # With our fix: 8 chunk calls apply LoRA ONCE (W + 1*delta on every chunk) and restore temp views cleanly.
        block_fix, lin_fix, fix_calls = _make_offloaded_block()
        frozen = mod._freeze_block_offloaded_prefetches(block_fix, dtype, device)
        self.assertEqual(len(frozen), 1)
        self.assertEqual(fix_calls[0], 1)
        try:
            for _ in range(8):
                w_fix, _ = comfy.ops.resolve_cast_module_with_vbar(lin_fix, dtype, device, dtype, None, False)
                self.assertEqual(torch.max((w_fix.float() - (base_w.float() + delta_w.float())).abs()).item(), 0.0)
        finally:
            mod._release_block_offloaded_prefetches(frozen)
        self.assertEqual(fix_calls[0], 1)
        self.assertFalse(hasattr(lin_fix, "_v_weight"))
        self.assertFalse(lin_fix._prefetch["resident"])

    def test_triton_fp8_long_tail_attention_sink_no_underflow(self):
        """FP8 P*256 scaling must preserve long-tail softmax mass behind an attention sink (previously collapsed to cos=0.42)."""
        import math
        pkg = os.path.basename(PLUGIN_ROOT)
        tk = importlib.import_module("%s.python.triton_kv_int8" % pkg)
        if not (torch.cuda.is_available() and tk.TRITON_AVAILABLE and torch.cuda.get_device_capability(0) >= (8, 9)):
            self.skipTest("CUDA SM89+ + Triton required")
        device = torch.device("cuda:0")
        dtype = torch.bfloat16
        torch.manual_seed(2027)
        h, d, sq, sk = 4, 128, 256, 32768
        q = torch.randn((1, h, sq, d), device=device, dtype=dtype) * 0.8
        k = torch.randn((1, h, sk, d), device=device, dtype=dtype) * 0.8
        v = torch.randn((1, h, sk, d), device=device, dtype=dtype)
        # Coherent background value signal + realistic H3 attention sink (logit +9 on token 0 -> background p ~ 1.2e-4).
        v[:, :, 64:, :] += 0.25
        sink_c = math.sqrt(9.0 * math.sqrt(d))
        q[:, :, :, 0] = sink_c
        k[:, :, 0, 0] = sink_c
        k[:, :, 1:, 0] = 0.0
        ref = F.scaled_dot_product_attention(q, k, v).squeeze(0).transpose(0, 1).contiguous().reshape(sq, -1)
        builder = tk.TritonSageFullKVBuilder(sk, h, d, device)
        builder.append(k, v)
        k_full, v_full = builder.finish()
        out = tk.triton_flash_attn_int8_chunks(q, [k_full], [v_full], [0], device, dtype)
        cos = F.cosine_similarity(ref.float().flatten().unsqueeze(0), out.float().flatten().unsqueeze(0)).item()
        rel_l2 = (out.float() - ref.float()).norm().item() / max(ref.float().norm().item(), 1e-8)
        norm_ratio = out.float().norm().item() / max(ref.float().norm().item(), 1e-8)
        self.assertGreater(cos, 0.999)
        self.assertLess(rel_l2, 0.03)
        self.assertGreater(norm_ratio, 0.98)
        self.assertLess(norm_ratio, 1.02)


if __name__ == "__main__":
    unittest.main()
