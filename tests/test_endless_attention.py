"""Unit tests for HR Endless Attention (native MiniMax H3 + HREndlessChunkPerLayerPatch)."""

import importlib
import io
import json
import math
import os
import sys
import unittest
from contextlib import redirect_stdout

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


def _load_attention_module():
    """Import endless_attention via the plugin package name."""
    pkg = os.path.basename(PLUGIN_ROOT)
    return importlib.import_module("%s.python.endless_attention" % pkg)


def _load_layer_major_module():
    """Import layer_major_h3 via the plugin package name."""
    pkg = os.path.basename(PLUGIN_ROOT)
    return importlib.import_module("%s.python.layer_major_h3" % pkg)


def _tiny_h3_model(device, dtype, num_layers=3, rope_inv_freq_len=8):
    """Build a small real MiniMaxH3Model (head_dim=64, rot_dim=48 -> 75% partial RoPE matching real H3)."""
    torch.manual_seed(2026)
    model = h3_model.MiniMaxH3Model(hidden_size=256, num_layers=num_layers, token_refiner_num_layers=1, num_attention_heads=4, attention_head_dim=64, ffn_hidden_size=256, latents_dim=24, audio_latents_dim=32, patch_size=(1, 2, 2), text_dim=256, timestep_input_dim=32, time_embed_hidden_size=128, time_embed_dim=32, rope_inv_freq_len=rope_inv_freq_len, pdd_steps=1, dtype=dtype, device=device, operations=comfy.ops.disable_weight_init)
    with torch.no_grad():
        # Populate deterministic decreasing RoPE inverse frequencies (highest at idx 0, lowest at tail).
        inv = torch.exp(-math.log(10000.0) * torch.arange(rope_inv_freq_len, dtype=torch.float32, device=device) / float(rope_inv_freq_len))
        model.rope.inv_freq.copy_(inv)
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


class _StubModelPatcher:
    """Minimal ModelPatcher stand-in supporting clone(), model_options, and DIFFUSION_MODEL wrappers."""

    def __init__(self, model_options=None, wrappers=None):
        self.model_options = dict(model_options) if model_options is not None else {"transformer_options": {}}
        self._wrappers = {}
        if wrappers is not None:
            for k, v in wrappers.items():
                self._wrappers[k] = dict(v)

    def clone(self):
        opts = dict(self.model_options)
        opts["transformer_options"] = dict(opts.get("transformer_options", {}))
        return _StubModelPatcher(model_options=opts, wrappers=self._wrappers)

    def remove_wrappers_with_key(self, wrapper_type, key):
        if wrapper_type in self._wrappers and key in self._wrappers[wrapper_type]:
            del self._wrappers[wrapper_type][key]

    def add_wrapper_with_key(self, wrapper_type, key, wrapper_fn):
        if wrapper_type not in self._wrappers:
            self._wrappers[wrapper_type] = {}
        self._wrappers[wrapper_type][key] = wrapper_fn

    def build_transformer_options(self):
        opts = dict(self.model_options.get("transformer_options", {}))
        # Expose wrappers in ComfyUI's exact get_all_wrappers structure.
        wrapper_map = {}
        for wtype, keyed in self._wrappers.items():
            wrapper_map[wtype] = {k: [fn] for k, fn in keyed.items()}
        opts["wrappers"] = wrapper_map
        return opts


def _make_sample_inputs(device, dtype):
    """Build small realistic Ref2VA video + audio + ref_img inputs and PackedLayout."""
    torch.manual_seed(99)
    text_len = 6
    latent_t, lat_h, lat_w = 4, 8, 8
    audio_t = 5
    video_x = torch.randn((1, 24, latent_t, lat_h, lat_w), device=device, dtype=dtype)
    audio_x = torch.randn((1, 32, 2, audio_t), device=device, dtype=dtype)
    context = torch.randn((1, text_len, 256), device=device, dtype=dtype)
    ref_img = torch.randn((1, 24, 1, 6, 6), device=device, dtype=dtype)
    refs = [{"kind": "image", "latent_h": 6, "latent_w": 6}]
    layout = h3_model.PackedLayout(text_len, latent_t, lat_h, lat_w, audio_t, refs=refs)
    payload = {"layout": layout, "refs": refs, "cond_video_latents": [ref_img], "visual_cond_noise_aug": 1.0}
    timestep = torch.tensor([667.0], device=device, dtype=torch.float32)
    return video_x, audio_x, context, payload, timestep, layout


class HREndlessAttentionTest(unittest.TestCase):
    """Verify registration, math properties, gating, backend preservation, and native vs chunked parity."""

    def test_node_registered_and_schema(self):
        """HREndlessAttention is registered under HR Endless Attention with all expected inputs."""
        pkg = os.path.basename(PLUGIN_ROOT)
        plugin = importlib.import_module(pkg)
        self.assertIn("HREndlessAttention", plugin.NODE_CLASS_MAPPINGS)
        self.assertEqual(plugin.NODE_DISPLAY_NAME_MAPPINGS["HREndlessAttention"], "HR Endless Attention")
        schema = plugin.NODE_CLASS_MAPPINGS["HREndlessAttention"].INPUT_TYPES()
        req = schema["required"]
        for field in ("model", "spatial_rope_highfreq_boost", "spatial_rope_highfreq_bands", "attention_sharpness", "log_n_reference_tokens", "ref_img_k_boost", "text_k_boost", "ref_local_mix", "detail_highpass", "start_sigma", "end_sigma", "start_layer", "end_layer"):
            self.assertIn(field, req)
        # Ensure no narrow artificial caps block off-spec user experiments.
        self.assertGreaterEqual(req["spatial_rope_highfreq_boost"][1]["max"], 100.0)
        self.assertGreaterEqual(req["attention_sharpness"][1]["max"], 100.0)
        self.assertGreaterEqual(req["ref_img_k_boost"][1]["max"], 100.0)

    def test_neutral_settings_match_stock_minimax_h3(self):
        """With neutral settings, patched native MiniMaxH3Model matches stock output verbatim."""
        mod = _load_attention_module()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float32
        model = _tiny_h3_model(device, dtype)
        video_x, audio_x, context, payload, timestep, _ = _make_sample_inputs(device, dtype)
        with torch.no_grad():
            ref_v, ref_a = model([video_x, audio_x], timestep, context, transformer_options={}, minimax_payload=payload)
            patcher = _StubModelPatcher()
            patched, = mod.HREndlessAttention().patch(patcher, spatial_rope_highfreq_boost=1.0, spatial_rope_highfreq_bands=0, attention_sharpness=1.0, log_n_reference_tokens=0, ref_img_k_boost=1.0, text_k_boost=1.0, ref_local_mix=0.0, detail_highpass=0.0)
            out_v, out_a = model([video_x, audio_x], timestep, context, transformer_options=patched.build_transformer_options(), minimax_payload=payload)
        self.assertLess((out_v - ref_v).abs().max().item(), 1e-5)
        self.assertLess((out_a - ref_a).abs().max().item(), 1e-5)

    def test_spatial_rope_boost_preserves_low_freq_temporal_and_audio(self):
        """Spatial RoPE boost amplifies only high-freq (h, w) bands on visual segments; low-freq, t, text, and audio stay exact."""
        mod = _load_attention_module()
        device = torch.device("cpu")
        model = _tiny_h3_model(device, torch.float32, rope_inv_freq_len=8)
        _, _, _, _, _, layout = _make_sample_inputs(device, torch.float32)
        cfg = mod.HREndlessAttentionConfig(spatial_rope_highfreq_boost=2.0, spatial_rope_highfreq_bands=4)
        engine = mod.HREndlessAttentionEngine(cfg)
        base = model.rope_freqs(layout.position_ids, device)
        boosted = engine.compute_rope_angles(model, layout.position_ids, layout, 0, layout.seq_len, device)
        # First half has [t_f (8), h_f (8), w_f (8)] = 24 angles.
        half_base = base[:, :24]
        half_boost = boosted[:, :24]
        # Temporal axis t_f (0..8) is strictly untouched everywhere.
        self.assertEqual((half_boost[:, :8] - half_base[:, :8]).abs().max().item(), 0.0)
        for seg_a, seg_b, kind in layout.segments:
            h_diff = (half_boost[seg_a:seg_b, 8:16] - half_base[seg_a:seg_b, 8:16]).abs()
            w_diff = (half_boost[seg_a:seg_b, 16:24] - half_base[seg_a:seg_b, 16:24]).abs()
            if kind in ("text", "audio"):
                self.assertEqual(h_diff.max().item(), 0.0)
                self.assertEqual(w_diff.max().item(), 0.0)
            elif kind in ("video", "ref_img"):
                # Low-frequency bands [4:8] stay strictly untouched (0.0 error).
                self.assertEqual(h_diff[:, 4:].max().item(), 0.0)
                self.assertEqual(w_diff[:, 4:].max().item(), 0.0)
                # Highest-frequency band [0] scales by exact boost=2.0.
                self.assertLess((half_boost[seg_a:seg_b, 8] - half_base[seg_a:seg_b, 8] * 2.0).abs().max().item(), 1e-5)
                self.assertLess((half_boost[seg_a:seg_b, 16] - half_base[seg_a:seg_b, 16] * 2.0).abs().max().item(), 1e-5)

    def test_log_n_q_scaling_and_ref_img_k_boost_selectivity(self):
        """Log-N Q scaling matches sqrt(log(N)/log(N_ref)), and ref_img K boost scales only ref_img/cond slices."""
        mod = _load_attention_module()
        device = torch.device("cpu")
        _, _, _, _, _, layout = _make_sample_inputs(device, torch.float32)
        cfg = mod.HREndlessAttentionConfig(attention_sharpness=1.1, log_n_reference_tokens=32768, ref_img_k_boost=1.5, text_k_boost=1.2)
        engine = mod.HREndlessAttentionEngine(cfg)
        expected_q = 1.1 * math.sqrt(math.log(227000.0) / math.log(32768.0))
        self.assertAlmostEqual(engine.compute_q_scale(227000), expected_q, places=6)
        k = torch.ones((1, 4, layout.seq_len, 32), dtype=torch.float32)
        k_scaled = engine.scale_keys_for_slice(k, layout, 0, layout.seq_len)
        for seg_a, seg_b, kind in layout.segments:
            val = k_scaled[:, :, seg_a:seg_b].mean().item()
            if kind in ("ref_img", "cond"):
                self.assertAlmostEqual(val, 1.5, places=5)
            elif kind == "text":
                self.assertAlmostEqual(val, 1.2, places=5)
            else:
                self.assertAlmostEqual(val, 1.0, places=5)
        # Positive-dot-product ref match gets amplified while negative mismatch gets pushed lower.
        q_face = torch.tensor([1.0, 0.0, 0.0, 0.0])
        k_match = torch.tensor([1.0, 0.0, 0.0, 0.0])
        k_bg = torch.tensor([-1.0, 0.0, 0.0, 0.0])
        self.assertGreater(torch.dot(q_face, k_match * 1.5).item(), torch.dot(q_face, k_match).item())
        self.assertLess(torch.dot(q_face, k_bg * 1.5).item(), torch.dot(q_face, k_bg).item())

    def test_video_spatial_highpass_zero_on_flat_and_boosts_edges(self):
        """Spatial high-pass produces zero residual on constant regions and boosts sharp edges cleanly."""
        mod = _load_attention_module()
        device = torch.device("cpu")
        _, _, _, _, _, layout = _make_sample_inputs(device, torch.float32)
        cfg = mod.HREndlessAttentionConfig(detail_highpass=0.25)
        engine = mod.HREndlessAttentionEngine(cfg)
        # Constant tensor -> zero change everywhere (no border halo, no DC shift).
        flat = torch.full((layout.seq_len, 64), 3.25, dtype=torch.float32)
        flat_out = engine.apply_video_spatial_highpass(flat, layout, 0, layout.seq_len)
        self.assertLess((flat_out - flat).abs().max().item(), 1e-6)
        # Spike pixel inside video frame -> contrast increases by alpha * (spike - local_avg).
        va, vb, _, hp, wp, frame_rows = engine.video_grid_info(layout)
        spiky = torch.zeros((layout.seq_len, 64), dtype=torch.float32)
        center_tok = va + (hp // 2) * wp + (wp // 2)
        spiky[center_tok] = 1.0
        spiky_out = engine.apply_video_spatial_highpass(spiky, layout, 0, layout.seq_len)
        # Center spike value must strictly exceed 1.0 (1 + 0.25 * (1 - 1/9) = 1.2222).
        self.assertAlmostEqual(spiky_out[center_tok, 0].item(), 1.0 + 0.25 * (1.0 - 1.0 / 9.0), places=5)
        # Prefix tokens before va must remain strictly untouched.
        self.assertEqual((spiky_out[:va] - spiky[:va]).abs().max().item(), 0.0)

    def test_sigma_and_layer_gating(self):
        """Sigma and layer ranges disable enhancements cleanly outside the window and activate inside."""
        mod = _load_attention_module()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float32
        model = _tiny_h3_model(device, dtype)
        video_x, audio_x, context, payload, timestep, _ = _make_sample_inputs(device, dtype)
        # timestep=667 -> sigma=0.667. Window [0.0..0.5] should be completely inactive.
        with torch.no_grad():
            ref_v, ref_a = model([video_x, audio_x], timestep, context, transformer_options={}, minimax_payload=payload)
            p_off, = mod.HREndlessAttention().patch(_StubModelPatcher(), spatial_rope_highfreq_boost=1.8, spatial_rope_highfreq_bands=4, attention_sharpness=1.2, log_n_reference_tokens=0, ref_img_k_boost=1.4, ref_local_mix=0.3, detail_highpass=0.2, start_sigma=0.5, end_sigma=0.0)
            off_v, off_a = model([video_x, audio_x], timestep, context, transformer_options=p_off.build_transformer_options(), minimax_payload=payload)
            self.assertLess((off_v - ref_v).abs().max().item(), 1e-5)
            self.assertLess((off_a - ref_a).abs().max().item(), 1e-5)
            # Window [0.6..0.8] on layer 2 only should produce a measurable change.
            p_on, = mod.HREndlessAttention().patch(_StubModelPatcher(), spatial_rope_highfreq_boost=1.8, spatial_rope_highfreq_bands=4, attention_sharpness=1.2, log_n_reference_tokens=0, ref_img_k_boost=1.4, ref_local_mix=0.3, detail_highpass=0.2, start_sigma=0.8, end_sigma=0.6, start_layer=2, end_layer=2)
            on_v, _ = model([video_x, audio_x], timestep, context, transformer_options=p_on.build_transformer_options(), minimax_payload=payload)
            self.assertGreater((on_v - ref_v).abs().max().item(), 1e-4)

    def test_preserves_model_attention_backend_preferred_attention(self):
        """_EndlessAttentionOverride honors preferred_attention.function (ModelAttentionBackend) rather than bypassing it."""
        mod = _load_attention_module()
        cfg = mod.HREndlessAttentionConfig(attention_sharpness=1.1, log_n_reference_tokens=0, ref_img_k_boost=1.0, ref_local_mix=0.0, detail_highpass=0.0)
        engine = mod.HREndlessAttentionEngine(cfg)
        override = mod._EndlessAttentionOverride(engine)
        calls = {"preferred": 0, "default": 0}

        class _FakePreferred:
            def function(self, q, k, v, heads, **kwargs):
                calls["preferred"] += 1
                return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(q.shape[0], q.shape[2], -1)

        def _default_attn(q, k, v, heads, **kwargs):
            calls["default"] += 1
            return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(q.shape[0], q.shape[2], -1)

        _, _, _, _, _, layout = _make_sample_inputs(torch.device("cpu"), torch.float32)
        q = torch.randn((1, 4, layout.seq_len, 32))
        k = torch.randn((1, 4, layout.seq_len, 32))
        v = torch.randn((1, 4, layout.seq_len, 32))
        opts = {"minimax_h3_layout": layout, "block_index": 0, mod._SIGMA_OPTION_KEY: 0.5}
        override(_default_attn, q, k, v, 4, preferred_attention=_FakePreferred(), skip_reshape=True, transformer_options=opts)
        self.assertEqual(calls["preferred"], 1)
        self.assertEqual(calls["default"], 0)

    def test_native_and_layer_major_parity_in_both_wiring_orders(self):
        """All 5 levers produce matching outputs across native H3 and HREndlessChunkPerLayerPatch in both wiring orders."""
        attn_mod = _load_attention_module()
        lm_mod = _load_layer_major_module()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        model = _tiny_h3_model(device, dtype)
        video_x, audio_x, context, payload, timestep, _ = _make_sample_inputs(device, dtype)
        attn_kwargs = {"spatial_rope_highfreq_boost": 1.45, "spatial_rope_highfreq_bands": 4, "attention_sharpness": 1.08, "log_n_reference_tokens": 64, "ref_img_k_boost": 1.25, "text_k_boost": 1.1, "ref_local_mix": 0.25, "detail_highpass": 0.12, "start_sigma": 1.0, "end_sigma": 0.0, "start_layer": 1, "end_layer": 2}
        with torch.no_grad():
            # Baseline stock unpatched H3 (confirm our 5 levers actually alter output).
            stock_v, _ = model([video_x, audio_x], timestep, context, transformer_options={}, minimax_payload=payload)
            # 1) Native H3 + HREndlessAttention.
            p_native, = attn_mod.HREndlessAttention().patch(_StubModelPatcher(), **attn_kwargs)
            nat_v, nat_a = model([video_x, audio_x], timestep, context, transformer_options=p_native.build_transformer_options(), minimax_payload=payload)
            self.assertGreater((nat_v.float() - stock_v.float()).abs().max().item(), 1e-3)
            # 2) Order A: HREndlessAttention -> HREndlessChunkPerLayerPatch (GPU bf16 full).
            p_ab, = lm_mod.HREndlessChunkPerLayerPatch().patch(p_native, chunk_frames=5, attention_scope="full", kv_storage="gpu", offload_hidden="gpu", kv_dtype="bf16")
            ab_v, ab_a = model([video_x, audio_x], timestep, context, transformer_options=p_ab.build_transformer_options(), minimax_payload=payload)
            # 3) Order B: HREndlessChunkPerLayerPatch -> HREndlessAttention (CPU-stream bf16 full).
            p_lm_only, = lm_mod.HREndlessChunkPerLayerPatch().patch(_StubModelPatcher(), chunk_frames=5, attention_scope="full", kv_storage="cpu", offload_hidden="cpu", kv_dtype="bf16")
            p_ba, = attn_mod.HREndlessAttention().patch(p_lm_only, **attn_kwargs)
            ba_v, ba_a = model([video_x, audio_x], timestep, context, transformer_options=p_ba.build_transformer_options(), minimax_payload=payload)
        tol = 4e-2 if dtype == torch.bfloat16 else 1e-4
        self.assertLess((ab_v.float() - nat_v.float()).abs().max().item(), tol)
        self.assertLess((ab_a.float() - nat_a.float()).abs().max().item(), tol)
        self.assertLess((ba_v.float() - nat_v.float()).abs().max().item(), tol)
        self.assertLess((ba_a.float() - nat_a.float()).abs().max().item(), tol)
        # 4) Verify int8 triton_fused full path also executes cleanly with all 5 levers active on CUDA.
        if device.type == "cuda":
            with torch.no_grad():
                p_int8, = lm_mod.HREndlessChunkPerLayerPatch().patch(p_native, chunk_frames=5, attention_scope="full", kv_storage="gpu", offload_hidden="gpu", kv_dtype="int8", kv_dequant_precision="triton_fused")
                i8_v, i8_a = model([video_x, audio_x], timestep, context, transformer_options=p_int8.build_transformer_options(), minimax_payload=payload)
            self.assertTrue(torch.isfinite(i8_v).all().item())
            self.assertTrue(torch.isfinite(i8_a).all().item())
            self.assertLess((i8_v.float() - nat_v.float()).abs().mean().item(), 5e-2)

    def test_cli_entry_point(self):
        """Module CLI emits valid JSON summary with effective_q_scale and band multipliers."""
        mod = _load_attention_module()
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = mod._cli_main(["--seq-len", "227000", "--rope-bands-total", "16", "--spatial-rope-highfreq-boost", "1.4", "--spatial-rope-highfreq-bands", "6"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["seq_len"], 227000)
        self.assertEqual(len(parsed["spatial_rope_band_multipliers"]), 16)
        self.assertAlmostEqual(parsed["spatial_rope_band_multipliers"][0], 1.4, places=4)
        self.assertAlmostEqual(parsed["spatial_rope_band_multipliers"][6], 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
